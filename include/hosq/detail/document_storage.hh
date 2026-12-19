#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hosq {

class Dom;

}

namespace hosq::detail {

// The packed input supplies the first buffer. Keep overflow blocks in request
// order so resetting a document can replay the same allocation sequence.
class DocumentArena final : public std::pmr::memory_resource {
  struct alignas(std::max_align_t) Block {
    Block* next;
    std::size_t size;
  };

  std::span<std::byte> initial_;
  std::span<std::byte> free_;
  Block* first_{};
  Block* current_{};
  std::size_t next_size_ = 4096;

  static void release(Block* block) noexcept {
    while (block) {
      auto* next = block->next;
      ::operator delete(block);
      block = next;
    }
  }

  // A large table often precedes many small arrays. Use its size to
  // guide the next block, but let only successive allocations grow past 32 KiB.
  [[gnu::noinline]] auto grow(std::size_t bytes, std::size_t alignment) -> void* {
    auto& next = current_ ? current_->next : first_;
    const auto padding = alignment > alignof(Block) ? alignment - 1 : 0;
    if (bytes > std::numeric_limits<std::size_t>::max() - sizeof(Block) - padding) {
#if defined(__cpp_exceptions)
      throw std::bad_array_new_length{};
#else
      std::terminate();
#endif
    }
    const auto needed = bytes + padding;
    if (!next || next->size < needed) {
      // Only the unused suffix can be replaced. Earlier blocks may contain
      // live objects and spans, even during a failed speculative decode.
      release(std::exchange(next, nullptr));
      const auto size = std::max(next_size_, needed);
      auto* memory = ::operator new(sizeof(Block) + size);
      next = std::construct_at(static_cast<Block*>(memory), Block{.next = nullptr, .size = size});
    }
    if (next_size_ && needed <= next_size_) {
      next_size_ = std::min(next_size_ * 2, std::size_t{512} * 1024);
    } else if (next_size_) {
      const auto hint = std::min(std::bit_floor(needed), std::size_t{32} * 1024);
      next_size_ = std::max(next_size_, hint);
    }
    current_ = next;
    void* ptr = current_ + 1;
    auto space = current_->size;
    if (padding) std::align(alignment, bytes, ptr, space);
    // Keep the larger unused tail. Advancing current_ leaves all previous
    // blocks live until rewind, including the tail of the packed input.
    if (space - bytes > free_.size()) free_ = {static_cast<std::byte*>(ptr) + bytes, space - bytes};
    return ptr;
  }

  auto do_allocate(std::size_t bytes, std::size_t alignment) -> void* override {
    return acquire(bytes, alignment);
  }

  void do_deallocate(void*, std::size_t, std::size_t) noexcept override {}

  [[nodiscard]] auto do_is_equal(const std::pmr::memory_resource& other) const noexcept
      -> bool override {
    return this == &other;
  }

 public:
  class Cache;
  class Workspace;

  explicit DocumentArena(std::span<std::byte> initial = {}) : initial_(initial), free_(initial) {}

  DocumentArena(const DocumentArena&) = delete;
  auto operator=(const DocumentArena&) -> DocumentArena& = delete;

  DocumentArena(DocumentArena&&) = delete;
  auto operator=(DocumentArena&&) -> DocumentArena& = delete;

  ~DocumentArena() override { release(first_); }

  [[nodiscard]] auto has_blocks() const noexcept -> bool { return current_ != nullptr; }

  // Direct readers know the concrete arena. Keep their many small
  // allocations on the same bump path as polymorphic containers.
  auto acquire(std::size_t bytes, std::size_t alignment) -> void* {
    if (bytes == 0) bytes = 1;
    // memory_resource requires a power-of-two alignment. Compute the
    // prefix before advancing the pointer, even for an empty buffer.
    const auto address = std::bit_cast<std::uintptr_t>(free_.data());
    const auto prefix = (std::uintptr_t{0} - address) & (alignment - 1);
    if (free_.size() < bytes || free_.size() - bytes < prefix) [[unlikely]]
      return grow(bytes, alignment);
    auto* ptr = free_.data() + prefix;
    free_ = free_.subspan(prefix + bytes);
    return ptr;
  }

  void rewind() noexcept {
    current_ = nullptr;
    free_ = initial_;
    next_size_ = 4096;
  }
};

// A document can lend unused blocks to a writer without touching the
// arena that backs its live views. Reentrant or concurrent callers never
// share a block. Only one chain is retained when the writers finish.
class DocumentArena::Cache {
  friend class Workspace;
  std::atomic<Block*> spare_{};

 public:
  Cache() = default;
  Cache(const Cache&) = delete;
  auto operator=(const Cache&) -> Cache& = delete;

  Cache(Cache&& other) noexcept : spare_(other.spare_.exchange(nullptr)) {}

  auto operator=(Cache&& other) noexcept -> Cache& {
    if (this != &other) release(spare_.exchange(other.spare_.exchange(nullptr)));
    return *this;
  }

  ~Cache() { release(spare_.load(std::memory_order_relaxed)); }
};

class DocumentArena::Workspace {
  Cache* cache_{};
  DocumentArena arena_;

 public:
  explicit Workspace(std::span<std::byte> initial, Cache* cache) : cache_(cache), arena_(initial) {
    // The writer's vectors already grow geometrically. Allocate their
    // requested capacity without applying a second growth factor.
    arena_.next_size_ = 0;
    if (cache) arena_.first_ = cache->spare_.exchange(nullptr, std::memory_order_acquire);
  }

  Workspace(const Workspace&) = delete;
  auto operator=(const Workspace&) -> Workspace& = delete;
  Workspace(Workspace&&) = delete;
  auto operator=(Workspace&&) -> Workspace& = delete;

  auto resource() noexcept -> std::pmr::memory_resource* { return &arena_; }

  ~Workspace() {
    if (!cache_ || !arena_.first_) return;
    Block* empty = nullptr;
    if (cache_->spare_.compare_exchange_strong(empty, arena_.first_, std::memory_order_release))
      arena_.first_ = nullptr;
  }
};

// Stable allocations outlive the decoded value. Large arrays keep their
// original allocation; arena cleanup also runs non-trivial element destructors.
class DocumentStorage {
  struct Cleanup {
    Cleanup* previous;
    void (*destroy)(Cleanup*);
  };

  template <class T>
  struct Buffer : Cleanup {
    T values;
  };

  DocumentArena arena_;
  Cleanup* last_{};
  std::string_view wire_;
  std::string decoded_text_;

  template <class T>
  auto retain(T&& values) -> T& {
    using Node = Buffer<T>;
    auto* node = std::construct_at(
        static_cast<Node*>(arena_.acquire(sizeof(Node), alignof(Node))),
        Node{{last_, [](Cleanup* n) -> auto { std::destroy_at(static_cast<Node*>(n)); }},
             std::forward<T>(values)});
    last_ = node;
    return node->values;
  }

  // Only a top-level DOM has a destination. Typed documents also bind
  // their writable bytes so a reader can materialize validated views.
  Dom* destination_{};
  std::span<char> input_;

 public:
  DocumentStorage(Dom& destination, std::span<char> input)
      : destination_(&destination), input_(input) {}

  [[nodiscard]] auto destination() const noexcept -> Dom* { return destination_; }

  [[nodiscard]] auto input() const noexcept -> std::span<char> { return input_; }

  [[nodiscard]] auto uses_arena_blocks() const noexcept -> bool { return arena_.has_blocks(); }

  DocumentStorage() = default;

  explicit DocumentStorage(std::span<std::byte> scratch) : arena_(scratch) {}

  DocumentStorage(const DocumentStorage&) = delete;
  DocumentStorage(DocumentStorage&&) = delete;
  auto operator=(const DocumentStorage&) -> DocumentStorage& = delete;
  auto operator=(DocumentStorage&&) -> DocumentStorage& = delete;

  void bind(std::string_view wire) { wire_ = wire; }

  void bind_input(std::span<char> input) {
    input_ = input;
    wire_ = {input.data(), input.size()};
  }

  ~DocumentStorage() { reset(); }

  void reset() noexcept {
    discard_decoded();
    wire_ = {};
    input_ = {};
  }

  // A declined whole-document attempt publishes no values. Return its
  // storage before the ordinary decoder restarts on the same input.
  void discard_decoded() noexcept {
    while (last_) {
      auto* node = last_;
      last_ = node->previous;
      node->destroy(node);
    }
    decoded_text_.clear();
    arena_.rewind();
  }

  template <class T>
  auto make_array(std::size_t initial) -> std::pmr::vector<T>& {
    auto& values = retain(std::pmr::vector<T>(&arena_));
    values.reserve(initial);
    return values;
  }

  auto resource() noexcept -> std::pmr::memory_resource* { return &arena_; }

  auto bytes(std::size_t n) -> char* { return static_cast<char*>(arena_.acquire(n, alignof(char))); }

  // Readers may assemble decoded text before running the pipeline. Once a
  // view has been published the buffer must not grow again until reset.
  auto decoded_text() noexcept -> std::string& { return decoded_text_; }

  auto save(std::string_view text) -> std::string_view {
    if (text.empty()) return {};
    // A binary reader may return a slice, or scratch owned by its cursor.
    const auto contains = [text](std::string_view buffer) -> bool {
      return !buffer.empty() && !std::less<>{}(text.data(), buffer.data()) &&
             !std::less<>{}(buffer.data() + buffer.size(), text.data() + text.size());
    };
    if (contains(wire_) || contains(decoded_text_)) return text;
    auto* p = bytes(text.size());
    std::memcpy(p, text.data(), text.size());
    return {p, text.size()};
  }

  auto keep(std::string&& text) -> std::string_view {
    if (text.size() <= std::string{}.capacity()) return save(text);
    return retain(std::move(text));
  }

  template <class T>
    requires std::is_trivially_destructible_v<T>
  auto slots(std::size_t n) -> T* {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) [[unlikely]] {
#if defined(__cpp_exceptions)
      throw std::bad_array_new_length{};
#else
      std::terminate();
#endif
    }
    return static_cast<T*>(arena_.acquire(n * sizeof(T), alignof(T)));
  }

  template <class T>
    requires std::is_arithmetic_v<T>
  auto copy(std::span<const T> values) -> std::span<const T> {
    if (values.empty()) return {};
    auto* p = static_cast<T*>(arena_.acquire(values.size_bytes(), alignof(T)));
    std::memcpy(p, values.data(), values.size_bytes());
    return std::span(p, values.size());
  }

  template <class T, class Allocator>
  auto keep(std::vector<T, Allocator> values) -> std::span<const T> {
    if (values.empty()) return {};
    if constexpr (std::same_as<T, bool>) {
      auto* p = static_cast<bool*>(arena_.acquire(values.size() * sizeof(bool), alignof(bool)));
      std::uninitialized_copy(values.begin(), values.end(), p);
      return std::span(p, values.size());
    } else {
      return retain(std::move(values));
    }
  }
};

template <class State>
auto document_storage(const State& state) noexcept -> DocumentStorage* {
  if constexpr (requires { state.document_storage; })
    return state.document_storage;
  else
    return nullptr;
}

}  // namespace hosq::detail
