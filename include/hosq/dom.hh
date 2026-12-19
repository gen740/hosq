#pragma once

#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/bytes_view.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/native_encode.hh"
#include "hosq/error.hh"
#include "hosq/extended_value_types.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/value_types.hh"
#include "hosq/writer_base.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {
namespace detail {

class DocumentStorage;

}

enum class DomKind : std::uint8_t {
  Null = 0,
  Bool,
  Int64,
  Uint64,
  Double,
  String,
  Binary,
  Array,
  Object,
  Instant,
  LocalDate,
  LocalTime,
  LocalDateTime,
  OffsetDateTime,
  Decimal128,
  ObjectId,
  BsonTimestamp,
  Extension,
};

class DomView;
class DomRef;
class DomArrayView;
class DomObjectView;
class DomArrayRef;
class DomObjectRef;

class Dom;

template <std::size_t N>
class StaticDom;

template <DomKind K>
struct DomKindValueType;

template <DomKind K>
using DomKindValueT = typename DomKindValueType<K>::type;

namespace ext {

/// Default format-independent DOM encoding fallback. Format writers may
/// specialize this extension point for direct tape serialization.
template <class W>
struct EncodeDomDefault {
  auto operator()(DomView dom, W& writer) const -> bool;
};

template <class W>
struct EncodeDom : EncodeDomDefault<W> {};

}  // namespace ext

namespace detail {

template <DomKind K>
using DomKindMutValueT =
    std::conditional_t<K == DomKind::Array, DomArrayRef,
                       std::conditional_t<K == DomKind::Object, DomObjectRef, DomKindValueT<K>>>;

inline constexpr std::uint32_t kDomNullIdx = std::numeric_limits<std::uint32_t>::max();

// String nodes may record that their decoded bytes need no JSON escaping.
// Mutations clear aux and subtree copies preserve the bytes and this hint.
inline constexpr std::uint8_t kDomPlainJsonString = 1;
inline constexpr std::uint8_t kDomDeferredString = 2;

// Numeric nodes use both 32-bit words for the original 64-bit value.
// A span stores its length and a 48-bit arena offset. Containers store
// their size, first child and a short distance to the last child.
struct DomNode {
  DomKind kind = DomKind::Null;
  std::uint8_t aux = 0;  // Boolean, format hint, subtype or high distance bits.
  std::uint16_t extra = 0;
  std::uint32_t next_sibling = kDomNullIdx;
  std::uint32_t count = 0;
  std::uint32_t index = kDomNullIdx;

  // The distance is only a hint. The first child and the sibling chain
  // retain all 32 bits, including when edits leave gaps between children.
  static constexpr std::uint32_t far_child = 0xffffff;

  [[nodiscard]] constexpr auto is_container() const noexcept -> bool {
    return kind == DomKind::Array || kind == DomKind::Object;
  }

  // Inline numbers store their low 32 bits in count, not a byte length.
  [[nodiscard]] constexpr auto has_bytes() const noexcept -> bool {
    return kind >= DomKind::String && !is_container();
  }

  [[nodiscard]] constexpr auto bits() const noexcept -> std::uint64_t {
    return count | (static_cast<std::uint64_t>(index) << 32);
  }

  constexpr void set_bits(std::uint64_t value) noexcept {
    count = static_cast<std::uint32_t>(value);
    index = static_cast<std::uint32_t>(value >> 32);
  }

  [[nodiscard]] constexpr auto offset() const noexcept -> std::uint64_t {
    return index | (static_cast<std::uint64_t>(extra) << 32);
  }

  constexpr void set_offset(std::uint64_t off) {
    if (off >> 48) [[unlikely]] {
#if defined(__cpp_exceptions)
      throw std::bad_array_new_length{};
#else
      std::terminate();
#endif
    }
    set_offset_unchecked(off);
  }

  constexpr void set_offset_unchecked(std::uint64_t off) noexcept {
    index = static_cast<std::uint32_t>(off);
    extra = static_cast<std::uint16_t>(off >> 32);
  }

  constexpr void set_children(std::uint32_t first, std::uint32_t last) noexcept {
    index = first;
    const auto distance = last - first < far_child ? last - first : far_child;
    extra = static_cast<std::uint16_t>(distance);
    aux = static_cast<std::uint8_t>(distance >> 16);
  }

  [[nodiscard]] constexpr auto tail_distance() const noexcept -> std::uint32_t {
    return (static_cast<std::uint32_t>(aux) << 16) | extra;
  }

  static constexpr auto leaf(DomKind type, std::uint8_t attribute, std::uint32_t next,
                             std::uint32_t length, std::uint64_t value) -> DomNode {
    DomNode node{.kind = type, .aux = attribute, .next_sibling = next};
    if (type == DomKind::Int64 || type == DomKind::Uint64 || type == DomKind::Double) {
      node.set_bits(value);
    } else {
      node.count = length;
      node.set_offset(value);
    }
    return node;
  }
};

static_assert(sizeof(DomNode) == 16);

constexpr auto dom_first_child(const DomNode& node) noexcept -> std::uint32_t { return node.index; }

// Compact contiguous storage for trivially copyable DomNode values.
// Format parsers reserve slots before appending through data().
class DomNodeVector {
 public:
  static_assert(std::is_trivially_copyable_v<DomNode>);

  DomNodeVector() = default;

  ~DomNodeVector() noexcept {
    if (owned_) ::operator delete(data_);
  }

  DomNodeVector(const DomNodeVector& other) {
    if (other.size_ != 0) {
      data_ = static_cast<DomNode*>(
          ::operator new(static_cast<std::size_t>(other.size_) * sizeof(DomNode)));
      std::memcpy(data_, other.data_, static_cast<std::size_t>(other.size_) * sizeof(DomNode));
      size_ = other.size_;
      cap_ = other.size_;
    }
  }

  auto operator=(const DomNodeVector& other) -> DomNodeVector& {
    if (this == &other) return *this;
    if (other.size_ > cap_) {
      auto* next = static_cast<DomNode*>(
          ::operator new(static_cast<std::size_t>(other.size_) * sizeof(DomNode)));
      if (owned_) ::operator delete(data_);
      owned_ = true;
      data_ = next;
      cap_ = other.size_;
    }
    if (other.size_ != 0) {
      std::memcpy(data_, other.data_, static_cast<std::size_t>(other.size_) * sizeof(DomNode));
    }
    size_ = other.size_;
    return *this;
  }

  DomNodeVector(DomNodeVector&& other) noexcept
      : owned_(other.owned_), data_(other.data_), size_(other.size_), cap_(other.cap_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.cap_ = 0;
  }

  auto operator=(DomNodeVector&& other) noexcept -> DomNodeVector& {
    if (this == &other) return *this;
    if (owned_) ::operator delete(data_);
    data_ = other.data_;
    size_ = other.size_;
    cap_ = other.cap_;
    owned_ = other.owned_;
    other.data_ = nullptr;
    other.size_ = 0;
    other.cap_ = 0;
    return *this;
  }

  [[nodiscard]] auto data() noexcept -> DomNode* { return data_; }

  [[nodiscard]] auto data() const noexcept -> const DomNode* { return data_; }

  [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }

  [[nodiscard]] auto capacity() const noexcept -> std::size_t { return cap_; }

  [[nodiscard]] auto empty() const noexcept -> bool { return size_ == 0; }

  [[nodiscard]] auto begin() noexcept -> DomNode* { return data_; }

  [[nodiscard]] auto end() noexcept -> DomNode* { return data_ + size_; }

  [[nodiscard]] auto begin() const noexcept -> const DomNode* { return data_; }

  [[nodiscard]] auto end() const noexcept -> const DomNode* { return data_ + size_; }

  auto operator[](std::size_t i) noexcept -> DomNode& { return data_[i]; }

  auto operator[](std::size_t i) const noexcept -> const DomNode& { return data_[i]; }

  void clear() noexcept { size_ = 0; }

  void resize(std::size_t n) {
    if (n > cap_) grow(n);
    if (n > size_) {
      for (std::size_t i = size_; i < n; ++i) data_[i] = DomNode{};
    }
    size_ = static_cast<std::uint32_t>(n);
  }

  void set_size_unchecked(std::uint32_t n) noexcept { size_ = n; }

  void reserve(std::size_t n) {
    if (n > cap_) grow(n);
  }

  void push_back(const DomNode& node) {
    if (size_ == cap_) [[unlikely]]
      grow(static_cast<std::size_t>(size_) + 1);
    data_[size_++] = node;
  }

  template <class... Args>
  auto emplace_back(Args&&... args) -> DomNode& {
    if (size_ == cap_) [[unlikely]]
      grow(static_cast<std::size_t>(size_) + 1);
    DomNode* slot = data_ + size_++;
    *slot = DomNode{std::forward<Args>(args)...};
    return *slot;
  }

  [[gnu::noinline]] void grow(std::size_t min_cap) {
    // Both the index and the allocation byte count must be representable.
    constexpr auto byte_limit = std::numeric_limits<std::size_t>::max() / sizeof(DomNode);
    constexpr std::size_t limit = byte_limit < kDomNullIdx ? byte_limit : kDomNullIdx;
    if (min_cap > limit) {
#if defined(__cpp_exceptions)
      throw std::bad_array_new_length{};
#else
      std::terminate();
#endif
    }
    std::size_t next_cap = cap_ == 0 ? 16 : static_cast<std::size_t>(cap_) * 2;
    if (next_cap > limit) next_cap = limit;
    if (next_cap < min_cap) next_cap = min_cap;
    auto* next = static_cast<DomNode*>(::operator new(next_cap * sizeof(DomNode)));
    if (size_ != 0) {
      std::memcpy(next, data_, static_cast<std::size_t>(size_) * sizeof(DomNode));
    }
    if (owned_) ::operator delete(data_);
    owned_ = true;
    data_ = next;
    cap_ = static_cast<std::uint32_t>(next_cap);
  }

 private:
  friend struct DomData;

  // The initial slots may share the arena's allocation. Growing then
  // transfers just the live nodes, keeping all arena addresses stable.
  bool owned_ = true;
  DomNode* data_ = nullptr;
  std::uint32_t size_ = 0;
  std::uint32_t cap_ = 0;
};

// A document and its movable DOM can share one allocation. Either
// can outlive the other. The second release frees the allocation.
struct DomSlab {
  std::atomic_flag released{};
  void (*destroy)(DomSlab*) noexcept;

  explicit DomSlab(void (*fn)(DomSlab*) noexcept) : destroy(fn) {}

  struct Release {
    void operator()(DomSlab* slab) const noexcept {
      if (slab->released.test_and_set(std::memory_order_acq_rel)) slab->destroy(slab);
    }
  };
};

struct DomData {
  std::unique_ptr<DomSlab, DomSlab::Release> slab;
  DomNodeVector nodes;
  mutable std::string arena;

  // Small documents start with one allocation. On the first byte append
  // migrate to the growable string. The initial slots may still be live.
  // One uninitialized allocation shared by the bytes and aligned nodes.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  std::unique_ptr<std::byte[]> block;
  std::uint32_t block_bytes = 0;
  // A successful direct parse emits exactly the reachable nodes. An edit
  // can leave detached nodes in this vector, even if its size stays fixed.
  bool all_reachable = false;
  // A copied subtree or a shared wire slice can reference bytes more than
  // once. In that case storage size alone does not bound serialized payloads.
  bool shared_payloads = false;

  // Both the inline slab and a dynamic block supply aligned raw storage.
  static auto node_storage(void* bytes) noexcept -> DomNode* {
    return std::launder(static_cast<DomNode*>(bytes));
  }

  auto block_data() const noexcept -> char* {
    void* bytes = block.get();
    return static_cast<char*>(bytes);
  }

  // Use the prefix of a constructor reservation first. Bound new blocks
  // so a dense input growing its nodes retains at most 16 KiB.
  auto try_prepare_block(std::size_t bytes, std::size_t slots) -> char* {
    if (block && !block_bytes && !nodes.owned_ && nodes.empty()) {
      const auto space =
          std::as_writable_bytes(std::span(nodes.data_, nodes.capacity())).data() - block.get();
      if (std::cmp_greater(bytes, space)) return nullptr;
      block_bytes = static_cast<std::uint32_t>(bytes);
      return block_data();
    }
    if (bytes > 4096 || slots > 768 || nodes.data_ || block) return nullptr;
    constexpr auto mask = alignof(DomNode) - std::size_t{1};
    const auto offset = (bytes + mask) & ~mask;
    block.reset(new std::byte[offset + slots * sizeof(DomNode)]);
    block_bytes = static_cast<std::uint32_t>(bytes);
    nodes.data_ = node_storage(block.get() + offset);
    nodes.cap_ = static_cast<std::uint32_t>(slots);
    nodes.owned_ = false;
    return block_data();
  }

  void reserve_initial(std::size_t slots) {
    // Leave room for a small input in the same allocation. Bound unused
    // space for documents constructed via mutation or a borrowed buffer.
    if (!slots) return;
    if (slots >= 16 && try_prepare_block(slots < 64 ? slots * 8 : 512, slots)) {
      block_bytes = 0;
      return;
    }
    nodes.reserve(slots);
  }

  auto owned_bytes() const noexcept -> std::span<char> {
    if (block && block_bytes) return {block_data(), block_bytes};
    return {arena.data(), arena.size()};
  }

  // Escapes are restored in place on first access. An empty external span
  // selects the owned arena, whose address may change on a move or append.
  struct WireStrings {
    std::span<char> external;
    void (*restore)(const char*, const char*, char*, std::size_t) noexcept = nullptr;

    WireStrings() = default;
    ~WireStrings() = default;
    WireStrings(const WireStrings&) = delete;
    auto operator=(const WireStrings&) -> WireStrings& = delete;

    WireStrings(WireStrings&& other) noexcept
        : external(std::exchange(other.external, {})),
          restore(std::exchange(other.restore, nullptr)) {}

    auto operator=(WireStrings&& other) noexcept -> WireStrings& {
      external = std::exchange(other.external, {});
      restore = std::exchange(other.restore, nullptr);
      return *this;
    }
  } wire;

  DomData() = default;

  DomData(DomNode* slots, std::uint32_t capacity) noexcept { bind_nodes(slots, capacity); }

  void bind_nodes(DomNode* slots, std::uint32_t capacity) noexcept {
    nodes.owned_ = false;
    nodes.data_ = slots;
    nodes.cap_ = capacity;
  }

  // Transfer the backing allocation with the slots, including when a
  // format reader stages an empty reservation for a speculative decode.
  void take_nodes(DomData& source) noexcept {
    slab = std::move(source.slab);
    nodes = std::move(source.nodes);
    block = std::move(source.block);
  }

  DomData(DomData&&) noexcept = default;
  auto operator=(DomData&&) noexcept -> DomData& = default;
  DomData(const DomData& other);
  auto operator=(const DomData& other) -> DomData&;
  ~DomData() = default;

  [[nodiscard]] auto bytes() const noexcept -> std::string_view {
    if (!wire.external.empty()) return {wire.external.data(), wire.external.size()};
    const auto storage = owned_bytes();
    return {storage.data(), storage.size()};
  }

  [[nodiscard]] auto string_at(const DomNode& n) const noexcept -> std::string_view {
    if (n.kind == DomKind::String && n.aux == kDomDeferredString) [[unlikely]] {
      const std::span<char> storage = wire.external.empty() ? owned_bytes() : wire.external;
      auto* const body = storage.data() + n.offset();
      wire.restore(body, storage.data() + storage.size(), body, n.count);
      return {body, n.count};
    }
    return {bytes().data() + n.offset(), n.count};
  }

  void detach();
  void compact();
  [[nodiscard]] auto payload_bytes() const noexcept -> std::uint64_t;
  [[nodiscard]] auto clone(std::uint32_t root) const -> DomData;

  // For spans of 2^24 nodes or more, follow sibling links on a cache
  // miss. Repeated appends reuse the tail until another wide edit.
  std::uint32_t cached_first = kDomNullIdx;
  std::uint32_t cached_last = kDomNullIdx;

  [[nodiscard]] auto last_child(const DomNode& node) const noexcept -> std::uint32_t {
    if (node.tail_distance() != DomNode::far_child) return node.index + node.tail_distance();
    if (cached_first == node.index) return cached_last;
    auto last = node.index;
    while (nodes[last].next_sibling != kDomNullIdx) last = nodes[last].next_sibling;
    return last;
  }

  void set_children(DomNode& node, std::uint32_t first, std::uint32_t last) noexcept {
    node.set_children(first, last);
    if (node.tail_distance() == DomNode::far_child) {
      cached_first = first;
      cached_last = last;
    }
  }

  void append_child(DomNode& parent, std::uint32_t first, std::uint32_t last) noexcept {
    if (parent.count != 0) {
      nodes[last_child(parent)].next_sibling = first;
      first = parent.index;
    }
    set_children(parent, first, last);
    ++parent.count;
  }

  // Both lookup and erase use the same sibling walk. For objects the
  // position is the value slot, and previous is the preceding value.
  struct Position {
    std::uint32_t previous = kDomNullIdx;
    std::uint32_t value = kDomNullIdx;
  };

  [[nodiscard]] auto array_position(const DomNode& array, std::size_t index) const noexcept
      -> Position;

  [[nodiscard]] auto find_member(const DomNode& object, std::string_view key) const noexcept
      -> Position;

  [[nodiscard]] auto next_key(std::uint32_t key) const noexcept -> std::uint32_t {
    const auto value = nodes[key].next_sibling;
    return value == kDomNullIdx ? kDomNullIdx : nodes[value].next_sibling;
  }

  [[nodiscard]] auto offset_of(std::string_view text) const noexcept -> std::optional<std::size_t>;

  void replace(std::uint32_t index, DomNode node) noexcept {
    node.next_sibling = nodes[index].next_sibling;
    nodes[index] = node;
  }

  auto append_member(std::uint32_t object, std::string_view key, DomKind kind) -> std::uint32_t;

  // An array element occupies one sibling. An object member ends at its
  // value, so the previous and removed links both refer to values.
  void unlink_child(DomNode& parent, std::uint32_t previous, std::uint32_t removed) noexcept {
    all_reachable = false;
    const auto next = nodes[removed].next_sibling;
    const auto last = next == kDomNullIdx ? previous : last_child(parent);
    auto first = dom_first_child(parent);
    if (previous == kDomNullIdx)
      first = next;
    else
      nodes[previous].next_sibling = next;
    set_children(parent, first, last);
    --parent.count;
  }

  auto append_bytes(const void* ptr, std::size_t size) -> std::uint64_t;

  // Return a detached root. The caller decides where to link it.
  [[nodiscard]] auto copy_subtree(const DomData& src, std::uint32_t root) -> DomNode;

 private:
  struct LiveSize {
    std::uint32_t nodes = 0;
    std::uint64_t bytes = 0;
  };

  [[nodiscard]] auto measure_live(std::uint32_t root) const -> LiveSize;
  [[nodiscard]] auto copy_links(const DomData& src, std::uint32_t root) -> DomNode;
  void pack_bytes(const DomData& src, std::uint64_t byte_count);
};

struct DomInternalAccess;

template <class W>
auto encode_dom_value(DomView dom, W& writer) -> bool;

}  // namespace detail

/// Non-owning read-only view over a DOM subtree. Missing keys or out-of-range
/// indices yield an empty DomView so chained lookups like `dom["a"][0]["b"]`
/// are always safe.
/// Not thread-safe. Reading a view can modify its underlying document.
class DomView {
 public:
  DomView() = default;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto exists() const noexcept -> bool;

  explicit operator bool() const noexcept;

  [[nodiscard]] auto kind() const noexcept -> DomKind;

  template <DomKind... Ks>
    requires(sizeof...(Ks) > 0)
  [[nodiscard]] auto is() const noexcept -> bool;

  template <class T>
  [[nodiscard]] auto is() const noexcept -> bool;

  template <DomKind K>
  [[nodiscard]] auto as() const -> std::optional<DomKindValueT<K>>;

  template <class T>
  [[nodiscard]] auto as() const -> std::optional<T>;

  /// Element count for Array/Object, or 0 for other kinds.
  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto contains(std::string_view key) const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<DomView>;

  [[nodiscard]] auto at(std::string_view key) const noexcept -> std::optional<DomView>;

  [[nodiscard]] auto at(DomView key) const noexcept -> std::optional<DomView>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> DomView;

  [[nodiscard]] auto operator[](std::string_view key) const noexcept -> DomView;

  template <class Fn>
  void for_each_element(Fn&& fn) const;

  template <class Fn>
  void for_each_pair(Fn&& fn) const;

  /// Materialize this subtree as an independent, compact hosq::Dom.
  [[nodiscard]] auto clone() const -> Dom;

  friend auto operator==(DomView a, DomView b) -> bool { return equal(a, b); }

  friend auto operator==(DomView a, std::nullptr_t) noexcept -> bool {
    return a.is<DomKind::Null>();
  }

  friend auto operator==(DomView a, bool b) noexcept -> bool {
    return a.is<DomKind::Bool>() && a.node().aux == (b ? 1 : 0);
  }

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  friend auto operator==(DomView a, I v) noexcept -> bool {
    if (a.is<DomKind::Int64>())
      return std::cmp_equal(std::bit_cast<std::int64_t>(a.node().bits()), v);
    if (a.is<DomKind::Uint64>())
      return std::cmp_equal(static_cast<std::uint64_t>(a.node().bits()), v);
    return false;
  }

  friend auto operator==(DomView a, double d) noexcept -> bool {
    return a.is<DomKind::Double>() && std::bit_cast<double>(a.node().bits()) == d;
  }

  friend auto operator==(DomView a, std::string_view s) noexcept -> bool {
    if (!a.is<DomKind::String>()) return false;
    const auto& n = a.node();
    return a.data_->string_at(n) == s;
  }

  friend auto operator==(DomView a, const char* s) noexcept -> bool {
    return s != nullptr && a == std::string_view(s);
  }

  template <class W>
  friend auto hosq_encode_custom_value(DomView dom, W& writer) -> bool {
    return detail::encode_dom_value(dom, writer);
  }

 private:
  friend class Dom;
  friend class DomRef;
  friend class DomArrayView;
  friend class DomObjectView;
  friend class DomArrayRef;
  friend class DomObjectRef;
  friend class DomReader;
  friend struct detail::DomInternalAccess;

  template <std::size_t>
  friend class StaticDom;

  DomView(const detail::DomData* data, std::uint32_t root) noexcept;

  [[nodiscard]] auto node() const noexcept -> const detail::DomNode&;

  [[nodiscard]] auto subview(std::uint32_t idx) const noexcept -> DomView;

  static auto equal(DomView a, DomView b, bool as_key = false) -> bool;

  const detail::DomData* data_ = nullptr;
  std::uint32_t root_ = detail::kDomNullIdx;
};

/// Non-owning mutable handle to a node inside a hosq::Dom. Stores a node index
/// rather than a raw pointer, so it remains valid across insertions that
/// reallocate the node vector. Missing object keys accessed via `operator[]`
/// are held lazily without mutating the DOM until a write occurs.
/// Not thread-safe. Synchronize access with all other handles to this DOM.
// Proxy assignment writes through, including when the source is a temporary.
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class DomRef {
 public:
  DomRef() = default;
  DomRef(const DomRef&) = default;
  DomRef(DomRef&&) noexcept = default;
  ~DomRef() = default;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto exists() const noexcept -> bool;

  explicit operator bool() const noexcept;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

  [[nodiscard]] auto kind() const noexcept -> DomKind;

  template <DomKind... Ks>
    requires(sizeof...(Ks) > 0)
  [[nodiscard]] auto is() const noexcept -> bool;

  template <class T>
  [[nodiscard]] auto is() const noexcept -> bool;

  template <DomKind K>
  [[nodiscard]] auto as() const -> std::optional<detail::DomKindMutValueT<K>>;

  template <class T>
  [[nodiscard]] auto as() const -> std::optional<T>;

  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto contains(std::string_view key) const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<DomRef>;

  [[nodiscard]] auto at(std::string_view key) const noexcept -> std::optional<DomRef>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> DomRef;

  /// On an Object (or a pending key path), returns the existing member value or
  /// a lazy handle for `key` (when `key` is valid UTF-8). Reading a lazy handle
  /// never mutates the DOM; the key path is only materialized on write.
  [[nodiscard]] auto operator[](std::string_view key) const -> DomRef;

  [[nodiscard]] auto clone() const -> Dom;

  auto try_set(std::nullptr_t) const -> bool;
  auto try_set(bool value) const -> bool;
  template <std::signed_integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  auto try_set(I value) const -> bool;
  template <std::unsigned_integral U>
    requires(!std::same_as<std::remove_cvref_t<U>, bool>)
  auto try_set(U value) const -> bool;
  auto try_set(double value) const -> bool;
  auto try_set(std::string_view value) const -> bool;
  auto try_set(const char* value) const -> bool;
  auto try_set(const std::string& value) const -> bool;
  auto try_set(const BytesValue& value) const -> bool;
  auto try_set(InstantValue value) const -> bool;
  auto try_set(LocalDateValue value) const -> bool;
  auto try_set(LocalTimeValue value) const -> bool;
  auto try_set(LocalDateTimeValue value) const -> bool;
  auto try_set(OffsetDateTimeValue value) const -> bool;
  auto try_set(Decimal128Value value) const -> bool;
  auto try_set(ObjectIdValue value) const -> bool;
  auto try_set(BsonTimestampValue value) const -> bool;
  auto try_set(const ExtensionValue& value) const -> bool;
  auto try_set(DomView value) const -> bool;
  auto try_set(const Dom& value) const -> bool;
  auto try_set(const DomRef& value) const -> bool;

  // A const proxy writes through to the referenced DOM node.
  // NOLINTBEGIN(cppcoreguidelines-c-copy-assignment-signature)
  auto operator=(std::nullptr_t) const -> const DomRef&;
  auto operator=(bool value) const -> const DomRef&;
  template <std::signed_integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  auto operator=(I value) const -> const DomRef&;
  template <std::unsigned_integral U>
    requires(!std::same_as<std::remove_cvref_t<U>, bool>)
  auto operator=(U value) const -> const DomRef&;
  auto operator=(double value) const -> const DomRef&;
  auto operator=(std::string_view value) const -> const DomRef&;
  auto operator=(const char* value) const -> const DomRef&;
  auto operator=(const std::string& value) const -> const DomRef&;
  auto operator=(const BytesValue& value) const -> const DomRef&;
  auto operator=(InstantValue value) const -> const DomRef&;
  auto operator=(LocalDateValue value) const -> const DomRef&;
  auto operator=(LocalTimeValue value) const -> const DomRef&;
  auto operator=(LocalDateTimeValue value) const -> const DomRef&;
  auto operator=(OffsetDateTimeValue value) const -> const DomRef&;
  auto operator=(Decimal128Value value) const -> const DomRef&;
  auto operator=(ObjectIdValue value) const -> const DomRef&;
  auto operator=(BsonTimestampValue value) const -> const DomRef&;
  auto operator=(const ExtensionValue& value) const -> const DomRef&;
  auto operator=(DomView value) const -> const DomRef&;
  auto operator=(const Dom& value) const -> const DomRef&;
  auto operator=(const DomRef& value) const -> const DomRef&;
  // NOLINTEND(cppcoreguidelines-c-copy-assignment-signature)
  auto operator=(const DomRef& value) -> DomRef&;

  /// Object member insert-or-update. Returns false if not an Object or if the
  /// key/value contains invalid UTF-8.
  template <class V>
  auto set(std::string_view key, V&& value) const -> bool;

  /// On an Object, returns the existing Array member for `key` or inserts an
  /// empty Array. Returns an empty DomRef if not an Object, `key` is invalid
  /// UTF-8, or `key` already holds a non-Array value.
  auto ensure_array(std::string_view key) const -> DomRef;

  /// On an Object, returns the existing Object member for `key` or inserts an
  /// empty Object. Returns an empty DomRef if not an Object, `key` is invalid
  /// UTF-8, or `key` already holds a non-Object value.
  auto ensure_object(std::string_view key) const -> DomRef;

  /// Array element append. Returns a DomRef to the new element, or an empty
  /// DomRef if this node is not an Array or the value is invalid UTF-8.
  template <class V>
  auto push_back(V&& value) const -> DomRef;

  /// Append an empty Array to an Array node and return a handle to it.
  auto emplace_array() const -> DomRef;

  /// Append an empty Object to an Array node and return a handle to it.
  auto emplace_object() const -> DomRef;

  /// Remove a member by key from an Object. Returns true if removed.
  auto erase(std::string_view key) const noexcept -> bool;

  /// Remove an element by index from an Array. Returns true if removed.
  auto erase(std::size_t index) const noexcept -> bool;

  /// Remove all elements/members from an Array or Object.
  void clear() const noexcept;

  friend auto operator==(const DomRef& a, const DomRef& b) -> bool { return a.view() == b.view(); }

  friend auto operator==(const DomRef& a, DomView b) -> bool { return a.view() == b; }

  template <class W>
  friend auto hosq_encode_custom_value(const DomRef& dom, W& writer) -> bool {
    return detail::encode_dom_value(dom.view(), writer);
  }

 private:
  friend class Dom;
  friend class DomArrayRef;
  friend class DomObjectRef;

  DomRef(detail::DomData* data, std::uint32_t root) noexcept;

  DomRef(detail::DomData* data, std::uint32_t pending_parent,
         std::vector<std::string> pending_keys) noexcept;

  auto ensure_container(std::string_view key, DomKind kind) const -> DomRef;
  auto emplace_container(DomKind kind) const -> DomRef;

  // A saved proxy may now point at a path that another edit already created.
  struct Destination {
    std::uint32_t node = detail::kDomNullIdx;
    std::size_t first_missing = 0;
  };

  [[nodiscard]] auto resolve() const noexcept -> Destination;
  [[nodiscard]] auto materialize(Destination dest, DomKind leaf_kind) const -> std::uint32_t;
  [[nodiscard]] auto materialize_as(DomKind leaf_kind) const -> std::uint32_t;

  auto try_set_leaf(detail::DomNode node) const -> bool;
  auto try_set_bytes(DomKind kind, std::uint8_t attribute, const void* ptr, std::size_t size) const
      -> bool;

  template <class T>
  auto try_set_pod(const T& value) const -> bool;

  detail::DomData* data_ = nullptr;
  mutable std::uint32_t root_ = detail::kDomNullIdx;
  mutable std::uint32_t pending_parent_ = detail::kDomNullIdx;
  mutable std::vector<std::string> pending_keys_;
};

/// Non-owning view over a DOM array. Supports indexed access and range-for.
class DomArrayView {
 public:
  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using iterator_concept = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = DomView;

    Iterator() = default;

    [[nodiscard]] auto operator*() const noexcept -> DomView;

    auto operator++() noexcept -> Iterator&;

    auto operator++(int) noexcept -> Iterator;

    friend auto operator==(const Iterator& a, const Iterator& b) noexcept -> bool {
      return a.data_ == b.data_ && a.pos_ == b.pos_;
    }

   private:
    friend class DomArrayView;

    Iterator(const detail::DomData* data, std::uint32_t pos) noexcept;

    const detail::DomData* data_ = nullptr;
    std::uint32_t pos_ = detail::kDomNullIdx;
  };

  DomArrayView() = default;

  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<DomView>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> DomView;

  [[nodiscard]] auto begin() const noexcept -> Iterator;

  [[nodiscard]] auto end() const noexcept -> Iterator;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

 private:
  friend class DomView;
  friend class DomArrayRef;

  DomArrayView(const detail::DomData* data, std::uint32_t root) noexcept;

  const detail::DomData* data_ = nullptr;
  std::uint32_t root_ = detail::kDomNullIdx;
};

/// Non-owning view over a DOM object. Supports key lookup (`obj["k"]`),
/// positional pair access (`obj[i]` -> `DomObjectView::Pair`), and range-for
/// with structured bindings (`for (auto [k, v] : obj)`).
class DomObjectView {
 public:
  struct Pair {
    DomView key;
    DomView value;

    [[nodiscard]] auto empty() const noexcept -> bool;

    [[nodiscard]] auto exists() const noexcept -> bool;

    explicit operator bool() const noexcept;

    friend auto operator==(const Pair& a, const Pair& b) -> bool = default;
  };

  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using iterator_concept = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = Pair;

    Iterator() = default;

    [[nodiscard]] auto operator*() const noexcept -> Pair;

    auto operator++() noexcept -> Iterator&;

    auto operator++(int) noexcept -> Iterator;

    friend auto operator==(const Iterator& a, const Iterator& b) noexcept -> bool {
      return a.data_ == b.data_ && a.pos_ == b.pos_;
    }

   private:
    friend class DomObjectView;

    Iterator(const detail::DomData* data, std::uint32_t pos) noexcept;

    const detail::DomData* data_ = nullptr;
    std::uint32_t pos_ = detail::kDomNullIdx;
  };

  DomObjectView() = default;

  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<Pair>;

  [[nodiscard]] auto at(std::string_view key) const noexcept -> std::optional<DomView>;

  [[nodiscard]] auto at(DomView key) const noexcept -> std::optional<DomView>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> Pair;

  [[nodiscard]] auto operator[](std::string_view key) const noexcept -> DomView;

  [[nodiscard]] auto begin() const noexcept -> Iterator;

  [[nodiscard]] auto end() const noexcept -> Iterator;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

 private:
  friend class DomView;
  friend class DomObjectRef;

  DomObjectView(const detail::DomData* data, std::uint32_t root) noexcept;

  const detail::DomData* data_ = nullptr;
  std::uint32_t root_ = detail::kDomNullIdx;
};

/// Non-owning mutable view over a DOM array. Supports range-for yielding DomRef.
class DomArrayRef {
 public:
  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using iterator_concept = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = DomRef;

    Iterator() = default;

    [[nodiscard]] auto operator*() const noexcept -> DomRef;

    auto operator++() noexcept -> Iterator&;

    auto operator++(int) noexcept -> Iterator;

    friend auto operator==(const Iterator& a, const Iterator& b) noexcept -> bool {
      return a.data_ == b.data_ && a.pos_ == b.pos_;
    }

   private:
    friend class DomArrayRef;

    Iterator(detail::DomData* data, std::uint32_t pos) noexcept;

    detail::DomData* data_ = nullptr;
    std::uint32_t pos_ = detail::kDomNullIdx;
  };

  DomArrayRef() = default;

  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<DomRef>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> DomRef;

  [[nodiscard]] auto begin() const noexcept -> Iterator;

  [[nodiscard]] auto end() const noexcept -> Iterator;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomArrayView() const noexcept;

 private:
  friend class DomRef;

  DomArrayRef(detail::DomData* data, std::uint32_t root) noexcept;

  detail::DomData* data_ = nullptr;
  std::uint32_t root_ = detail::kDomNullIdx;
};

/// Non-owning mutable view over a DOM object. Supports range-for with
/// structured bindings (`for (auto [k, v] : *obj)` where `v` is `DomRef`).
class DomObjectRef {
 public:
  struct Pair {
    DomView key;
    DomRef value;

    [[nodiscard]] auto empty() const noexcept -> bool;

    [[nodiscard]] auto exists() const noexcept -> bool;

    explicit operator bool() const noexcept;
  };

  class Iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using iterator_concept = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = Pair;

    Iterator() = default;

    [[nodiscard]] auto operator*() const noexcept -> Pair;

    auto operator++() noexcept -> Iterator&;

    auto operator++(int) noexcept -> Iterator;

    friend auto operator==(const Iterator& a, const Iterator& b) noexcept -> bool {
      return a.data_ == b.data_ && a.pos_ == b.pos_;
    }

   private:
    friend class DomObjectRef;

    Iterator(detail::DomData* data, std::uint32_t pos) noexcept;

    detail::DomData* data_ = nullptr;
    std::uint32_t pos_ = detail::kDomNullIdx;
  };

  DomObjectRef() = default;

  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<Pair>;

  [[nodiscard]] auto at(std::string_view key) const noexcept -> std::optional<DomRef>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> Pair;

  [[nodiscard]] auto operator[](std::string_view key) const -> DomRef;

  [[nodiscard]] auto begin() const noexcept -> Iterator;

  [[nodiscard]] auto end() const noexcept -> Iterator;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomObjectView() const noexcept;

 private:
  friend class DomRef;

  DomObjectRef(detail::DomData* data, std::uint32_t root) noexcept;

  detail::DomData* data_ = nullptr;
  std::uint32_t root_ = detail::kDomNullIdx;
};

/// Format-independent DOM backed by an owned or borrowed arena and indexed node
/// list. Supports fast read/write, zero-copy DomView traversal, and in-place
/// mutation via DomRef.
///
/// Not thread-safe. Even const access can decode strings in place.
/// Synchronize access to a shared document, including its views and handles,
/// or use independent documents with separate writable buffers.
class Dom {
 public:
  Dom() = default;
  ~Dom() = default;

  /// Preallocate node slots. Keys count as nodes. Capacity grows on demand.
  explicit Dom(std::size_t initial_nodes) : Dom() { data_.reserve_initial(initial_nodes); }

  [[nodiscard]] auto node_capacity() const noexcept -> std::size_t { return data_.nodes.capacity(); }

  /// Discard the current value, retaining storage for the next parse.
  /// Invalidates all views, references and iterators and ends any input loan.
  /// Omit this call to keep the previous value if parsing fails.
  void reset() noexcept;

  Dom(const Dom&) = default;
  Dom(Dom&&) noexcept = default;

  auto operator=(const Dom& other) -> Dom& {
    if (this != &other) *this = Dom(other);
    return *this;
  }

  auto operator=(Dom&& other) noexcept -> Dom& {
    if (this != &other) data_ = std::move(other.data_);
    return *this;
  }

  explicit Dom(DomView view);

  [[nodiscard]] static auto null() -> Dom;
  [[nodiscard]] static auto array() -> Dom;
  [[nodiscard]] static auto object() -> Dom;

  [[nodiscard]] auto view() const noexcept -> DomView;

  // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor)
  explicit(false) operator DomView() const noexcept;

  [[nodiscard]] auto root() noexcept -> DomRef;

  [[nodiscard]] auto empty() const noexcept -> bool;

  [[nodiscard]] auto exists() const noexcept -> bool;

  explicit operator bool() const noexcept;

  [[nodiscard]] auto kind() const noexcept -> DomKind;

  template <DomKind... Ks>
    requires(sizeof...(Ks) > 0)
  [[nodiscard]] auto is() const noexcept -> bool;

  template <class T>
  [[nodiscard]] auto is() const noexcept -> bool;

  template <DomKind K>
  [[nodiscard]] auto as() const -> std::optional<DomKindValueT<K>>;

  template <DomKind K>
  [[nodiscard]] auto as() -> std::optional<detail::DomKindMutValueT<K>>;

  template <class T>
  [[nodiscard]] auto as() const -> std::optional<T>;

  template <class T>
  [[nodiscard]] auto as() -> std::optional<T>;

  /// Element count for Array/Object, or 0 for other kinds.
  [[nodiscard]] auto size() const noexcept -> std::size_t;

  [[nodiscard]] auto contains(std::string_view key) const noexcept -> bool;

  [[nodiscard]] auto at(std::size_t index) const noexcept -> std::optional<DomView>;

  [[nodiscard]] auto at(std::string_view key) const noexcept -> std::optional<DomView>;

  [[nodiscard]] auto at(std::size_t index) noexcept -> std::optional<DomRef>;

  [[nodiscard]] auto at(std::string_view key) noexcept -> std::optional<DomRef>;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) const noexcept -> DomView;

  [[nodiscard]] auto operator[](std::string_view key) const noexcept -> DomView;

  template <std::integral I>
    requires(!std::same_as<std::remove_cvref_t<I>, bool>)
  [[nodiscard]] auto operator[](I index) noexcept -> DomRef;

  [[nodiscard]] auto operator[](std::string_view key) -> DomRef;

  template <class V>
  auto set(std::string_view key, V&& value) -> bool;

  auto ensure_array(std::string_view key) -> DomRef;

  auto ensure_object(std::string_view key) -> DomRef;

  template <class V>
  auto push_back(V&& value) -> DomRef;

  auto emplace_array() -> DomRef;

  auto emplace_object() -> DomRef;

  auto erase(std::string_view key) noexcept -> bool;

  auto erase(std::size_t index) noexcept -> bool;

  void clear() noexcept;

  /// Rebuild the arena containing only reachable nodes, reclaiming space from
  /// erased or overwritten values. This also decodes remaining strings and
  /// releases a borrowed input buffer. Reacquire handles and views afterward.
  void compact();

  template <class Fn>
  void for_each_element(Fn&& fn) const;

  template <class Fn>
  void for_each_pair(Fn&& fn) const;

  friend auto operator==(const Dom& a, const Dom& b) -> bool { return a.view() == b.view(); }

  friend auto operator==(const Dom& a, DomView b) -> bool { return a.view() == b; }

  template <class W>
  friend auto hosq_encode_custom_value(const Dom& dom, W& writer) -> bool {
    return detail::encode_dom_value(dom.view(), writer);
  }

 private:
  friend struct detail::DomInternalAccess;

  explicit Dom(detail::DomData&& data) noexcept;

  detail::DomData data_;
};

/// Read-only DOM with N inline node slots, including keys and containers.
/// Strings borrow writable input. Keep it alive and exclusive until reset,
/// successful replacement or destruction. Views do not extend this lifetime.
template <std::size_t N>
class StaticDom {
 public:
  // A user-provided constructor also avoids zeroing unused slots for {}.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  StaticDom() noexcept
      : data_(N ? detail::DomData::node_storage(&slots_[0]) : nullptr,
              static_cast<std::uint32_t>(N)) {}

  ~StaticDom() = default;
  StaticDom(const StaticDom&) = delete;
  auto operator=(const StaticDom&) -> StaticDom& = delete;
  StaticDom(StaticDom&&) = delete;
  auto operator=(StaticDom&&) -> StaticDom& = delete;

  [[nodiscard]] static constexpr auto node_capacity() noexcept -> std::size_t { return N; }

  [[nodiscard]] auto empty() const noexcept -> bool { return data_.nodes.empty(); }

  [[nodiscard]] auto view() const& noexcept -> DomView {
    return empty() ? DomView{} : DomView(&data_, 0);
  }

  auto view() const&& -> DomView = delete;

  /// End the input borrow and invalidate all views.
  void reset() noexcept {
    data_.nodes.clear();
    data_.wire = {};
  }

 private:
  friend struct detail::DomInternalAccess;

  static_assert(N <= detail::kDomNullIdx);
  static_assert(N <= std::numeric_limits<std::size_t>::max() / sizeof(detail::DomNode));
  static_assert(std::is_trivially_destructible_v<detail::DomNode>);

  // The byte array implicitly creates storage for the DomNode array in C++20.
  // Parsers write each node before publishing it, just as in try_prepare_block.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  alignas(detail::DomNode) std::byte slots_[N ? N * sizeof(detail::DomNode) : 1];
  detail::DomData data_;
};

/// Reader that replays any hosq::DomView (or hosq::Dom) through standard HOSQ
/// pipelines.
/// Not thread-safe. Use independent readers and documents across threads.
class DomReader : public ReaderBase<DomReader> {
  struct Frame {
    std::uint32_t next_after = detail::kDomNullIdx;
    bool is_object = false;
  };

 public:
  using input_type = DomView;

  struct state_type {
    detail::DocumentStorage* document_storage{};
    const detail::DomData* data = nullptr;
    std::uint32_t root_idx = detail::kDomNullIdx;
    std::uint32_t next_idx = detail::kDomNullIdx;
    std::uint32_t current_idx = detail::kDomNullIdx;
    bool started = false;
    bool finished = false;
    std::vector<Frame> frames;
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    mutable detail::ErrorInfo failure = detail::ErrorInfo::ok();

    struct Checkpoint {
      std::uint32_t next_idx = detail::kDomNullIdx;
      std::uint32_t current_idx = detail::kDomNullIdx;
      bool started = false;
      bool finished = false;
      std::vector<Frame> frames;
      Token token{};
    };

    [[nodiscard]] auto checkpoint() const -> Checkpoint;

    void rollback(Checkpoint c);
  };

  void reset(state_type& s, input_type in) const;

  auto next_token_impl(state_type& s) const -> bool;

  [[nodiscard]] auto current_token(const state_type& s) const -> const Token&;

  [[nodiscard]] auto input(const state_type& s) const -> BytesView;

  void report_error(const state_type& s, Error e) const;

  void clear_error(const state_type& s) const noexcept;

  [[nodiscard]] auto error(const state_type& s) const -> Error;

  auto read_string_source(const state_type& s, std::string_view& out) const -> bool;

  auto read_string(const state_type& s, std::string& out) const -> bool;

  auto read_bytes(const state_type& s, BytesValue& out) const -> bool;

  auto read_semantic(const state_type& s, SemanticNumber& out) const -> bool;

  auto read_semantic(const state_type& s, bool& out) const -> bool;

  auto read_semantic(const state_type& s, std::nullptr_t&) const -> bool;

  auto read_semantic(const state_type& s, InstantValue& out) const -> bool;

  auto read_semantic(const state_type& s, LocalDateValue& out) const -> bool;

  auto read_semantic(const state_type& s, LocalTimeValue& out) const -> bool;

  auto read_semantic(const state_type& s, LocalDateTimeValue& out) const -> bool;

  auto read_semantic(const state_type& s, OffsetDateTimeValue& out) const -> bool;

  auto read_semantic(const state_type& s, Decimal128Value& out) const -> bool;

  auto read_semantic(const state_type& s, ObjectIdValue& out) const -> bool;

  auto read_semantic(const state_type& s, BsonTimestampValue& out) const -> bool;

  auto read_semantic(const state_type& s, ExtensionValue& out) const -> bool;

 private:
  template <class T>
  auto read_pod_semantic(const state_type& s, T& out, std::string_view why) const -> bool;

  static auto current_node(const state_type& s) noexcept -> const detail::DomNode*;

  static auto context_for(DomKind kind) noexcept -> std::uint8_t;

  static auto emit_node(state_type& s, std::uint32_t idx, bool is_root) -> bool;
};

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

// Exact storage types are a two-way mapping. Numeric conversions and
// owning string copies are policies of DomView::as<T>(), not new kinds.
template <DomKind K, class T>
struct DomValue {
  static auto type_for(std::integral_constant<DomKind, K>) -> std::type_identity<T>;

  static consteval auto kind_for(std::type_identity<T>) -> DomKind { return K; }
};

template <class... Values>
struct DomValueTypes : Values... {
  using Values::type_for...;
  using Values::kind_for...;
};

using DomTypes = DomValueTypes<
    DomValue<DomKind::Null, std::nullptr_t>, DomValue<DomKind::Bool, bool>,
    DomValue<DomKind::Int64, std::int64_t>, DomValue<DomKind::Uint64, std::uint64_t>,
    DomValue<DomKind::Double, double>, DomValue<DomKind::String, std::string_view>,
    DomValue<DomKind::Binary, BytesValue>, DomValue<DomKind::Array, DomArrayView>,
    DomValue<DomKind::Object, DomObjectView>, DomValue<DomKind::Instant, InstantValue>,
    DomValue<DomKind::LocalDate, LocalDateValue>, DomValue<DomKind::LocalTime, LocalTimeValue>,
    DomValue<DomKind::LocalDateTime, LocalDateTimeValue>,
    DomValue<DomKind::OffsetDateTime, OffsetDateTimeValue>,
    DomValue<DomKind::Decimal128, Decimal128Value>, DomValue<DomKind::ObjectId, ObjectIdValue>,
    DomValue<DomKind::BsonTimestamp, BsonTimestampValue>,
    DomValue<DomKind::Extension, ExtensionValue>>;

template <class T>
inline constexpr DomKind dom_kind_for = DomTypes::kind_for(std::type_identity<T>{});

}  // namespace hosq::detail

namespace hosq {

template <DomKind K>
struct DomKindValueType {
  using type =
      typename decltype(detail::DomTypes::type_for(std::integral_constant<DomKind, K>{}))::type;
};

}  // namespace hosq

namespace hosq::detail {

template <class T>
auto dom_read_pod(std::string_view arena, std::uint64_t offset) noexcept -> T {
  T value{};
  std::memcpy(&value, arena.data() + offset, sizeof(T));
  return value;
}

struct DomInternalAccess {
  static auto make(DomData&& data) -> Dom;

  static auto storage(Dom& doc) noexcept -> DomData& { return doc.data_; }

  template <std::size_t N>
  static auto storage(StaticDom<N>& doc) noexcept -> DomData& {
    return doc.data_;
  }

  // Only an empty document can lend its slots without invalidating a
  // published value on a failed parse.
  static void stage(Dom& source, DomData& next) noexcept {
    if (source.empty() && source.node_capacity()) {
      next.take_nodes(source.data_);
    }
  }

  static void stage(Dom& source, Dom& next) noexcept { stage(source, next.data_); }

  static void restore_reservation(Dom& out, std::size_t capacity) {
    if (out.empty() && !out.node_capacity()) out.data_.reserve_initial(capacity);
  }

  static auto equal_keys(const DomData& data, std::uint32_t a, std::uint32_t b) -> bool {
    return DomView::equal(DomView(&data, a), DomView(&data, b), true);
  }

  static auto nodes(DomView view) noexcept -> std::span<const DomNode>;

  static auto root(DomView view) noexcept -> std::uint32_t;

  static auto string_at(DomView view, const DomNode& n) noexcept -> std::string_view {
    return view.data_->string_at(n);
  }

  // Do not read beyond a string into mutable or borrowed storage.
  static auto immutable_arena_size(DomView view) noexcept -> std::size_t {
    return view.data_ && !view.data_->wire.restore ? view.data_->owned_bytes().size() : 0;
  }

  static auto payload_bound(DomView view) noexcept -> std::uint64_t {
    if (!view.data_) return 0;
    if (view.data_->shared_payloads) return view.data_->payload_bytes();
    return view.data_->bytes().size();
  }

  static auto arena(DomView view) noexcept -> std::string_view;
};

inline DomData::DomData(const DomData& other)
    : nodes(other.nodes),
      all_reachable(other.all_reachable),
      shared_payloads(other.shared_payloads),
      cached_first(other.cached_first),
      cached_last(other.cached_last) {
  arena.assign(other.bytes());
  wire.restore = other.wire.restore;
}

inline auto DomData::operator=(const DomData& other) -> DomData& {
  if (this != &other) *this = DomData(other);
  return *this;
}

inline void DomData::detach() {
  if (block && block_bytes) {
    arena.assign(bytes());
    block_bytes = 0;
    // append_bytes may still be reading its source from this block,
    // even if the nodes have already grown into a separate allocation.
    return;
  }
  if (wire.external.empty()) return;
  arena.assign(wire.external.data(), wire.external.size());
  wire.external = {};
}

inline auto DomData::payload_bytes() const noexcept -> std::uint64_t {
  // Scan contiguous slots without chasing links or building a stack.
  std::uint64_t result = 0;
  for (const auto& node : nodes) {
    const auto keep = static_cast<std::uint32_t>(node.has_bytes());
    result += node.count & (0u - keep);
  }
  return result;
}

inline auto DomData::measure_live(std::uint32_t root) const -> LiveSize {
  LiveSize live;
  if (root == 0 && all_reachable) {
    live.nodes = static_cast<std::uint32_t>(nodes.size());
    live.bytes = payload_bytes();
  } else {
    // Follow only descendants. A subtree root may have siblings of its own.
    std::vector<std::uint32_t> resume;
    auto index = root;
    for (;;) {
      const auto& node = nodes[index];
      ++live.nodes;
      index = index == root ? kDomNullIdx : node.next_sibling;
      if (node.is_container() && node.count != 0) {
        if (index != kDomNullIdx) resume.push_back(index);
        index = node.index;
      } else if (node.has_bytes()) {
        live.bytes += node.count;
      }
      if (index == kDomNullIdx) {
        if (resume.empty()) break;
        index = resume.back();
        resume.pop_back();
      }
    }
  }
  return live;
}

// Use the newly appended slots as a work queue. Keys and values are ordinary
// siblings, including non-string keys that have children of their own.
// The source may be this very DOM. Keep only indices and node copies across
// push_back, and leave every original link untouched until the copy is done.
inline auto DomData::copy_links(const DomData& src, std::uint32_t root) -> DomNode {
  auto append_children = [&](DomNode parent) -> DomNode {
    if (!parent.is_container() || !parent.count) return parent;
    auto child = dom_first_child(parent);
    const auto first = static_cast<std::uint32_t>(nodes.size());
    while (child != kDomNullIdx) {
      auto entry = src.nodes[child];
      child = entry.next_sibling;
      if (child != kDomNullIdx) entry.next_sibling = static_cast<std::uint32_t>(nodes.size() + 1);
      nodes.push_back(entry);
    }
    parent.set_children(first, static_cast<std::uint32_t>(nodes.size() - 1));
    return parent;
  };

  const auto begin = nodes.size();
  auto detached = append_children(src.nodes[root]);
  detached.next_sibling = kDomNullIdx;
  for (auto i = begin; i < nodes.size(); ++i) {
    if (!nodes[i].is_container()) continue;
    const auto parent = append_children(nodes[i]);
    nodes[i] = parent;
  }
  return detached;
}

inline void DomData::pack_bytes(const DomData& src, std::uint64_t byte_count) {
  const auto source = src.bytes();
  if (byte_count >= (std::uint64_t{1} << 48) || byte_count > arena.max_size()) {
#if defined(__cpp_exceptions)
    throw std::bad_array_new_length{};
#else
    std::terminate();
#endif
  }
  const auto size = static_cast<std::size_t>(byte_count);
  auto pack = [&](char* output, std::size_t) noexcept -> std::size_t {
    std::size_t offset = 0;
    for (auto& n : nodes) {
      if (!n.has_bytes()) continue;
      const auto* payload = source.data() + n.offset();
      if (n.kind == DomKind::String && n.aux == kDomDeferredString) {
        src.wire.restore(payload, source.data() + source.size(), output + offset, n.count);
        n.aux = 0;
      } else if (n.count) {
        std::memcpy(output + offset, payload, n.count);
      }
      n.set_offset_unchecked(offset);
      offset += n.count;
    }
    return offset;
  };
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  arena.resize_and_overwrite(size, pack);
#else
  arena.resize(size);
  pack(arena.data(), size);
#endif
}

inline auto DomData::clone(std::uint32_t root) const -> DomData {
  const auto live = measure_live(root);
  DomData fresh;
  if (live.nodes == nodes.size()) {
    // All indices are already valid. A bulk copy trims spare node slots.
    fresh.nodes = nodes;
  } else {
    fresh.nodes.reserve(live.nodes);
    fresh.nodes.emplace_back();
    fresh.nodes[0] = fresh.copy_links(*this, root);
  }
  fresh.pack_bytes(*this, live.bytes);
  fresh.all_reachable = true;
  return fresh;
}

inline void DomData::compact() {
  if (!nodes.empty()) *this = clone(0);
}

inline auto DomData::array_position(const DomNode& array, std::size_t index) const noexcept
    -> Position {
  if (array.kind != DomKind::Array || index >= array.count) return {};
  Position pos{.value = dom_first_child(array)};
  for (std::size_t i = 0; i < index; ++i)
    pos = {.previous = pos.value, .value = nodes[pos.value].next_sibling};
  return pos;
}

inline auto DomData::find_member(const DomNode& object, std::string_view key) const noexcept
    -> Position {
  if (object.kind != DomKind::Object) return {};
  auto previous = kDomNullIdx;
  for (auto k = dom_first_child(object); k != kDomNullIdx;) {
    const auto& name = nodes[k];
    if (name.kind == DomKind::String && string_at(name) == key)
      return {.previous = previous, .value = name.next_sibling};
    previous = name.next_sibling;
    k = nodes[previous].next_sibling;
  }
  return {};
}

// A pending object path may append keys before its value is installed.
// Offsets into this arena survive detachment and string reallocation.
inline auto DomData::offset_of(std::string_view text) const noexcept -> std::optional<std::size_t> {
  if (text.empty()) return std::nullopt;
  const auto storage = bytes();
  const std::less<> before;
  if (before(text.data(), storage.data()) ||
      before(storage.data() + storage.size(), text.data() + text.size()))
    return std::nullopt;
  return static_cast<std::size_t>(text.data() - storage.data());
}

inline auto DomData::append_member(std::uint32_t object, std::string_view key, DomKind kind)
    -> std::uint32_t {
  const auto off = append_bytes(key.data(), key.size());
  const auto key_idx = static_cast<std::uint32_t>(nodes.size());
  const auto value_idx = key_idx + 1;
  nodes.push_back(
      DomNode::leaf(DomKind::String, 0, value_idx, static_cast<std::uint32_t>(key.size()), off));
  nodes.push_back(DomNode{.kind = kind});
  // Appending nodes can relocate the parent.
  append_child(nodes[object], key_idx, value_idx);
  return value_idx;
}

inline auto DomData::append_bytes(const void* ptr, std::size_t size) -> std::uint64_t {
  detach();
  const auto offset = static_cast<std::uint64_t>(arena.size());
  if (size != 0) arena.append(static_cast<const char*>(ptr), size);
  return offset;
}

inline auto DomData::copy_subtree(const DomData& src, std::uint32_t root) -> DomNode {
  const auto begin = nodes.size();
  auto result = copy_links(src, root);
  // Edits append replacement bytes. Within this DOM the original offsets
  // remain valid until compact() repacks every live node together.
  if (&src == this) {
    if (result.has_bytes() || nodes.size() != begin) shared_payloads = true;
    return result;
  }

  auto copy_payload = [&](DomNode& node) -> void {
    if (!node.has_bytes()) return;
    const auto payload = src.string_at(node);
    node.set_offset(append_bytes(payload.data(), payload.size()));
    if (node.kind == DomKind::String && node.aux == kDomDeferredString) node.aux = 0;
  };
  copy_payload(result);
  for (auto i = begin; i < nodes.size(); ++i) copy_payload(nodes[i]);
  return result;
}

}  // namespace hosq::detail

namespace hosq {

inline auto DomObjectView::Pair::empty() const noexcept -> bool { return value.empty(); }

inline auto DomObjectView::Pair::exists() const noexcept -> bool { return !empty(); }

inline DomObjectView::Pair::operator bool() const noexcept { return !empty(); }

inline DomView::DomView(const detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline auto DomView::empty() const noexcept -> bool {
  return data_ == nullptr || root_ >= data_->nodes.size();
}

inline auto DomView::exists() const noexcept -> bool { return !empty(); }

inline DomView::operator bool() const noexcept { return !empty(); }

inline auto DomView::kind() const noexcept -> DomKind {
  return empty() ? DomKind::Null : node().kind;
}

template <DomKind... Ks>
  requires(sizeof...(Ks) > 0)
auto DomView::is() const noexcept -> bool {
  if (empty()) return false;
  const auto k = node().kind;
  return ((k == Ks) || ...);
}

template <class T>
auto DomView::is() const noexcept -> bool {
  using U = std::remove_cvref_t<T>;
  if constexpr (std::same_as<U, std::string>) {
    return is<DomKind::String>();
  } else if constexpr (std::integral<U> && !std::same_as<U, bool>) {
    return as<U>().has_value();
  } else if constexpr (std::floating_point<U>) {
    return is<DomKind::Double, DomKind::Int64, DomKind::Uint64>();
  } else {
    return is<detail::dom_kind_for<U>>();
  }
}

template <DomKind K>
auto DomView::as() const -> std::optional<DomKindValueT<K>> {
  if (empty() || node().kind != K) return std::nullopt;
  const auto& n = node();
  const std::string_view arena = data_->bytes();
  if constexpr (K == DomKind::Null) {
    return nullptr;
  } else if constexpr (K == DomKind::Bool) {
    return n.aux != 0;
  } else if constexpr (K == DomKind::Int64) {
    return std::bit_cast<std::int64_t>(n.bits());
  } else if constexpr (K == DomKind::Uint64) {
    return static_cast<std::uint64_t>(n.bits());
  } else if constexpr (K == DomKind::Double) {
    return std::bit_cast<double>(n.bits());
  } else if constexpr (K == DomKind::String) {
    return data_->string_at(n);
  } else if constexpr (K == DomKind::Binary) {
    BytesValue out;
    out.subtype = n.aux;
    out.value.resize(n.count);
    if (n.count != 0) std::memcpy(out.value.data(), arena.data() + n.offset(), n.count);
    return out;
  } else if constexpr (K == DomKind::Array) {
    return DomArrayView(data_, root_);
  } else if constexpr (K == DomKind::Object) {
    return DomObjectView(data_, root_);
  } else if constexpr (K == DomKind::Extension) {
    ExtensionValue out;
    out.type = std::bit_cast<std::int8_t>(n.aux);
    out.payload.resize(n.count);
    if (n.count != 0) std::memcpy(out.payload.data(), arena.data() + n.offset(), n.count);
    return out;
  } else {
    static_assert(std::is_trivially_copyable_v<DomKindValueT<K>>);
    return detail::dom_read_pod<DomKindValueT<K>>(arena, n.offset());
  }
}

template <class T>
auto DomView::as() const -> std::optional<T> {
  if (empty()) return std::nullopt;
  using U = std::remove_cvref_t<T>;
  const auto& n = node();
  if constexpr (std::same_as<U, std::string>) {
    if (n.kind != DomKind::String) return std::nullopt;
    return std::string(data_->string_at(n));
  } else if constexpr (std::integral<U> && !std::same_as<U, bool>) {
    if (n.kind == DomKind::Int64) {
      const auto v = std::bit_cast<std::int64_t>(n.bits());
      if (std::in_range<U>(v)) return static_cast<U>(v);
    } else if (n.kind == DomKind::Uint64) {
      if (std::in_range<U>(static_cast<std::uint64_t>(n.bits()))) return static_cast<U>(n.bits());
    }
    return std::nullopt;
  } else if constexpr (std::floating_point<U>) {
    if (n.kind == DomKind::Double) return static_cast<U>(std::bit_cast<double>(n.bits()));
    if (n.kind == DomKind::Int64) return static_cast<U>(std::bit_cast<std::int64_t>(n.bits()));
    if (n.kind == DomKind::Uint64) return static_cast<U>(n.bits());
    return std::nullopt;
  } else {
    return as<detail::dom_kind_for<U>>();
  }
}

inline auto DomView::size() const noexcept -> std::size_t {
  if (empty()) return 0;
  return node().is_container() ? node().count : 0;
}

inline auto DomView::contains(std::string_view key) const noexcept -> bool {
  return at(key).has_value();
}

inline auto DomView::at(std::size_t index) const noexcept -> std::optional<DomView> {
  if (empty() || node().kind != DomKind::Array || index >= node().count) return std::nullopt;
  if (index == 0) return subview(detail::dom_first_child(node()));
  if (index + 1 == node().count) return subview(data_->last_child(node()));
  return subview(data_->array_position(node(), index).value);
}

inline auto DomView::at(std::string_view key) const noexcept -> std::optional<DomView> {
  if (empty()) return std::nullopt;
  const auto pos = data_->find_member(node(), key);
  if (pos.value == detail::kDomNullIdx) return std::nullopt;
  return subview(pos.value);
}

inline auto DomView::at(DomView key) const noexcept -> std::optional<DomView> {
  if (empty() || node().kind != DomKind::Object || key.empty()) return std::nullopt;
  for (std::uint32_t k = detail::dom_first_child(node()); k != detail::kDomNullIdx;) {
    const std::uint32_t v = data_->nodes[k].next_sibling;
    if (equal(subview(k), key, true)) return subview(v);
    k = data_->nodes[v].next_sibling;
  }
  return std::nullopt;
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomView::operator[](I index) const noexcept -> DomView {
  if constexpr (std::signed_integral<I>) {
    if (index < 0) return {};
  }
  const auto elem = at(static_cast<std::size_t>(index));
  return elem ? *elem : DomView{};
}

inline auto DomView::operator[](std::string_view key) const noexcept -> DomView {
  const auto val = at(key);
  return val ? *val : DomView{};
}

template <class Fn>
void DomView::for_each_element(Fn&& fn) const {
  auto&& visit = std::forward<Fn>(fn);
  if (empty() || node().kind != DomKind::Array) return;
  for (std::uint32_t pos = detail::dom_first_child(node()); pos != detail::kDomNullIdx;
       pos = data_->nodes[pos].next_sibling) {
    visit(subview(pos));
  }
}

template <class Fn>
void DomView::for_each_pair(Fn&& fn) const {
  auto&& visit = std::forward<Fn>(fn);
  if (empty() || node().kind != DomKind::Object) return;
  for (std::uint32_t k = detail::dom_first_child(node()); k != detail::kDomNullIdx;) {
    const std::uint32_t v = data_->nodes[k].next_sibling;
    visit(subview(k), subview(v));
    k = data_->nodes[v].next_sibling;
  }
}

inline auto DomView::clone() const -> Dom { return Dom(*this); }

inline auto DomView::node() const noexcept -> const detail::DomNode& { return data_->nodes[root_]; }

inline auto DomView::subview(std::uint32_t idx) const noexcept -> DomView { return {data_, idx}; }

inline auto DomView::equal(DomView a, DomView b, bool as_key) -> bool {
  if (a.empty() || b.empty()) return a.empty() && b.empty();
  const auto& na = a.node();
  const auto& nb = b.node();
  if (na.kind != nb.kind) return false;
  const std::string_view aa = a.data_->bytes();
  const std::string_view ab = b.data_->bytes();
  switch (na.kind) {
    case DomKind::Null:
      return true;
    case DomKind::Bool:
      return na.aux == nb.aux;
    case DomKind::Int64:
    case DomKind::Uint64:
      return na.bits() == nb.bits();
    case DomKind::Double:
      // Map key equality also compares NaN significands, ignoring the sign.
      if (as_key && (na.bits() & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)
        return (na.bits() & 0x7fffffffffffffffULL) == (nb.bits() & 0x7fffffffffffffffULL);
      return std::bit_cast<double>(na.bits()) == std::bit_cast<double>(nb.bits());
    case DomKind::String:
      return a.data_->string_at(na) == b.data_->string_at(nb);
    case DomKind::Binary:
    case DomKind::Extension:
      return na.aux == nb.aux && na.count == nb.count &&
             (na.count == 0 ||
              std::memcmp(aa.data() + na.offset(), ab.data() + nb.offset(), na.count) == 0);
    case DomKind::Instant:
      return detail::dom_read_pod<InstantValue>(aa, na.offset()) ==
             detail::dom_read_pod<InstantValue>(ab, nb.offset());
    case DomKind::LocalDate:
      return detail::dom_read_pod<LocalDateValue>(aa, na.offset()) ==
             detail::dom_read_pod<LocalDateValue>(ab, nb.offset());
    case DomKind::LocalTime:
      return detail::dom_read_pod<LocalTimeValue>(aa, na.offset()) ==
             detail::dom_read_pod<LocalTimeValue>(ab, nb.offset());
    case DomKind::LocalDateTime:
      return detail::dom_read_pod<LocalDateTimeValue>(aa, na.offset()) ==
             detail::dom_read_pod<LocalDateTimeValue>(ab, nb.offset());
    case DomKind::OffsetDateTime:
      return detail::dom_read_pod<OffsetDateTimeValue>(aa, na.offset()) ==
             detail::dom_read_pod<OffsetDateTimeValue>(ab, nb.offset());
    case DomKind::Decimal128:
      return detail::dom_read_pod<Decimal128Value>(aa, na.offset()) ==
             detail::dom_read_pod<Decimal128Value>(ab, nb.offset());
    case DomKind::ObjectId:
      return detail::dom_read_pod<ObjectIdValue>(aa, na.offset()) ==
             detail::dom_read_pod<ObjectIdValue>(ab, nb.offset());
    case DomKind::BsonTimestamp:
      return detail::dom_read_pod<BsonTimestampValue>(aa, na.offset()) ==
             detail::dom_read_pod<BsonTimestampValue>(ab, nb.offset());
    case DomKind::Array: {
      if (na.count != nb.count) return false;
      std::uint32_t pa = detail::dom_first_child(na);
      std::uint32_t pb = detail::dom_first_child(nb);
      while (pa != detail::kDomNullIdx && pb != detail::kDomNullIdx) {
        if (!equal(a.subview(pa), b.subview(pb), as_key)) return false;
        pa = a.data_->nodes[pa].next_sibling;
        pb = b.data_->nodes[pb].next_sibling;
      }
      return pa == detail::kDomNullIdx && pb == detail::kDomNullIdx;
    }
    case DomKind::Object: {
      if (na.count != nb.count) return false;
      std::uint32_t ka = detail::dom_first_child(na);
      std::uint32_t kb = detail::dom_first_child(nb);
      while (ka != detail::kDomNullIdx && kb != detail::kDomNullIdx) {
        const std::uint32_t va = a.data_->nodes[ka].next_sibling;
        const std::uint32_t vb = b.data_->nodes[kb].next_sibling;
        if (!equal(a.subview(ka), b.subview(kb), true)) {
          // The common prefix is paired. In the remaining members, match
          // the nth occurrence of each key to its nth occurrence in b.
          const auto next = [](DomView obj, std::uint32_t key) -> std::uint32_t {
            const auto value = obj.data_->nodes[key].next_sibling;
            return obj.data_->nodes[value].next_sibling;
          };
          for (auto k = ka; k != detail::kDomNullIdx; k = next(a, k)) {
            const auto key = a.subview(k);
            std::uint32_t skip = 0;
            for (auto prev = ka; prev != k; prev = next(a, prev))
              if (equal(a.subview(prev), key, true)) ++skip;
            auto other = kb;
            for (; other != detail::kDomNullIdx; other = next(b, other)) {
              if (!equal(b.subview(other), key, true)) continue;
              if (skip == 0) break;
              --skip;
            }
            if (other == detail::kDomNullIdx ||
                !equal(a.subview(a.data_->nodes[k].next_sibling),
                       b.subview(b.data_->nodes[other].next_sibling), as_key))
              return false;
          }
          return true;
        }
        if (!equal(a.subview(va), b.subview(vb), as_key)) return false;
        ka = a.data_->nodes[va].next_sibling;
        kb = b.data_->nodes[vb].next_sibling;
      }
      return ka == detail::kDomNullIdx && kb == detail::kDomNullIdx;
    }
  }
  return false;
}

inline DomRef::DomRef(detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline DomRef::DomRef(detail::DomData* data, std::uint32_t pending_parent,
                      std::vector<std::string> pending_keys) noexcept
    : data_(data), pending_parent_(pending_parent), pending_keys_(std::move(pending_keys)) {}

inline auto DomRef::empty() const noexcept -> bool {
  return data_ == nullptr || root_ >= data_->nodes.size();
}

inline auto DomRef::exists() const noexcept -> bool { return !empty(); }

inline DomRef::operator bool() const noexcept { return !empty(); }

inline auto DomRef::view() const noexcept -> DomView { return {data_, root_}; }

inline DomRef::operator DomView() const noexcept { return view(); }

inline auto DomRef::kind() const noexcept -> DomKind { return view().kind(); }

template <DomKind... Ks>
  requires(sizeof...(Ks) > 0)
auto DomRef::is() const noexcept -> bool {
  return view().is<Ks...>();
}

template <class T>
auto DomRef::is() const noexcept -> bool {
  return view().is<T>();
}

template <DomKind K>
auto DomRef::as() const -> std::optional<detail::DomKindMutValueT<K>> {
  if constexpr (K == DomKind::Array) {
    if (empty() || data_->nodes[root_].kind != DomKind::Array) return std::nullopt;
    return DomArrayRef(data_, root_);
  } else if constexpr (K == DomKind::Object) {
    if (empty() || data_->nodes[root_].kind != DomKind::Object) return std::nullopt;
    return DomObjectRef(data_, root_);
  } else {
    return view().as<K>();
  }
}

template <class T>
auto DomRef::as() const -> std::optional<T> {
  using U = std::remove_cvref_t<T>;
  if constexpr (std::same_as<U, DomArrayRef>) {
    return as<DomKind::Array>();
  } else if constexpr (std::same_as<U, DomObjectRef>) {
    return as<DomKind::Object>();
  } else {
    return view().as<T>();
  }
}

inline auto DomRef::size() const noexcept -> std::size_t { return view().size(); }

inline auto DomRef::contains(std::string_view key) const noexcept -> bool {
  return view().contains(key);
}

inline auto DomRef::resolve() const noexcept -> Destination {
  if (!empty()) return {.node = root_};
  if (!data_ || pending_parent_ >= data_->nodes.size() || pending_keys_.empty()) return {};
  auto current = pending_parent_;
  for (std::size_t i = 0; i < pending_keys_.size(); ++i) {
    const auto& node = data_->nodes[current];
    if (node.kind != DomKind::Object) return {};
    const auto next = data_->find_member(node, pending_keys_[i]).value;
    if (next == detail::kDomNullIdx) return {.node = current, .first_missing = i};
    current = next;
  }
  return {.node = current, .first_missing = pending_keys_.size()};
}

inline auto DomRef::materialize(Destination dest, DomKind leaf_kind) const -> std::uint32_t {
  if (dest.node == detail::kDomNullIdx) return detail::kDomNullIdx;
  data_->all_reachable = false;
  if (pending_keys_.empty()) return dest.node;
  auto current = dest.node;
  for (auto i = dest.first_missing; i < pending_keys_.size(); ++i) {
    const auto kind = i + 1 == pending_keys_.size() ? leaf_kind : DomKind::Object;
    current = data_->append_member(current, pending_keys_[i], kind);
  }
  root_ = current;
  pending_parent_ = detail::kDomNullIdx;
  pending_keys_.clear();
  return root_;
}

inline auto DomRef::materialize_as(DomKind leaf_kind) const -> std::uint32_t {
  return materialize(resolve(), leaf_kind);
}

inline auto DomRef::at(std::size_t index) const noexcept -> std::optional<DomRef> {
  const auto element = view().at(index);
  if (!element) return std::nullopt;
  return DomRef(data_, element->root_);
}

inline auto DomRef::at(std::string_view key) const noexcept -> std::optional<DomRef> {
  const auto member = view().at(key);
  if (!member) return std::nullopt;
  return DomRef(data_, member->root_);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomRef::operator[](I index) const noexcept -> DomRef {
  if constexpr (std::signed_integral<I>) {
    if (index < 0) return {};
  }
  auto elem = at(static_cast<std::size_t>(index));
  return std::move(elem).value_or(DomRef{});
}

inline auto DomRef::operator[](std::string_view key) const -> DomRef {
  if (data_ == nullptr) return {};
  if (!empty()) {
    if (data_->nodes[root_].kind != DomKind::Object) return {};
    if (const auto existing = view().at(key)) return {data_, existing->root_};
    if (detail::invalid_utf8_offset(key) != key.size()) return {};
    std::vector<std::string> path;
    path.emplace_back(key);
    return {data_, root_, std::move(path)};
  }
  if (pending_parent_ != detail::kDomNullIdx && !pending_keys_.empty()) {
    if (detail::invalid_utf8_offset(key) != key.size()) return {};
    std::vector<std::string> path = pending_keys_;
    path.emplace_back(key);
    return {data_, pending_parent_, std::move(path)};
  }
  return {};
}

inline auto DomRef::clone() const -> Dom { return Dom(view()); }

inline auto DomRef::try_set_leaf(detail::DomNode node) const -> bool {
  const auto idx = materialize_as(DomKind::Null);
  if (idx == detail::kDomNullIdx) return false;
  data_->replace(idx, node);
  return true;
}

inline auto DomRef::try_set_bytes(DomKind kind, std::uint8_t attribute, const void* ptr,
                                  std::size_t size) const -> bool {
  const auto idx = materialize_as(DomKind::Null);
  if (idx == detail::kDomNullIdx) return false;
  const auto offset = data_->append_bytes(ptr, size);
  data_->replace(idx, detail::DomNode::leaf(kind, attribute, detail::kDomNullIdx,
                                            static_cast<std::uint32_t>(size), offset));
  return true;
}

template <class T>
auto DomRef::try_set_pod(const T& value) const -> bool {
  static_assert(std::is_trivially_copyable_v<T>);
  return try_set_bytes(detail::dom_kind_for<T>, 0, &value, sizeof(T));
}

inline auto DomRef::try_set(std::nullptr_t) const -> bool { return try_set_leaf({.index = 0}); }

inline auto DomRef::try_set(bool value) const -> bool {
  return try_set_leaf({.kind = DomKind::Bool, .aux = static_cast<std::uint8_t>(value), .index = 0});
}

template <std::signed_integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomRef::try_set(I value) const -> bool {
  detail::DomNode node{.kind = DomKind::Int64};
  node.set_bits(std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(value)));
  return try_set_leaf(node);
}

template <std::unsigned_integral U>
  requires(!std::same_as<std::remove_cvref_t<U>, bool>)
auto DomRef::try_set(U value) const -> bool {
  const auto u = static_cast<std::uint64_t>(value);
  detail::DomNode node{.kind =
                           u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                               ? DomKind::Int64
                               : DomKind::Uint64};
  node.set_bits(u);
  return try_set_leaf(node);
}

inline auto DomRef::try_set(double value) const -> bool {
  detail::DomNode node{.kind = DomKind::Double};
  node.set_bits(std::bit_cast<std::uint64_t>(value));
  return try_set_leaf(node);
}

inline auto DomRef::try_set(std::string_view value) const -> bool {
  if (!data_ || detail::invalid_utf8_offset(value) != value.size()) return false;
  if (const auto offset = data_->offset_of(value)) {
    data_->shared_payloads = true;
    return try_set_leaf(detail::DomNode::leaf(DomKind::String, 0, detail::kDomNullIdx,
                                              static_cast<std::uint32_t>(value.size()), *offset));
  }
  return try_set_bytes(DomKind::String, 0, value.data(), value.size());
}

inline auto DomRef::try_set(const char* value) const -> bool {
  return value != nullptr && try_set(std::string_view(value));
}

inline auto DomRef::try_set(const std::string& value) const -> bool {
  return try_set(std::string_view(value));
}

inline auto DomRef::try_set(const BytesValue& value) const -> bool {
  return try_set_bytes(DomKind::Binary, value.subtype, value.value.data(), value.value.size());
}

inline auto DomRef::try_set(InstantValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(LocalDateValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(LocalTimeValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(LocalDateTimeValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(OffsetDateTimeValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(Decimal128Value value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(ObjectIdValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(BsonTimestampValue value) const -> bool { return try_set_pod(value); }

inline auto DomRef::try_set(const ExtensionValue& value) const -> bool {
  return try_set_bytes(DomKind::Extension, std::bit_cast<std::uint8_t>(value.type),
                       value.payload.data(), value.payload.size());
}

inline auto DomRef::try_set(DomView value) const -> bool {
  if (value.empty()) return false;
  if (data_ == value.data_ && root_ == value.root_) return true;
  const auto dest = resolve();
  if (dest.node == detail::kDomNullIdx) return false;

  // The destination can be a missing path inside the source itself.
  // Copy before adding any keys so the new path is not part of the copy.
  data_->all_reachable = false;
  const auto replacement = data_->copy_subtree(*value.data_, value.root_);
  const auto idx = materialize(dest, DomKind::Null);
  data_->replace(idx, replacement);
  return true;
}

inline auto DomRef::try_set(const Dom& value) const -> bool { return try_set(value.view()); }

inline auto DomRef::try_set(const DomRef& value) const -> bool { return try_set(value.view()); }

// A const proxy writes through to the referenced DOM node.
// NOLINTBEGIN(cppcoreguidelines-c-copy-assignment-signature)
inline auto DomRef::operator=(std::nullptr_t) const -> const DomRef& {
  (void)try_set(nullptr);
  return *this;
}

inline auto DomRef::operator=(bool value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

template <std::signed_integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomRef::operator=(I value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

template <std::unsigned_integral U>
  requires(!std::same_as<std::remove_cvref_t<U>, bool>)
auto DomRef::operator=(U value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(double value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(std::string_view value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const char* value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const std::string& value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const BytesValue& value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(InstantValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(LocalDateValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(LocalTimeValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(LocalDateTimeValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(OffsetDateTimeValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(Decimal128Value value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(ObjectIdValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(BsonTimestampValue value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const ExtensionValue& value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(DomView value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const Dom& value) const -> const DomRef& {
  (void)try_set(value);
  return *this;
}

inline auto DomRef::operator=(const DomRef& value) const -> const DomRef& {
  if (this != &value) (void)try_set(value.view());
  return *this;
}

// NOLINTEND(cppcoreguidelines-c-copy-assignment-signature)

inline auto DomRef::operator=(const DomRef& value) -> DomRef& {
  if (this != &value) (void)try_set(value.view());
  return *this;
}

template <class V>
auto DomRef::set(std::string_view key, V&& value) const -> bool {
  return (*this)[key].try_set(std::forward<V>(value));
}

inline auto DomRef::ensure_container(std::string_view key, DomKind kind) const -> DomRef {
  if (!data_ || detail::invalid_utf8_offset(key) != key.size()) return {};
  const auto offset = empty() ? data_->offset_of(key) : std::nullopt;
  const auto object = materialize_as(DomKind::Object);
  if (object == detail::kDomNullIdx || data_->nodes[object].kind != DomKind::Object) return {};
  if (offset) key = data_->bytes().substr(*offset, key.size());
  if (const auto existing = DomView(data_, object).at(key)) {
    if (existing->kind() != kind) return {};
    return {data_, existing->root_};
  }
  return {data_, data_->append_member(object, key, kind)};
}

inline auto DomRef::ensure_array(std::string_view key) const -> DomRef {
  return ensure_container(key, DomKind::Array);
}

inline auto DomRef::ensure_object(std::string_view key) const -> DomRef {
  return ensure_container(key, DomKind::Object);
}

template <class V>
auto DomRef::push_back(V&& value) const -> DomRef {
  const auto dest = resolve();
  if (dest.node == detail::kDomNullIdx) return {};
  if (dest.first_missing == pending_keys_.size() && data_->nodes[dest.node].kind != DomKind::Array)
    return {};

  // Read the value before creating any missing keys. It can be an
  // ancestor of this array or a string view into the current arena.
  const auto idx = static_cast<std::uint32_t>(data_->nodes.size());
  data_->nodes.emplace_back();
  // Character arrays use the same null-terminated string overload as pointers.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
  const bool ok = DomRef(data_, idx).try_set(std::forward<V>(value));
  if (!ok) data_->nodes.resize(idx);
  const auto arr_idx = materialize(dest, DomKind::Array);
  if (!ok) return {};
  auto& arr = data_->nodes[arr_idx];
  data_->append_child(arr, idx, idx);
  return {data_, idx};
}

inline auto DomRef::emplace_container(DomKind kind) const -> DomRef {
  const auto arr_idx = materialize_as(DomKind::Array);
  if (arr_idx == detail::kDomNullIdx || data_->nodes[arr_idx].kind != DomKind::Array) return {};
  const auto idx = static_cast<std::uint32_t>(data_->nodes.size());
  data_->nodes.push_back(detail::DomNode{.kind = kind});
  data_->append_child(data_->nodes[arr_idx], idx, idx);
  return {data_, idx};
}

inline auto DomRef::emplace_array() const -> DomRef { return emplace_container(DomKind::Array); }

inline auto DomRef::emplace_object() const -> DomRef { return emplace_container(DomKind::Object); }

inline auto DomRef::erase(std::string_view key) const noexcept -> bool {
  if (empty()) return false;
  auto& obj = data_->nodes[root_];
  const auto pos = data_->find_member(obj, key);
  if (pos.value == detail::kDomNullIdx) return false;
  data_->unlink_child(obj, pos.previous, pos.value);
  return true;
}

inline auto DomRef::erase(std::size_t index) const noexcept -> bool {
  if (empty()) return false;
  auto& arr = data_->nodes[root_];
  const auto pos = data_->array_position(arr, index);
  if (pos.value == detail::kDomNullIdx) return false;
  data_->unlink_child(arr, pos.previous, pos.value);
  return true;
}

inline void DomRef::clear() const noexcept {
  if (empty()) return;
  data_->all_reachable = false;
  auto& n = data_->nodes[root_];
  if (!n.is_container()) return;
  n.count = 0;
  n.set_children(detail::kDomNullIdx, detail::kDomNullIdx);
}

inline DomArrayView::Iterator::Iterator(const detail::DomData* data, std::uint32_t pos) noexcept
    : data_(data), pos_(pos) {}

inline auto DomArrayView::Iterator::operator*() const noexcept -> DomView { return {data_, pos_}; }

inline auto DomArrayView::Iterator::operator++() noexcept -> Iterator& {
  if (data_ != nullptr && pos_ != detail::kDomNullIdx) pos_ = data_->nodes[pos_].next_sibling;
  return *this;
}

inline auto DomArrayView::Iterator::operator++(int) noexcept -> Iterator {
  Iterator copy = *this;
  ++*this;
  return copy;
}

inline DomArrayView::DomArrayView(const detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline auto DomArrayView::size() const noexcept -> std::size_t {
  return (data_ == nullptr || root_ >= data_->nodes.size()) ? 0 : data_->nodes[root_].count;
}

inline auto DomArrayView::empty() const noexcept -> bool { return size() == 0; }

inline auto DomArrayView::at(std::size_t index) const noexcept -> std::optional<DomView> {
  return view().at(index);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomArrayView::operator[](I index) const noexcept -> DomView {
  return view()[index];
}

inline auto DomArrayView::begin() const noexcept -> Iterator {
  if (empty()) return end();
  return {data_, detail::dom_first_child(data_->nodes[root_])};
}

inline auto DomArrayView::end() const noexcept -> Iterator { return {data_, detail::kDomNullIdx}; }

inline auto DomArrayView::view() const noexcept -> DomView { return {data_, root_}; }

inline DomArrayView::operator DomView() const noexcept { return view(); }

inline DomObjectView::Iterator::Iterator(const detail::DomData* data, std::uint32_t pos) noexcept
    : data_(data), pos_(pos) {}

inline auto DomObjectView::Iterator::operator*() const noexcept -> Pair {
  const std::uint32_t v = data_->nodes[pos_].next_sibling;
  return {.key = DomView(data_, pos_), .value = DomView(data_, v)};
}

inline auto DomObjectView::Iterator::operator++() noexcept -> Iterator& {
  if (data_ && pos_ != detail::kDomNullIdx) pos_ = data_->next_key(pos_);
  return *this;
}

inline auto DomObjectView::Iterator::operator++(int) noexcept -> Iterator {
  Iterator copy = *this;
  ++*this;
  return copy;
}

inline DomObjectView::DomObjectView(const detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline auto DomObjectView::size() const noexcept -> std::size_t {
  return (data_ == nullptr || root_ >= data_->nodes.size()) ? 0 : data_->nodes[root_].count;
}

inline auto DomObjectView::empty() const noexcept -> bool { return size() == 0; }

inline auto DomObjectView::at(std::size_t index) const noexcept -> std::optional<Pair> {
  if (index >= size()) return std::nullopt;
  auto it = begin();
  for (std::size_t i = 0; i < index; ++i) ++it;
  return *it;
}

inline auto DomObjectView::at(std::string_view key) const noexcept -> std::optional<DomView> {
  return view().at(key);
}

inline auto DomObjectView::at(DomView key) const noexcept -> std::optional<DomView> {
  return view().at(key);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomObjectView::operator[](I index) const noexcept -> Pair {
  if constexpr (std::signed_integral<I>) {
    if (index < 0) return {};
  }
  const auto m = at(static_cast<std::size_t>(index));
  return m ? *m : Pair{};
}

inline auto DomObjectView::operator[](std::string_view key) const noexcept -> DomView {
  return view()[key];
}

inline auto DomObjectView::begin() const noexcept -> Iterator {
  if (empty()) return end();
  return {data_, detail::dom_first_child(data_->nodes[root_])};
}

inline auto DomObjectView::end() const noexcept -> Iterator { return {data_, detail::kDomNullIdx}; }

inline auto DomObjectView::view() const noexcept -> DomView { return {data_, root_}; }

inline DomObjectView::operator DomView() const noexcept { return view(); }

inline auto DomObjectRef::Pair::empty() const noexcept -> bool { return value.empty(); }

inline auto DomObjectRef::Pair::exists() const noexcept -> bool { return !empty(); }

inline DomObjectRef::Pair::operator bool() const noexcept { return !empty(); }

inline DomArrayRef::Iterator::Iterator(detail::DomData* data, std::uint32_t pos) noexcept
    : data_(data), pos_(pos) {}

inline auto DomArrayRef::Iterator::operator*() const noexcept -> DomRef { return {data_, pos_}; }

inline auto DomArrayRef::Iterator::operator++() noexcept -> Iterator& {
  if (data_ != nullptr && pos_ != detail::kDomNullIdx) pos_ = data_->nodes[pos_].next_sibling;
  return *this;
}

inline auto DomArrayRef::Iterator::operator++(int) noexcept -> Iterator {
  Iterator copy = *this;
  ++*this;
  return copy;
}

inline DomArrayRef::DomArrayRef(detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline auto DomArrayRef::size() const noexcept -> std::size_t {
  return (data_ == nullptr || root_ >= data_->nodes.size()) ? 0 : data_->nodes[root_].count;
}

inline auto DomArrayRef::empty() const noexcept -> bool { return size() == 0; }

inline auto DomArrayRef::at(std::size_t index) const noexcept -> std::optional<DomRef> {
  return DomRef(data_, root_).at(index);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomArrayRef::operator[](I index) const noexcept -> DomRef {
  return DomRef(data_, root_)[index];
}

inline auto DomArrayRef::begin() const noexcept -> Iterator {
  if (empty()) return end();
  return {data_, detail::dom_first_child(data_->nodes[root_])};
}

inline auto DomArrayRef::end() const noexcept -> Iterator { return {data_, detail::kDomNullIdx}; }

inline auto DomArrayRef::view() const noexcept -> DomView { return {data_, root_}; }

inline DomArrayRef::operator DomView() const noexcept { return view(); }

inline DomArrayRef::operator DomArrayView() const noexcept { return {data_, root_}; }

inline DomObjectRef::Iterator::Iterator(detail::DomData* data, std::uint32_t pos) noexcept
    : data_(data), pos_(pos) {}

inline auto DomObjectRef::Iterator::operator*() const noexcept -> Pair {
  if (data_ == nullptr || pos_ == detail::kDomNullIdx) return {};
  return Pair{.key = DomView(data_, pos_), .value = DomRef(data_, data_->nodes[pos_].next_sibling)};
}

inline auto DomObjectRef::Iterator::operator++() noexcept -> Iterator& {
  if (data_ && pos_ != detail::kDomNullIdx) pos_ = data_->next_key(pos_);
  return *this;
}

inline auto DomObjectRef::Iterator::operator++(int) noexcept -> Iterator {
  Iterator copy = *this;
  ++*this;
  return copy;
}

inline DomObjectRef::DomObjectRef(detail::DomData* data, std::uint32_t root) noexcept
    : data_(data), root_(root) {}

inline auto DomObjectRef::size() const noexcept -> std::size_t {
  return (data_ == nullptr || root_ >= data_->nodes.size()) ? 0 : data_->nodes[root_].count;
}

inline auto DomObjectRef::empty() const noexcept -> bool { return size() == 0; }

inline auto DomObjectRef::at(std::size_t index) const noexcept -> std::optional<Pair> {
  if (index >= size()) return std::nullopt;
  auto it = begin();
  for (std::size_t i = 0; i < index; ++i) ++it;
  return *it;
}

inline auto DomObjectRef::at(std::string_view key) const noexcept -> std::optional<DomRef> {
  return DomRef(data_, root_).at(key);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto DomObjectRef::operator[](I index) const noexcept -> Pair {
  if constexpr (std::signed_integral<I>) {
    if (index < 0) return {};
  }
  auto mem = at(static_cast<std::size_t>(index));
  return std::move(mem).value_or(Pair{});
}

inline auto DomObjectRef::operator[](std::string_view key) const -> DomRef {
  return DomRef(data_, root_)[key];
}

inline auto DomObjectRef::begin() const noexcept -> Iterator {
  if (empty()) return end();
  return {data_, detail::dom_first_child(data_->nodes[root_])};
}

inline auto DomObjectRef::end() const noexcept -> Iterator { return {data_, detail::kDomNullIdx}; }

inline auto DomObjectRef::view() const noexcept -> DomView { return {data_, root_}; }

inline DomObjectRef::operator DomView() const noexcept { return view(); }

inline DomObjectRef::operator DomObjectView() const noexcept { return {data_, root_}; }

inline Dom::Dom(detail::DomData&& data) noexcept : data_(std::move(data)) {}

inline Dom::Dom(DomView view) : Dom() {
  if (!view.empty()) data_ = view.data_->clone(view.root_);
}

inline void Dom::reset() noexcept {
  data_.nodes.clear();
  data_.arena.clear();
  data_.block_bytes = 0;
  data_.wire = {};
  data_.all_reachable = false;
  data_.shared_payloads = false;
  data_.cached_first = data_.cached_last = detail::kDomNullIdx;
}

inline auto Dom::null() -> Dom {
  detail::DomData data;
  data.nodes.push_back(detail::DomNode{.kind = DomKind::Null});
  return Dom(std::move(data));
}

inline auto Dom::array() -> Dom {
  detail::DomData data;
  data.nodes.push_back(detail::DomNode{.kind = DomKind::Array});
  return Dom(std::move(data));
}

inline auto Dom::object() -> Dom {
  detail::DomData data;
  data.nodes.push_back(detail::DomNode{.kind = DomKind::Object});
  return Dom(std::move(data));
}

inline auto Dom::view() const noexcept -> DomView {
  return data_.nodes.empty() ? DomView{} : DomView(&data_, 0);
}

inline Dom::operator DomView() const noexcept { return view(); }

inline auto Dom::root() noexcept -> DomRef {
  return data_.nodes.empty() ? DomRef{} : DomRef(&data_, 0);
}

inline auto Dom::empty() const noexcept -> bool { return data_.nodes.empty(); }

inline auto Dom::exists() const noexcept -> bool { return !empty(); }

inline Dom::operator bool() const noexcept { return !empty(); }

inline auto Dom::kind() const noexcept -> DomKind { return view().kind(); }

template <DomKind... Ks>
  requires(sizeof...(Ks) > 0)
auto Dom::is() const noexcept -> bool {
  return view().template is<Ks...>();
}

template <class T>
auto Dom::is() const noexcept -> bool {
  return view().template is<T>();
}

template <DomKind K>
auto Dom::as() const -> std::optional<DomKindValueT<K>> {
  return view().template as<K>();
}

template <DomKind K>
auto Dom::as() -> std::optional<detail::DomKindMutValueT<K>> {
  return root().template as<K>();
}

template <class T>
auto Dom::as() const -> std::optional<T> {
  return view().template as<T>();
}

template <class T>
auto Dom::as() -> std::optional<T> {
  return root().template as<T>();
}

inline auto Dom::size() const noexcept -> std::size_t { return view().size(); }

inline auto Dom::contains(std::string_view key) const noexcept -> bool {
  return view().contains(key);
}

inline auto Dom::at(std::size_t index) const noexcept -> std::optional<DomView> {
  return view().at(index);
}

inline auto Dom::at(std::string_view key) const noexcept -> std::optional<DomView> {
  return view().at(key);
}

inline auto Dom::at(std::size_t index) noexcept -> std::optional<DomRef> { return root().at(index); }

inline auto Dom::at(std::string_view key) noexcept -> std::optional<DomRef> {
  return root().at(key);
}

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto Dom::operator[](I index) const noexcept -> DomView {
  return view()[index];
}

inline auto Dom::operator[](std::string_view key) const noexcept -> DomView { return view()[key]; }

template <std::integral I>
  requires(!std::same_as<std::remove_cvref_t<I>, bool>)
auto Dom::operator[](I index) noexcept -> DomRef {
  return root()[index];
}

inline auto Dom::operator[](std::string_view key) -> DomRef { return root()[key]; }

template <class V>
auto Dom::set(std::string_view key, V&& value) -> bool {
  return root().set(key, std::forward<V>(value));
}

inline auto Dom::ensure_array(std::string_view key) -> DomRef { return root().ensure_array(key); }

inline auto Dom::ensure_object(std::string_view key) -> DomRef { return root().ensure_object(key); }

template <class V>
auto Dom::push_back(V&& value) -> DomRef {
  return root().push_back(std::forward<V>(value));
}

inline auto Dom::emplace_array() -> DomRef { return root().emplace_array(); }

inline auto Dom::emplace_object() -> DomRef { return root().emplace_object(); }

inline auto Dom::erase(std::string_view key) noexcept -> bool { return root().erase(key); }

inline auto Dom::erase(std::size_t index) noexcept -> bool { return root().erase(index); }

inline void Dom::clear() noexcept { root().clear(); }

inline void Dom::compact() { data_.compact(); }

template <class Fn>
void Dom::for_each_element(Fn&& fn) const {
  view().for_each_element(std::forward<Fn>(fn));
}

template <class Fn>
void Dom::for_each_pair(Fn&& fn) const {
  view().for_each_pair(std::forward<Fn>(fn));
}

}  // namespace hosq

namespace hosq::detail {

inline auto DomInternalAccess::make(DomData&& data) -> Dom { return Dom(std::move(data)); }

inline auto DomInternalAccess::nodes(DomView view) noexcept -> std::span<const DomNode> {
  return view.data_ ? std::span<const DomNode>(view.data_->nodes) : std::span<const DomNode>{};
}

inline auto DomInternalAccess::root(DomView view) noexcept -> std::uint32_t { return view.root_; }

inline auto DomInternalAccess::arena(DomView view) noexcept -> std::string_view {
  return view.data_ ? view.data_->bytes() : std::string_view{};
}

}  // namespace hosq::detail

namespace hosq {

inline auto DomReader::state_type::checkpoint() const -> Checkpoint {
  return {.next_idx = next_idx,
          .current_idx = current_idx,
          .started = started,
          .finished = finished,
          .frames = frames,
          .token = token};
}

inline void DomReader::state_type::rollback(Checkpoint c) {
  next_idx = c.next_idx;
  current_idx = c.current_idx;
  started = c.started;
  finished = c.finished;
  frames = std::move(c.frames);
  token = c.token;
}

inline void DomReader::reset(state_type& s, input_type in) const {
  s = {};
  if (in.empty()) return;
  s.data = in.data_;
  s.root_idx = in.root_;
  s.next_idx = in.root_;
}

inline auto DomReader::next_token_impl(state_type& s) const -> bool {
  if (s.failure) return false;
  if (s.data == nullptr || s.root_idx >= s.data->nodes.size()) {
    s.failure = {.code = ErrorCode::invalid_state, .offset = 0, .detail = "DOM has no value"};
    s.token = {.offset = 0, .length = 0, .type = TokenType::Error, .context = 0};
    return false;
  }
  if (s.finished) {
    s.token = {.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    return true;
  }
  if (!s.started) {
    s.started = true;
    return emit_node(s, s.root_idx, true);
  }
  while (!s.frames.empty()) {
    if (s.next_idx == detail::kDomNullIdx) {
      const auto frame = s.frames.back();
      s.frames.pop_back();
      s.next_idx = frame.next_after;
      s.current_idx = detail::kDomNullIdx;
      s.token = {.offset = 0,
                 .length = 0,
                 .type = frame.is_object ? TokenType::ObjectEnd : TokenType::ArrayEnd,
                 .context = 0};
      return true;
    }
    return emit_node(s, s.next_idx, false);
  }
  s.finished = true;
  s.current_idx = detail::kDomNullIdx;
  s.token = {.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
  return true;
}

inline auto DomReader::current_token(const state_type& s) const -> const Token& { return s.token; }

inline auto DomReader::input(const state_type& s) const -> BytesView {
  if (s.data == nullptr) return {nullptr, 0};
  return {::hosq::detail::byte_data(s.data->bytes().data()), s.data->bytes().size()};
}

inline void DomReader::report_error(const state_type& s, Error e) const {
  if (!s.failure)
    s.failure = detail::ErrorInfo{.code = e.code, .offset = e.offset, .detail = e.detail};
}

inline void DomReader::clear_error(const state_type& s) const noexcept {
  s.failure = detail::ErrorInfo::ok();
}

inline auto DomReader::error(const state_type& s) const -> Error {
  return static_cast<Error>(s.failure);
}

inline auto DomReader::read_string_source(const state_type& s, std::string_view& out) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != DomKind::String) {
    report_error(s, {.code = ErrorCode::type_mismatch,
                     .offset = s.token.offset,
                     .detail = "expected DOM string"});
    return false;
  }
  out = s.data->string_at(*n);
  return true;
}

inline auto DomReader::read_string(const state_type& s, std::string& out) const -> bool {
  std::string_view sv;
  if (!read_string_source(s, sv)) return false;
  out.assign(sv);
  return true;
}

inline auto DomReader::read_bytes(const state_type& s, BytesValue& out) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != DomKind::Binary) {
    report_error(s, {.code = ErrorCode::type_mismatch,
                     .offset = s.token.offset,
                     .detail = "expected DOM binary"});
    return false;
  }
  out.subtype = n->aux;
  out.value.resize(n->count);
  if (n->count != 0) std::memcpy(out.value.data(), s.data->bytes().data() + n->offset(), n->count);
  return true;
}

inline auto DomReader::read_semantic(const state_type& s, SemanticNumber& out) const -> bool {
  const auto* n = current_node(s);
  if (!n) return false;
  if (n->kind == DomKind::Int64) {
    const auto v = std::bit_cast<std::int64_t>(n->bits());
    out.value = v;
    out.negative_integer = v < 0;
    return true;
  }
  if (n->kind == DomKind::Uint64) {
    out.value = static_cast<std::uint64_t>(n->bits());
    out.negative_integer = false;
    return true;
  }
  if (n->kind == DomKind::Double) {
    out.value = std::bit_cast<double>(n->bits());
    out.negative_integer = false;
    return true;
  }
  report_error(
      s,
      {.code = ErrorCode::type_mismatch, .offset = s.token.offset, .detail = "expected DOM number"});
  return false;
}

inline auto DomReader::read_semantic(const state_type& s, bool& out) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != DomKind::Bool) {
    report_error(s, {.code = ErrorCode::type_mismatch,
                     .offset = s.token.offset,
                     .detail = "expected DOM boolean"});
    return false;
  }
  out = n->aux != 0;
  return true;
}

inline auto DomReader::read_semantic(const state_type& s, std::nullptr_t&) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != DomKind::Null) {
    report_error(
        s,
        {.code = ErrorCode::type_mismatch, .offset = s.token.offset, .detail = "expected DOM null"});
    return false;
  }
  return true;
}

inline auto DomReader::read_semantic(const state_type& s, InstantValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM instant");
}

inline auto DomReader::read_semantic(const state_type& s, LocalDateValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM local date");
}

inline auto DomReader::read_semantic(const state_type& s, LocalTimeValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM local time");
}

inline auto DomReader::read_semantic(const state_type& s, LocalDateTimeValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM local datetime");
}

inline auto DomReader::read_semantic(const state_type& s, OffsetDateTimeValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM offset datetime");
}

inline auto DomReader::read_semantic(const state_type& s, Decimal128Value& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM decimal128");
}

inline auto DomReader::read_semantic(const state_type& s, ObjectIdValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM object id");
}

inline auto DomReader::read_semantic(const state_type& s, BsonTimestampValue& out) const -> bool {
  return read_pod_semantic(s, out, "expected DOM bson timestamp");
}

inline auto DomReader::read_semantic(const state_type& s, ExtensionValue& out) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != DomKind::Extension) {
    report_error(s, {.code = ErrorCode::type_mismatch,
                     .offset = s.token.offset,
                     .detail = "expected DOM extension"});
    return false;
  }
  out.type = std::bit_cast<std::int8_t>(n->aux);
  out.payload.resize(n->count);
  if (n->count != 0) std::memcpy(out.payload.data(), s.data->bytes().data() + n->offset(), n->count);
  return true;
}

template <class T>
auto DomReader::read_pod_semantic(const state_type& s, T& out, std::string_view why) const -> bool {
  const auto* n = current_node(s);
  if (!n || n->kind != detail::dom_kind_for<T>) {
    report_error(s, {.code = ErrorCode::type_mismatch, .offset = s.token.offset, .detail = why});
    return false;
  }
  out = detail::dom_read_pod<T>(s.data->bytes(), n->offset());
  return true;
}

inline auto DomReader::current_node(const state_type& s) noexcept -> const detail::DomNode* {
  if (s.failure || s.data == nullptr || s.current_idx >= s.data->nodes.size()) return nullptr;
  return &s.data->nodes[s.current_idx];
}

inline auto DomReader::context_for(DomKind kind) noexcept -> std::uint8_t {
  using C = detail::NativeContext;
  switch (kind) {
    case DomKind::Null:
      return static_cast<std::uint8_t>(C::null);
    case DomKind::Bool:
      return static_cast<std::uint8_t>(C::boolean);
    case DomKind::Int64:
    case DomKind::Uint64:
    case DomKind::Double:
      return static_cast<std::uint8_t>(C::number);
    case DomKind::String:
      return static_cast<std::uint8_t>(C::string);
    case DomKind::Binary:
      return static_cast<std::uint8_t>(C::binary);
    case DomKind::Instant:
    case DomKind::LocalDate:
    case DomKind::LocalTime:
    case DomKind::LocalDateTime:
    case DomKind::OffsetDateTime:
      return static_cast<std::uint8_t>(C::datetime);
    case DomKind::Decimal128:
    case DomKind::ObjectId:
    case DomKind::BsonTimestamp:
    case DomKind::Extension:
      return static_cast<std::uint8_t>(C::extension);
    case DomKind::Array:
    case DomKind::Object:
      return static_cast<std::uint8_t>(C::none);
  }
  return static_cast<std::uint8_t>(C::none);
}

inline auto DomReader::emit_node(state_type& s, std::uint32_t idx, bool is_root) -> bool {
  const auto& n = s.data->nodes[idx];
  s.current_idx = idx;
  const std::uint32_t after = is_root ? detail::kDomNullIdx : n.next_sibling;
  if (n.kind == DomKind::Object) {
    s.frames.push_back({.next_after = after, .is_object = true});
    s.next_idx = detail::dom_first_child(n);
    s.token = {.offset = idx, .length = 0, .type = TokenType::ObjectBegin, .context = 0};
    return true;
  }
  if (n.kind == DomKind::Array) {
    s.frames.push_back({.next_after = after, .is_object = false});
    s.next_idx = detail::dom_first_child(n);
    s.token = {.offset = idx, .length = 0, .type = TokenType::ArrayBegin, .context = 0};
    return true;
  }
  s.next_idx = after;
  // A Reader token exposes decoded bytes at its offset, including to custom
  // steps which slice input() directly.
  if (n.kind == DomKind::String && n.aux == detail::kDomDeferredString) (void)s.data->string_at(n);
  const auto offset = (n.kind == DomKind::String || n.kind == DomKind::Binary)
                          ? static_cast<std::size_t>(n.offset())
                          : static_cast<std::size_t>(idx);
  const auto len = (n.kind == DomKind::String || n.kind == DomKind::Binary)
                       ? static_cast<std::size_t>(n.count)
                       : std::size_t{0};
  s.token = {
      .offset = offset, .length = len, .type = TokenType::Scalar, .context = context_for(n.kind)};
  return true;
}

}  // namespace hosq

namespace hosq::detail {

template <class W>
auto encode_dom_node(DomView view, W& writer) -> bool {
  if (writer_error(writer)) return false;
  if (view.empty())
    return encode_error(writer, ErrorCode::invalid_state, "DOM has no value to encode");
  const auto nodes = DomInternalAccess::nodes(view);
  const auto arena = DomInternalAccess::arena(view);
  const auto& n = nodes[DomInternalAccess::root(view)];
  switch (n.kind) {
    case DomKind::Null:
      return encode_native_value(nullptr, writer);
    case DomKind::Bool:
      return encode_native_value(n.aux != 0, writer);
    case DomKind::Int64:
      return encode_native_value(std::bit_cast<std::int64_t>(n.bits()), writer);
    case DomKind::Uint64:
      return encode_native_value(static_cast<std::uint64_t>(n.bits()), writer);
    case DomKind::Double:
      return encode_native_value(std::bit_cast<double>(n.bits()), writer);
    case DomKind::String:
      return encode_native_value(DomInternalAccess::string_at(view, n), writer);
    case DomKind::Binary: {
      BytesValue bin;
      bin.subtype = n.aux;
      bin.value.resize(n.count);
      if (n.count != 0) std::memcpy(bin.value.data(), arena.data() + n.offset(), n.count);
      return encode_native_value(bin, writer);
    }
    case DomKind::Instant:
      return encode_native_value(dom_read_pod<InstantValue>(arena, n.offset()), writer);
    case DomKind::LocalDate:
      return encode_native_value(dom_read_pod<LocalDateValue>(arena, n.offset()), writer);
    case DomKind::LocalTime:
      return encode_native_value(dom_read_pod<LocalTimeValue>(arena, n.offset()), writer);
    case DomKind::LocalDateTime:
      return encode_native_value(dom_read_pod<LocalDateTimeValue>(arena, n.offset()), writer);
    case DomKind::OffsetDateTime:
      return encode_native_value(dom_read_pod<OffsetDateTimeValue>(arena, n.offset()), writer);
    case DomKind::Decimal128:
      return encode_native_value(dom_read_pod<Decimal128Value>(arena, n.offset()), writer);
    case DomKind::ObjectId:
      return encode_native_value(dom_read_pod<ObjectIdValue>(arena, n.offset()), writer);
    case DomKind::BsonTimestamp:
      return encode_native_value(dom_read_pod<BsonTimestampValue>(arena, n.offset()), writer);
    case DomKind::Extension: {
      ExtensionValue ext;
      ext.type = std::bit_cast<std::int8_t>(n.aux);
      ext.payload.resize(n.count);
      if (n.count != 0) std::memcpy(ext.payload.data(), arena.data() + n.offset(), n.count);
      return encode_native_value(ext, writer);
    }
    case DomKind::Array: {
      if (!encode_token(writer, TokenType::ArrayBegin)) return false;
      std::size_t elem_index = 0;
      const auto arr = view.as<DomArrayView>();
      if (!arr) return false;
      for (const auto elem : *arr) {
        if (!encode_at(
                writer, [&]() -> PathSegment { return PathSegment::element(elem_index); },
                [&]() -> bool { return encode_dom_node(elem, writer); }))
          return false;
        ++elem_index;
      }
      return encode_token(writer, TokenType::ArrayEnd);
    }
    case DomKind::Object: {
      if (!encode_token(writer, TokenType::ObjectBegin)) return false;
      std::size_t ordinal = 0;
      const auto obj = view.as<DomObjectView>();
      if (!obj) return false;
      for (const auto [key, val] : *obj) {
        if (const auto key_sv = key.as<DomKind::String>()) {
          if (!encode_mapping_member(
                  writer, ordinal,
                  [&]() -> PathSegment { return PathSegment::key(*key_sv, ordinal); },
                  [&]() -> bool { return encode_native_value(*key_sv, writer); },
                  [&]() -> bool { return encode_dom_node(val, writer); }))
            return false;
        } else {
          if (!encode_dom_node(key, writer)) return false;
          if (!encode_dom_node(val, writer)) return false;
        }
        ++ordinal;
      }
      return encode_token(writer, TokenType::ObjectEnd);
    }
  }
  return encode_error(writer, ErrorCode::invalid_state, "unknown DOM kind");
}

template <class W>
auto encode_dom_value(DomView dom, W& writer) -> bool {
  using Writer = std::remove_cvref_t<W>;
  using Active =
      std::conditional_t<use_fast_paths, ext::EncodeDom<Writer>, ext::EncodeDomDefault<Writer>>;
  return Active{}(dom, writer);
}

}  // namespace hosq::detail

namespace hosq::ext {

template <class W>
auto EncodeDomDefault<W>::operator()(DomView dom, W& writer) const -> bool {
  if (dom.empty())
    return ::hosq::detail::encode_error(writer, ErrorCode::invalid_state,
                                        "DOM has no value to encode");
  return ::hosq::detail::encode_dom_node(dom, writer);
}

}  // namespace hosq::ext
