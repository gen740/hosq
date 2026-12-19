#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/document_storage.hh"
#include "hosq/detail/dom_parse.hh"
#include "hosq/encoder.hh"
#include "hosq/types.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

template <WriterConcept W>
  requires std::constructible_from<W, std::string&>
[[nodiscard]] auto dump(DomView dom, std::string& output) -> Error;

template <WriterConcept W>
  requires std::constructible_from<W, std::string&>
[[nodiscard]] auto dump(const Dom& dom, std::string& output) -> Error;

namespace detail {

struct DocumentOutput;

inline constexpr std::size_t document_padding = 64;

// A required text mapping owns a vector even though its strings are views.
// Bind only direct, built-in fields with storage inside the root object.
// Standard-layout aggregates cannot have reference members.
template <class F>
inline constexpr bool text_mapping_field = false;

template <class E, auto... Options>
inline constexpr bool text_mapping_field<PolicyField<E, FieldKind::required, Options...>> =
    ConstKeyEntryT<E> &&
    std::same_as<typename E::value_type::decoder_type,
                 decltype(decode::mapping<types::String, types::String> | store::once)>;

template <class T>
consteval auto mapping_field_count() -> std::size_t {
  if constexpr (!std::is_trivially_destructible_v<T> && std::is_standard_layout_v<T> &&
                ObjectSchemaT<T>)
    return []<class... F>(std::tuple<F...>*) -> std::size_t {
      return (0U + ... + text_mapping_field<std::remove_cvref_t<F>>);
    }(static_cast<decltype(::hosq::detail::as_tuple(std::declval<T&>()))*>(nullptr));
  else
    return 0;
}

template <class T, std::size_t N = mapping_field_count<T>()>
struct MappingBuffers {
  std::array<TextEntries, N> slots;

  void bind(T& value) noexcept {
    std::size_t n = 0;
    const auto attach = [&](auto& field) -> void {
      if constexpr (text_mapping_field<std::remove_cvref_t<decltype(field)>>)
        MappingAccess::bind(*field, slots[n++]);
    };
    std::apply([&](auto&... f) -> void { (attach(f), ...); }, ::hosq::detail::as_tuple(value));
  }
};

template <class T>
struct MappingBuffers<T, 0> {
  void bind(T&) const noexcept {}
};

}  // namespace detail

/// Single owner of a prepared input and its decoded value. Move the document
/// to transfer ownership. References are invalidated by reset or a new parse.
template <class T = Dom>
class Document {
 public:
  static constexpr std::size_t padding_bytes = detail::document_padding;
  Document() = default;
  /// Reserve dynamic DOM nodes, including keys and containers.
  explicit Document(std::size_t initial_nodes)
    requires std::same_as<T, Dom>;
  ~Document() = default;
  Document(const Document&) = delete;
  auto operator=(const Document&) -> Document& = delete;

  Document(Document&& other) noexcept
      : owner_(std::move(other.owner_)),
        source_(std::move(other.source_)),
        writer_cache_(std::move(other.writer_cache_)),
        borrowed_(std::exchange(other.borrowed_, {})) {
    pending_.swap(other.pending_);
  }

  auto operator=(Document&& other) noexcept -> Document& {
    if (this == &other) return *this;
    owner_ = std::move(other.owner_);
    source_ = std::move(other.source_);
    writer_cache_ = std::move(other.writer_cache_);
    borrowed_ = std::exchange(other.borrowed_, {});
    pending_.clear();
    pending_.swap(other.pending_);
    return *this;
  }

  /// Read into the final input allocation. I/O failure cancels pending input.
  [[nodiscard]] auto read(const std::filesystem::path& path) -> std::error_code;
  [[nodiscard]] auto read(std::istream& stream) -> std::error_code;
  /// Copy an input, or transfer a string and extend its suffix before parsing.
  void assign(std::string_view input);
  template <class S>
    requires std::same_as<S, std::string>
  void assign(S&& input);

  /// Snapshot a DOM subtree for projection. The source may then be destroyed.
  void assign(DomView source)
    requires(!std::same_as<T, Dom>);
  /// Lend the whole writable buffer. The next padding_bytes after size
  /// are cleared by HOSQ. Insufficient space cancels the pending input.
  void borrow(std::span<char> buffer, std::size_t size) noexcept
    requires std::same_as<T, Dom>;
  /// Discard both pending input and the result. Retain capacity.
  void reset() noexcept;
  [[nodiscard]] explicit operator bool() const noexcept;

  /// Empty until a successful parse, including after reset.
  [[nodiscard]] auto view() const& noexcept -> DomView
    requires std::same_as<T, Dom>;
  [[nodiscard]] auto view() const&& -> DomView
    requires std::same_as<T, Dom>
  = delete;

  [[nodiscard]] auto operator*() & -> T& {
    if (!owner_ || !owner_->value) std::terminate();
    return *owner_->value;
  }

  [[nodiscard]] auto operator->() & -> T* { return std::addressof(**this); }

  [[nodiscard]] auto operator*() const& -> const T&;
  [[nodiscard]] auto operator->() const& -> const T*;
  auto operator*() const&& -> const T& = delete;
  auto operator->() const&& -> const T* = delete;

 private:
  friend struct detail::DocumentOutput;
  /// Pending input and a previously published value may coexist.
  [[nodiscard]] auto prepared() const noexcept -> bool;

  struct State {
    std::string storage;
    std::size_t staged{};
    bool packed{};
    Format source_format = Format::unknown;
    std::uint32_t source_bytes{};

    struct Empty {
      Empty() = default;

      explicit Empty(std::span<std::byte>) {}
    };

    State() = default;

    explicit State(std::span<std::byte> buffer) : decoded(buffer) {}

    [[no_unique_address]] std::conditional_t<std::same_as<T, Dom>, Empty, detail::DocumentStorage>
        decoded;
    std::unique_ptr<Dom> source;
    // Slots must outlive the bound fields, including during destruction.
    [[no_unique_address]] detail::MappingBuffers<T> mappings;
    std::optional<T> value;
  };

  // A fresh copy needs a stable address for both the value and its input.
  // Keep the input at the allocation boundary, followed by the state and scratch.
  struct NoSlab {
    explicit NoSlab(void (*)(detail::DomSlab*) noexcept) {}
  };

  struct PackedState : State, std::conditional_t<std::same_as<T, Dom>, detail::DomSlab, NoSlab> {
    using Slab = std::conditional_t<std::same_as<T, Dom>, detail::DomSlab, NoSlab>;
    std::span<char> input;

    PackedState(std::span<std::byte> scratch, std::span<char> bytes)
        : State(scratch),
          Slab([](detail::DomSlab* slab) noexcept -> void {
            if constexpr (std::same_as<T, Dom>) destroy(static_cast<PackedState*>(slab));
          }),
          input(bytes) {
      this->packed = true;
      if constexpr (std::same_as<T, Dom>) {
        auto& data = detail::DomInternalAccess::storage(this->value.emplace());
        if (!scratch.empty())
          data.bind_nodes(detail::DomData::node_storage(scratch.data()),
                          static_cast<std::uint32_t>(scratch.size() / sizeof(detail::DomNode)));
        data.slab.reset(this);
      }
    }

    static auto create(std::size_t size) -> PackedState*;

    static void destroy(PackedState* state) noexcept;

    auto available() noexcept -> bool;
  };

  struct Release {
    void operator()(State* state) const noexcept {
      if (!state->packed) {
        delete state;
        return;
      }
      auto* packed = static_cast<PackedState*>(state);
      if constexpr (std::same_as<T, Dom>) {
        // The DOM may have been moved out, or replaced by another tree.
        if (!packed->value ||
            detail::DomInternalAccess::storage(*packed->value).slab.get() != packed) {
          packed->value.reset();
          detail::DomSlab::Release{}(packed);
          return;
        }
        detail::DomInternalAccess::storage(*packed->value).slab.release();
      }
      PackedState::destroy(packed);
    }
  };

  // DomView points into the Dom itself. Keep that address stable on move.
  std::unique_ptr<State, Release> owner_;
  std::unique_ptr<Dom> source_;
  mutable detail::DocumentArena::Cache writer_cache_;

  std::optional<std::span<char>> borrowed_;
  void cancel() noexcept;
  void discard() noexcept;
  auto take_bytes() noexcept -> std::span<char>;
  template <ReaderConcept R>
  auto decode_prepared(T& value, DecodeOptions options) -> Error;
  template <ReaderConcept R>
  auto decode_bytes(T& value, std::span<char> storage, DecodeOptions options) -> Error;
  template <ReaderConcept R>
  auto consume(DecodeOptions options) -> Error;
  std::string pending_;  // Empty means no input, even an empty file has padding.
  auto load(std::istream&, std::size_t) -> std::error_code;
  template <ReaderConcept R, class U>
  friend auto parse(Document<U>&, DecodeOptions) -> Error;
};

/// Fixed node storage. Only borrow() leaves input ownership with the caller.
template <std::size_t N>
class Document<StaticDom<N>> {
 public:
  // User-provided so Document{} does not zero all N unused node slots.
  // NOLINTNEXTLINE(modernize-use-equals-default)
  Document() noexcept {}

  ~Document() = default;

  Document(const Document&) = delete;
  auto operator=(const Document&) -> Document& = delete;
  Document(Document&&) = delete;
  auto operator=(Document&&) -> Document& = delete;

  void assign(std::string_view input) { stage(std::string(input)); }

  template <class S>
    requires std::same_as<S, std::string>
  void assign(S&& input) {
    stage(std::forward<S>(input));
  }

  static constexpr std::size_t padding_bytes = detail::document_padding;
  void borrow(std::span<char> buffer, std::size_t size) noexcept;

  void reset() noexcept {
    value_.reset();
    pending_.reset();
    storage_.reset();
    data_ = nullptr;
    size_ = 0;
    ready_ = false;
  }

  [[nodiscard]] explicit operator bool() const noexcept { return !value_.empty(); }

  [[nodiscard]] auto view() const& noexcept -> DomView { return value_.view(); }

  [[nodiscard]] auto view() const&& -> DomView = delete;

  [[nodiscard]] auto operator*() const& noexcept -> const StaticDom<N>& { return value_; }

  [[nodiscard]] auto operator->() const& noexcept -> const StaticDom<N>* { return &value_; }

  auto operator*() const&& -> const StaticDom<N>& = delete;
  auto operator->() const&& -> const StaticDom<N>* = delete;

 private:
  [[nodiscard]] auto prepared() const noexcept -> bool { return ready_; }

  void stage(std::string&& input) noexcept {
    pending_.emplace(std::move(input));
    data_ = nullptr;
    size_ = 0;
    ready_ = true;
  }

  // Preparing the next input must leave views of the current tree valid.
  std::optional<std::string> storage_;
  std::optional<std::string> pending_;
  StaticDom<N> value_;
  char* data_{};
  std::size_t size_{};
  bool ready_{};
  template <ReaderConcept R>
  auto consume(DecodeOptions options) -> Error;

  template <ReaderConcept R, class U>
  friend auto parse(Document<U>&, DecodeOptions) -> Error;
};

/// Serialize the current result without consuming pending input.
template <WriterConcept W, class T>
  requires std::constructible_from<W, std::string&> &&
           (detail::DecoderAcceptableT<T> || requires(const Document<T>& d) { d.view(); })
[[nodiscard]] auto dump(const Document<T>& doc, std::string& output) -> Error;

/// Consume one prepared input. On failure the destination is empty.
template <ReaderConcept R, class T>
[[nodiscard]] auto parse(Document<T>& doc, DecodeOptions options = {}) -> Error;

/// Infer the schema for a reader such as cli::Reader.
template <template <class...> class R, class T>
  requires ReaderConcept<R<T>>
[[nodiscard]] auto parse(Document<T>& doc, DecodeOptions options = {}) -> Error;

// Readers with an optional static configuration after the schema.
template <template <class, auto...> class R, class T>
  requires ReaderConcept<R<T>> && requires { typename R<T, R<T>::options>; }
[[nodiscard]] auto parse(Document<T>& doc, DecodeOptions options = {}) -> Error;

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <WriterConcept W>
auto dump_dom_to_writer(DomView dom, W& writer) -> Error {
  if (!detail::encode_dom_value(dom, writer)) return detail::dump_error(writer);
  (void)writer.write(WriteRequest{
      .length = 0,
      .type = TokenType::End,
      .context = 0,
  });
  return writer.error();
}

}  // namespace hosq::detail

namespace hosq {

template <WriterConcept W>
  requires std::constructible_from<W, std::string&>
auto dump(DomView dom, std::string& output) -> Error {
  W writer(output);
  return detail::dump_dom_to_writer(dom, writer);
}

template <WriterConcept W>
  requires std::constructible_from<W, std::string&>
auto dump(const Dom& dom, std::string& output) -> Error {
  return dump<W>(dom.view(), output);
}

// Input length is useful only as a bounded hint for a same-format rewrite.
// Fields may have been changed, omitted or projected. The writer still
// checks space for every batch and owns all output decisions.
struct detail::DocumentOutput {
  template <class W, class T>
  static auto with_workspace(const Document<T>& doc, std::string& output) -> W
    requires requires { WriterTraits<W>::with_workspace(output, doc.writer_cache_); }
  {
    return WriterTraits<W>::with_workspace(output, doc.writer_cache_);
  }

  template <class W, class T>
  static void reserve(const Document<T>& doc, std::string& output) {
    if constexpr (requires {
                    WriterTraits<W>::format;
                    WriterTraits<W>::document_size_hint(std::size_t{}, *doc);
                  }) {
      if (!output.empty() || doc.owner_->source_format != WriterTraits<W>::format) return;
      const auto n = static_cast<std::size_t>(doc.owner_->source_bytes);
      if (n < 1024 || output.capacity() >= n) return;
      if constexpr (!std::same_as<T, Dom>) {
        // A small projection can discard nearly all of a large input. Let
        // the writer size the output from the fields in that case.
        if (n > std::size_t{64} * 1024 && !doc.owner_->decoded.uses_arena_blocks()) return;
      }
      const auto bytes = WriterTraits<W>::document_size_hint(n, *doc);
      if (!bytes || bytes > output.max_size()) return;
#if defined(__cpp_exceptions)
      try {
        output.reserve(bytes);
      } catch (const std::bad_alloc&) {
        // The actual encoding may fit in a much smaller buffer.
        return;
      }
#else
      output.reserve(bytes);
#endif
    }
  }
};

template <WriterConcept W, class T>
  requires std::constructible_from<W, std::string&> &&
           (detail::DecoderAcceptableT<T> || requires(const Document<T>& d) { d.view(); })
auto dump(const Document<T>& doc, std::string& output) -> Error {
  if (!doc)
    return {.code = ErrorCode::invalid_state, .offset = 0, .detail = "document has no parsed value"};
  if constexpr (std::same_as<T, Dom> || !requires { doc.view(); })
    detail::DocumentOutput::reserve<W>(doc, output);
  if constexpr (requires { detail::DocumentOutput::with_workspace<W>(doc, output); }) {
    auto writer = detail::DocumentOutput::with_workspace<W>(doc, output);
    if constexpr (requires { doc.view(); })
      return detail::dump_dom_to_writer(doc.view(), writer);
    else
      return detail::dump_to_writer(*doc, writer);
  } else if constexpr (requires { doc.view(); })
    return dump<W>(doc.view(), output);
  else
    return dump<W>(*doc, output);
}

template <class T>
Document<T>::Document(std::size_t initial_nodes)
  requires std::same_as<T, Dom>
{
  if (initial_nodes) {
    owner_.reset(std::make_unique<State>().release());
    owner_->value.emplace(initial_nodes);
  }
}

template <class T>
auto Document<T>::view() const& noexcept -> DomView
  requires std::same_as<T, Dom>
{
  return owner_ && owner_->value ? owner_->value->view() : DomView{};
}

template <class T>
auto Document<T>::PackedState::create(std::size_t size) -> PackedState* {
  // Bound the shared node reservation. On large inputs the reader can
  // estimate node density and grow independently of the input buffer.
  const auto capacity = std::max<std::size_t>(256, size);
  std::size_t scratch = 0;
  if constexpr (std::same_as<T, Dom>) {
    if (capacity <= 4096) scratch = (capacity / 8 + 8) * sizeof(detail::DomNode);
  } else {
    scratch = capacity <= 256 ? 64 : capacity <= 4096 ? 128 : 2048;
  }
  // Preserve the allocator's alignment for large input copies. Round the
  // padded length up before constructing the state and its scratch space.
  constexpr auto mask = alignof(PackedState) - std::size_t{1};
  const auto tail = sizeof(PackedState) + scratch;
  if (capacity > std::numeric_limits<std::size_t>::max() - tail - mask - padding_bytes)
    return nullptr;
  const auto offset = (capacity + padding_bytes + mask) & ~mask;
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  auto block = std::make_unique_for_overwrite<std::byte[]>(offset + tail);
  void* bytes = block.get();
  void* header = block.get() + offset;
  auto* result =
      std::construct_at(static_cast<PackedState*>(header),
                        std::span<std::byte>(block.get() + offset + sizeof(PackedState), scratch),
                        std::span<char>(static_cast<char*>(bytes), capacity));
  block.release();
  return result;
}

template <class T>
void Document<T>::PackedState::destroy(PackedState* state) noexcept {
  void* block = state->input.data();
  std::destroy_at(state);
  delete[] static_cast<std::byte*>(block);
}

template <class T>
auto Document<T>::PackedState::available() noexcept -> bool {
  if constexpr (std::same_as<T, Dom>) {
    // A moved-out DOM can still be using the bytes after reset().
    return this->value && detail::DomInternalAccess::storage(*this->value).slab.get() == this;
  }
  return true;
}

template <class T>
void Document<T>::assign(std::string_view input) {
  source_.reset();
  borrowed_.reset();
  // Never stage over a published value. Moved strings and concurrent
  // pending inputs keep their own storage.
  if constexpr (alignof(PackedState) <= alignof(std::max_align_t)) {
    if (!owner_ && pending_.capacity() < padding_bytes &&
        input.size() <= pending_.max_size() - padding_bytes)
      owner_.reset(PackedState::create(input.size()));
    if (owner_ && owner_->packed && pending_.empty() && !*this) {
      auto& packed = static_cast<PackedState&>(*owner_);
      if (input.size() <= packed.input.size() && packed.available()) {
        auto* bytes = packed.input.data();
        if (!input.empty()) std::memmove(bytes, input.data(), input.size());
        std::memset(bytes + input.size(), 0, padding_bytes);
        packed.staged = input.size() + padding_bytes;
        return;
      }
    }
  }
  // Reserve before replacing any pending bytes, including room for the suffix.
  pending_.reserve(input.size() > pending_.max_size() - padding_bytes
                       ? std::string::npos
                       : input.size() + padding_bytes);
  pending_.assign(input);
  pending_.append(padding_bytes, '\0');
  if (owner_) owner_->staged = 0;
}

template <class T>
template <class S>
  requires std::same_as<S, std::string>
void Document<T>::assign(S&& input) {
  source_.reset();
  borrowed_.reset();
  input.append(padding_bytes, '\0');
  pending_ = std::forward<S>(input);
  if (owner_) owner_->staged = 0;
}

template <class T>
auto Document<T>::read(const std::filesystem::path& path) -> std::error_code {
  cancel();
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(path, ec);
  if (ec) return ec;
  if (bytes > std::string{}.max_size() - padding_bytes)
    return std::make_error_code(std::errc::file_too_large);
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return std::make_error_code(std::errc::io_error);
  if (auto error = load(stream, static_cast<std::size_t>(bytes))) return error;
  if (!stream.eof() && (stream.peek() != std::char_traits<char>::eof() || stream.bad())) {
    cancel();
    return std::make_error_code(std::errc::io_error);
  }
  return {};
}

template <class T>
auto Document<T>::read(std::istream& stream) -> std::error_code {
  cancel();
  return load(stream, 0);
}

template <class T>
auto Document<T>::load(std::istream& stream, std::size_t hint) -> std::error_code {
  std::string bytes;
  bytes.swap(pending_);
  constexpr std::size_t chunk = 65536;
  std::size_t n = 0;
  bool failed = false;
  for (;;) {
    if (!stream) return std::make_error_code(std::errc::io_error);
    const auto request = hint ? hint : chunk;
    if (request > bytes.max_size() - padding_bytes - n || !std::in_range<std::streamsize>(request))
      return std::make_error_code(std::errc::file_too_large);
    const auto size = n + request + padding_bytes;
    auto fill = [&](char* p, std::size_t) noexcept -> std::size_t {
#if defined(__cpp_exceptions)
      try {
#endif
        stream.read(p + n, static_cast<std::streamsize>(request));
#if defined(__cpp_exceptions)
      } catch (...) {
        if (!stream.eof() || stream.bad()) {
          failed = true;
          return 0;
        }
      }
#endif
      n += static_cast<std::size_t>(stream.gcount());
      return n;
    };
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    bytes.resize_and_overwrite(size, fill);
#else
    bytes.resize(size);
    bytes.resize(fill(bytes.data(), size));
#endif
    if (failed || stream.bad() || (!stream.eof() && stream.fail()))
      return std::make_error_code(std::errc::io_error);
    if (stream.eof()) {
      // A successful read to EOF must not look like an I/O failure.
      if (hint && n < hint) return std::make_error_code(std::errc::io_error);
      if (!(stream.exceptions() & std::ios::eofbit)) stream.clear(std::ios::eofbit);
      break;
    }
    // A regular file has a known extent. For a stream, keep reading
    // until a short read, including when a chunk ends exactly at EOF.
    if (hint) break;
  }
  assign(std::move(bytes));
  return {};
}

template <class T>
void Document<T>::cancel() noexcept {
  if (owner_) owner_->staged = 0;
  pending_.clear();
  source_.reset();
  borrowed_.reset();
}

template <class T>
void Document<T>::assign(DomView source)
  requires(!std::same_as<T, Dom>)
{
  cancel();
  if (!source.empty()) source_ = std::make_unique<Dom>(source);
}

namespace detail {

// A backend may select a reader that can use the document's input padding.
template <class R>
concept HasDocumentReader = requires { typename ext::DecodeDom<R>::DocumentReader; };

template <class R>
struct DocumentReaderFor {
  using type = R;
};

template <HasDocumentReader R>
struct DocumentReaderFor<R> {
  using type = typename ext::DecodeDom<R>::DocumentReader;
};

inline auto prepare_loan(std::span<char> buffer, std::size_t size) noexcept -> std::span<char> {
  constexpr auto padding = Document<>::padding_bytes;
  if (size > buffer.size() || buffer.size() - size < padding) return {};
  std::memset(buffer.data() + size, 0, padding);
  return buffer.first(size + padding);
}

}  // namespace detail

template <class T>
void Document<T>::borrow(std::span<char> buffer, std::size_t size) noexcept
  requires std::same_as<T, Dom>
{
  cancel();
  auto loan = detail::prepare_loan(buffer, size);
  if (!loan.empty()) borrowed_ = loan;
}

template <std::size_t N>
void Document<StaticDom<N>>::borrow(std::span<char> buffer, std::size_t size) noexcept {
  pending_.reset();
  auto loan = detail::prepare_loan(buffer, size);
  ready_ = !loan.empty();
  data_ = loan.data();
  size_ = ready_ ? size : 0;
}

template <class T>
void Document<T>::discard() noexcept {
  if (!owner_) return;

  if constexpr (std::same_as<T, Dom>) {
    if (owner_->value) owner_->value->reset();
  } else {
    if (!owner_->value) return;
    owner_->value.reset();
    owner_->decoded.reset();
    owner_->source.reset();
  }
  owner_->storage.clear();
}

template <class T>
void Document<T>::reset() noexcept {
  cancel();
  discard();
  if (owner_ && pending_.capacity() < owner_->storage.capacity()) pending_.swap(owner_->storage);
}

template <class T>
auto Document<T>::prepared() const noexcept -> bool {
  return (owner_ && owner_->staged) || !pending_.empty() || borrowed_.has_value() ||
         source_ != nullptr;
}

template <class T>
Document<T>::operator bool() const noexcept {
  if (!owner_ || !owner_->value) return false;
  if constexpr (std::same_as<T, Dom>) return !owner_->value->empty();
  return true;
}

template <class T>
auto Document<T>::operator*() const& -> const T& {
  if (!owner_ || !owner_->value) std::terminate();
  return *owner_->value;
}

template <class T>
auto Document<T>::operator->() const& -> const T* {
  return std::addressof(**this);
}

template <std::size_t N>
template <ReaderConcept R>
auto Document<StaticDom<N>>::consume(DecodeOptions) -> Error {
  ready_ = false;
  if (storage_) value_.reset();
  storage_ = std::exchange(pending_, std::nullopt);
  if (storage_) return detail::parse_value<R>(value_, storage_->data(), storage_->size());
  return detail::parse_value<R, true>(value_, std::exchange(data_, nullptr),
                                      std::exchange(size_, 0));
}

// All prepared byte inputs include padding, even for an empty document.
// Retain owned input in the stable state before publishing any views.
template <class T>
auto Document<T>::take_bytes() noexcept -> std::span<char> {
  if (borrowed_) {
    const auto bytes = *borrowed_;
    borrowed_.reset();
    return bytes;
  }
  if (owner_->staged) {
    auto& packed = static_cast<PackedState&>(*owner_);
    return {packed.input.data(), std::exchange(packed.staged, 0)};
  }
  if (pending_.empty()) return {};
  owner_->storage.swap(pending_);
  return owner_->storage;
}

template <class T>
template <ReaderConcept R>
auto Document<T>::decode_bytes(T& value, std::span<char> storage, DecodeOptions options) -> Error {
  using Backend = ext::DecodeDom<R>;
  const auto bytes = storage.first(storage.size() - padding_bytes);
  const std::string_view input{bytes.data(), bytes.size()};
  if constexpr (requires { owner_->source_format = ReaderTraits<R>::format; })
    owner_->source_format = ReaderTraits<R>::format;
  else
    owner_->source_format = Format::unknown;
  owner_->source_bytes = bytes.size() <= (32U << 20) ? static_cast<std::uint32_t>(bytes.size()) : 0;
  if constexpr (!std::same_as<T, Dom>) {
    owner_->decoded.bind_input(bytes);
    using Reader = typename detail::DocumentReaderFor<R>::type;
    return detail::Decoder<Reader>(owner_->decoded).decode_document(value, input, options);
  } else if constexpr (detail::HasDocumentReader<R>) {
    if (Backend::template document<padding_bytes>(value, std::span<char>(storage)))
      return Error::ok();
    value.reset();
    return detail::parse_value<typename Backend::DocumentReader>(value, input, options);
  } else {
    detail::DocumentStorage workspace{value, bytes};
    types::Dom root;
    auto result = detail::Decoder<R>(workspace).decode_document(root, input, options);
    if (!result) value = std::move(root.value());
    return result;
  }
}

template <class T>
template <ReaderConcept R>
auto Document<T>::decode_prepared(T& value, DecodeOptions options) -> Error {
  if constexpr (std::same_as<R, DomReader>) {
    if constexpr (!std::same_as<T, Dom>) {
      if (source_) {
        owner_->source_bytes = 0;
        owner_->source = std::move(source_);
        auto view = owner_->source->view();
        owner_->decoded.bind(detail::DomInternalAccess::arena(view));
        return detail::Decoder<R>(owner_->decoded).decode_document(value, view, options);
      }
    }
    return {.code = ErrorCode::invalid_state, .offset = 0, .detail = "expected a DOM input"};
  } else {
    if constexpr (!std::same_as<T, Dom> || !detail::HasDocumentReader<R>) {
      if (borrowed_)
        return {.code = ErrorCode::invalid_state,
                .offset = 0,
                .detail = "reader does not support borrowed DOM input"};
    }
    auto storage = take_bytes();
    if (storage.empty())
      return {.code = ErrorCode::invalid_state, .offset = 0, .detail = "expected byte input"};
    return decode_bytes<R>(value, storage, options);
  }
}

template <class T>
template <ReaderConcept R>
auto Document<T>::consume(DecodeOptions options) -> Error {
  discard();
  if (!owner_) owner_.reset(std::make_unique<State>().release());
  auto& value = owner_->value ? *owner_->value : owner_->value.emplace();
  if constexpr (!std::same_as<T, Dom>) owner_->mappings.bind(value);
  auto error = decode_prepared<R>(value, options);
  if (error) reset();
  return error;
}

template <ReaderConcept R, class T>
auto parse(Document<T>& doc, DecodeOptions options) -> Error {
  if (!doc.prepared()) {
    doc.reset();
    return {.code = ErrorCode::invalid_state, .offset = 0, .detail = "no prepared input"};
  }
  return doc.template consume<R>(options);
}

template <template <class...> class R, class T>
  requires ReaderConcept<R<T>>
auto parse(Document<T>& doc, DecodeOptions options) -> Error {
  return parse<R<T>>(doc, options);
}

template <template <class, auto...> class R, class T>
  requires ReaderConcept<R<T>> && requires { typename R<T, R<T>::options>; }
auto parse(Document<T>& doc, DecodeOptions options) -> Error {
  return parse<R<T>>(doc, options);
}

}  // namespace hosq
