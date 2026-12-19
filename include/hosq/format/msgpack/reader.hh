#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "hosq/bytes_view.hh"
#include "hosq/context.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/conversion/wire_integer.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/frame_stack.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/extended_value_types.hh"
#include "hosq/format/detail/binary_dom.hh"
#include "hosq/format/detail/dom_number_run.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/frame_storage.hh"
#include "hosq/mapping_value.hh"
#include "hosq/meta_match.hh"
#include "hosq/pipeline/decode.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/dom.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/pipeline/typed_decode.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/value_types.hh"
#include "hosq/view.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::msgpack {

struct ReaderOptions {
  bool check_duplication = false;
  std::size_t max_depth = 64;
  FrameStorage frames = FrameStorage::dynamic;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace reader_impl {

// All map key types remain traversable for decode::skip. Constant object
// schemas require string keys. Binary and extension values are opaque scalars.
/// Not thread-safe. Use a separate reader and state per thread.
template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
class Reader : public ReaderBase<Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>> {
 public:
  static constexpr ReaderOptions options{.check_duplication = CheckKeys,
                                         .max_depth = MaxDepth,
                                         .frames = Storage,
                                         .check_utf8 = CheckUtf8};
  static constexpr bool zero_allocation_reader = Storage == FrameStorage::fixed;

  using input_type = std::string_view;
  using Scalar = std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool>;

  struct PackedCountedFrame {
    static constexpr auto map_bit = std::uint64_t{1} << 63;
    static constexpr auto value_bit = std::uint64_t{1} << 62;
    static constexpr auto count_mask = value_bit - 1;

    std::uint64_t bits;

    static constexpr auto counted(TokenType end, std::uint64_t count) -> PackedCountedFrame {
      assert(count < count_mask);
      return {(end == TokenType::ObjectEnd ? map_bit : 0) | count};
    }

    [[nodiscard]] auto end() const noexcept -> TokenType {
      return (bits & map_bit) ? TokenType::ObjectEnd : TokenType::ArrayEnd;
    }

    [[nodiscard]] auto count() const noexcept -> std::uint64_t { return bits & count_mask; }

    [[nodiscard]] auto remaining() const noexcept -> std::uint64_t { return count(); }

    auto set_remaining(std::uint64_t count) noexcept -> void {
      assert(count < count_mask);
      bits = (bits & ~count_mask) | count;
    }

    auto consume() noexcept -> void { --bits; }

    [[nodiscard]] auto key() const noexcept -> bool { return (bits & value_bit) == 0; }

    auto toggle_key() noexcept -> void { bits ^= value_bit; }
  };

  using Frames = ::hosq::detail::FrameStack<PackedCountedFrame, MaxDepth, Storage>;

  struct state_type {
    ::hosq::detail::DocumentStorage* document_storage{};
    std::string_view input;
    std::size_t pos = 0;
    bool started = false;
    Frames frames;
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    Scalar scalar;
    std::uint8_t binary_subtype = 0;
    std::uint8_t scalar_marker = 0;
    mutable ::hosq::detail::ErrorInfo failure = ::hosq::detail::ErrorInfo::ok();

    struct Checkpoint {
      std::size_t pos{};
      bool started{};
      Frames frames;
      Token token{};
      Scalar scalar;
      std::uint8_t binary_subtype{};
      std::uint8_t scalar_marker{};
    };

    [[nodiscard]] auto checkpoint() const -> Checkpoint;

    void rollback(Checkpoint c);
  };

  void reset(state_type& s, input_type in) const;

  [[nodiscard]] auto current_token(const state_type& s) const -> const Token&;

  [[nodiscard]] auto input(const state_type& s) const -> BytesView;

  void report_error(const state_type& s, Error e) const;

  void clear_error(const state_type& s) const noexcept;

  [[nodiscard]] auto error(const state_type& s) const -> Error;

  auto read_semantic(const state_type& s, SemanticNumber& output) const -> bool;

  auto read_semantic(const state_type& s, bool& output) const -> bool;

  auto read_semantic(const state_type& s, std::nullptr_t&) const -> bool;

  auto read_string_source(const state_type& s, std::string_view& output) const -> bool;

  auto read_string(const state_type& s, std::string& output) const -> bool;

  auto read_bytes(const state_type& s, BytesValue& output) const -> bool;

  auto read_semantic(const state_type& s, InstantValue& output) const -> bool;

  auto read_semantic(const state_type& s, ExtensionValue& output) const -> bool;

  // A definite sequence of records supplies the common map header directly.
  // All other element types and exceptional boundaries use
  // next_token_impl.
  template <Expect E>
    requires(E == Expect::next_element_or_end)
  HOSQ_ALWAYS_INLINE auto next_token_impl(state_type& s) const -> bool;

  auto next_token_impl(state_type& s) const -> bool;

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;

  static auto need(state_type& s, std::size_t count, std::size_t limit) -> bool;

  static auto uint_bytes(state_type& s, unsigned n, bool little = false) -> std::uint64_t;

  static auto signed_bits(std::uint64_t bits, unsigned n) -> std::int64_t;

  static void scalar_token(state_type& s, std::size_t start, ::hosq::detail::NativeContext context);

  [[nodiscard]] auto extension_token(const state_type& s) const -> bool;
};

template <ReaderOptions Options = ReaderOptions{}>
using SelectedReader =
    Reader<Options.max_depth, Options.frames, Options.check_duplication, Options.check_utf8>;

}  // namespace reader_impl

/// Enable check_duplication to reject repeated keys during DOM capture.
template <auto Config = ReaderOptions{}, FrameStorage Storage = FrameStorage::dynamic>
using Reader = reader_impl::SelectedReader<
    ::hosq::detail::option::binary_options<ReaderOptions, Config, Storage>()>;

template <std::size_t MaxDepth>
using ZeroAllocReader = Reader<MaxDepth, FrameStorage::fixed>;

}  // namespace hosq::msgpack

namespace hosq {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderTraits<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using direct_collect_reader = msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  static constexpr bool check_dom_keys = CheckKeys;
  static constexpr bool prefer_binary_utf8 = true;
  static constexpr Format format = Format::msgpack;
  static constexpr bool is_binary_format = true;
};

namespace ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeNumber<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
struct DecodeArraySizeHint<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
                           Element> {
  auto operator()(const typename msgpack::reader_impl::Reader<N, StorageMode, CheckKeys,
                                                              CheckUtf8>::state_type& s) const
      -> std::size_t;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeBoolean<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeStringView<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeSkipValue<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

  template <class T, TryPhase Phase>
  auto operator()(DecodeContext<T, Reader, Phase>& ctx) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

  template <class T, TryPhase Phase>
  auto operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, const DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth = 128) const -> Dom;

 private:
  static auto capture(Reader& reader, typename Reader::state_type& s, std::size_t max_depth) -> Dom;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  using State = typename Reader::state_type;

  static auto mapping_size_hint(const State& s) noexcept -> std::size_t {
    if (s.frames.empty() || s.pos > s.input.size()) return 0;
    const auto items = s.frames.back().remaining();
    return items <= s.input.size() - s.pos ? static_cast<std::size_t>(items / 2) : 0;
  }

  template <class T>
  static auto try_read_array(State& s, std::span<T> out) -> bool;

  static auto try_read_text_mapping(State& s,
                                    MappingValue<std::string_view, std::string_view>& entries)
      -> bool;

  template <bool Once, class Slot>
  static HOSQ_ALWAYS_INLINE auto read_owned_string(Slot& slot, const unsigned char*& p,
                                                   const unsigned char* end) -> bool;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto try_decode_local(Value& value, const unsigned char*& p,
                                                  const unsigned char* end, std::size_t depth,
                                                  ::hosq::detail::DocumentStorage* storage) -> bool;

  // Small schemas with distinct initial bytes need no index table or second
  // dispatch. Full comparison still verifies every byte of the key.
  template <class... Entries>
  static consteval auto distinct_short_keys() -> bool;

  template <StringLiteral Key>
  static HOSQ_ALWAYS_INLINE auto short_key_equal(std::string_view key) -> bool;

  template <bool SkipUnknown = true, class... Entries>
  HOSQ_ALWAYS_INLINE auto decode_projection_members(
      std::tuple<Entries&...>& entries, Reader& reader, State& s,
      ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool;

  template <class... Entries, class Fallback>
  HOSQ_ALWAYS_INLINE auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s,
                                                 Fallback& fallback,
                                                 std::size_t* prefix = nullptr) const -> bool;
};

}  // namespace ext

static_assert(ReaderConcept<msgpack::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderErrorAccess<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class State>
  static auto get(const msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                  const State& state) -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                     const State& state, ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::msgpack::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::state_type::checkpoint() const -> Checkpoint {
  return {pos, started, frames, token, scalar, binary_subtype, scalar_marker};
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::state_type::rollback(Checkpoint c) {
  pos = c.pos;
  started = c.started;
  frames = std::move(c.frames);
  token = c.token;
  scalar = c.scalar;
  binary_subtype = c.binary_subtype;
  scalar_marker = c.scalar_marker;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::reset(state_type& s, input_type in) const {
  s = {};
  s.input = in;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::current_token(const state_type& s) const
    -> const Token& {
  return s.token;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::input(const state_type& s) const -> BytesView {
  return BytesView::from_string_view(s.input);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::report_error(const state_type& s,
                                                                   Error e) const {
  if (s.failure.is_ok()) s.failure = e;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::clear_error(
    const state_type& s) const noexcept {
  s.failure = ::hosq::detail::ErrorInfo::ok();
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::error(const state_type& s) const -> Error {
  return static_cast<Error>(s.failure);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(const state_type& s,
                                                                    SemanticNumber& output) const
    -> bool {
  if (s.failure) return false;
  bool numeric = false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::number)) {
    std::visit(
        [&](auto value) -> auto {
          using V = decltype(value);
          if constexpr (std::same_as<V, std::int64_t> || std::same_as<V, std::uint64_t> ||
                        std::same_as<V, double>) {
            output.value = value;
            output.negative_integer = false;
            numeric = true;
          }
        },
        s.scalar);
  }
  if (!numeric)
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected numeric scalar"});
  return numeric;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(const state_type& s,
                                                                    bool& output) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean)) {
    if (const auto* value = std::get_if<bool>(&s.scalar)) {
      output = *value;
      return true;
    }
  }
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean scalar"});
  return false;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(const state_type& s,
                                                                    std::nullptr_t&) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::null))
    return true;
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected null"});
  return false;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_string_source(
    const state_type& s, std::string_view& output) const -> bool {
  output = {};
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(::hosq::detail::NativeContext::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  output = s.input.substr(s.token.offset, s.token.length);
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_string(const state_type& s,
                                                                  std::string& output) const
    -> bool {
  output.clear();
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(::hosq::detail::NativeContext::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  const auto text = s.input.substr(s.token.offset, s.token.length);
  const auto invalid = CheckUtf8 ? ::hosq::detail::invalid_utf8_offset(text) : text.size();
  if (invalid != text.size()) {
    report_error_info(s,
                      {ErrorCode::invalid_utf8, s.token.offset + invalid, "invalid string UTF-8"});
    return false;
  }
  output = text;
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_bytes(const state_type& s,
                                                                 BytesValue& output) const -> bool {
  output = {};
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(::hosq::detail::NativeContext::binary)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected binary value"});
    return false;
  }
  const auto payload = s.input.substr(s.token.offset, s.token.length);
  output.value.reserve(payload.size());
  for (unsigned char byte : payload) output.value.push_back(static_cast<std::byte>(byte));
  output.subtype = s.binary_subtype;
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::report_error_info(
    const state_type& s, ::hosq::detail::ErrorInfo error) {
  if (s.failure.is_ok()) s.failure = error;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::fail(state_type& s, ErrorCode code,
                                                           std::string_view why) -> bool {
  if (s.failure.is_ok()) s.failure = ::hosq::detail::ErrorInfo{code, s.pos, why};
  s.token = {s.pos, 0, TokenType::Error, 0};
  return false;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::need(state_type& s, std::size_t count,
                                                           std::size_t limit) -> bool {
  if (s.pos > limit || count > limit - s.pos)
    return fail(s, ErrorCode::unexpected_eof, "truncated value");
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::uint_bytes(state_type& s, unsigned n,
                                                                 bool little) -> std::uint64_t {
  const char* p = s.input.data() + s.pos;
  s.pos += n;
  return ::hosq::detail::wire_integer::load(::hosq::detail::byte_data(p), n, little);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::signed_bits(std::uint64_t bits, unsigned n)
    -> std::int64_t {
  if (n < 8 && (bits & (std::uint64_t{1} << (n * 8 - 1)))) bits |= ~std::uint64_t{0} << (n * 8);
  return std::bit_cast<std::int64_t>(bits);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::scalar_token(
    state_type& s, std::size_t start, ::hosq::detail::NativeContext context) {
  s.token = {start, s.pos - start, TokenType::Scalar, static_cast<std::uint8_t>(context)};
}

}  // namespace hosq::msgpack::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, class Context>
auto DecodeNumber<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> T {
  auto& s = ctx.reader_state();
  T out{};
  bool numeric = false;
  bool fits = false;
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::number)) {
    std::visit(
        [&](auto v) -> auto {
          using V = decltype(v);
          if constexpr (std::same_as<V, std::int64_t> || std::same_as<V, std::uint64_t> ||
                        std::same_as<V, double>) {
            numeric = true;
            if constexpr (std::integral<T> && std::integral<V>) {
              fits = std::in_range<T>(v);
            } else if constexpr (std::integral<T>) {
              const double upper = std::ldexp(1.0, std::numeric_limits<T>::digits);
              const double lower = std::is_signed_v<T> ? -upper : 0.0;
              fits = std::isfinite(v) && std::trunc(v) == v && v >= lower && v < upper;
            } else {
              fits = !std::isfinite(static_cast<double>(v)) ||
                     (static_cast<long double>(v) >= -std::numeric_limits<T>::max() &&
                      static_cast<long double>(v) <= std::numeric_limits<T>::max());
            }
            if (fits) out = static_cast<T>(v);
          }
        },
        s.scalar);
  }
  if (!numeric || !fits)
    ::hosq::detail::report_reader_error(
        ctx.reader(), s,
        {numeric ? ErrorCode::out_of_range : ErrorCode::type_mismatch, s.token.offset,
         "expected representable number"});
  return out;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeBoolean<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> bool {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean))
    return std::get<bool>(s.scalar);
  ::hosq::detail::report_reader_error(
      ctx.reader(), s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean"});
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeStringView<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ScalarView&, const Context& ctx) const -> std::string_view {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::string))
    return s.input.substr(s.token.offset, s.token.length);
  ::hosq::detail::report_reader_error(ctx.reader(), s,
                                      {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext

namespace hosq::msgpack::detail {

template <class Ctx, class Value, class Reader>
inline auto decode_member_value(Value& val, Reader& reader, typename Reader::state_type& state)
    -> bool {
  // A matched key leaves its value pending on the parent frame. For
  // short definite arrays consume the header here and run the original
  // pipeline once, with the same state as next_token would produce.
  if constexpr (::hosq::detail::record_array<typename Value::decoder_type>) {
    if (state.frames.size() < Reader::options.max_depth && state.pos < state.input.size() &&
        (static_cast<unsigned char>(state.input[state.pos]) >> 4) == 9) {
      const auto length = static_cast<unsigned char>(state.input[state.pos]) & 15u;
      state.frames.back().consume();
      state.scalar = {};
      state.token = {state.pos++, 1, TokenType::ArrayBegin, 0};
      state.frames.emplace_back(Reader::PackedCountedFrame::counted(TokenType::ArrayEnd, length));
    } else if (!reader.next_token(state))
      return false;
  } else if (!reader.next_token(state))
    return false;
  if constexpr (std::is_void_v<typename Value::storage_type>) {
    Ctx ctx{reader, state};
    val.decode(ctx);
  } else {
    Ctx ctx{val.value(), reader, state};
    val.decode(ctx);
  }
  return !state.failure;
}

using ::hosq::detail::wire_integer::load_be;

template <std::size_t MaxDepth>
inline auto skip_items(const unsigned char*& p, const unsigned char* end, std::uint64_t count,
                       std::size_t base_depth, ErrorCode& err) noexcept -> bool {
  if (count == 0) return true;
  std::array<std::uint64_t, MaxDepth + 2> stack{};
  std::size_t sp = 0;
  stack[0] = count;
  while (true) {
    while (stack[sp] == 0) {
      if (sp == 0) return true;
      --sp;
    }
    --stack[sp];
    if (p >= end) {
      err = ErrorCode::unexpected_eof;
      return false;
    }
    const unsigned m = *p++;
    if (m <= 0x7f || m >= 0xe0 || m == 0xc0 || m == 0xc2 || m == 0xc3) {
      continue;
    }
    if (m >= 0xa0 && m <= 0xbf) {
      const std::size_t n = m & 31;
      if (std::cmp_less(end - p, n)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += n;
      continue;
    }
    if (m >= 0x90 && m <= 0x9f) {
      const std::uint64_t n = m & 15;
      if (base_depth + sp >= MaxDepth) {
        err = ErrorCode::depth_limit_exceeded;
        return false;
      }
      if (n > 0) stack[++sp] = n;
      continue;
    }
    if (m >= 0x80 && m <= 0x8f) {
      const std::uint64_t n = (m & 15) * 2ULL;
      if (base_depth + sp >= MaxDepth) {
        err = ErrorCode::depth_limit_exceeded;
        return false;
      }
      if (n > 0) stack[++sp] = n;
      continue;
    }
    if (m >= 0xcc && m <= 0xd3) {
      const std::size_t w = std::size_t{1} << (m - (m >= 0xd0 ? 0xd0 : 0xcc));
      if (std::cmp_less(end - p, w)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += w;
      continue;
    }
    if (m == 0xca || m == 0xcb) {
      const std::size_t w = m == 0xca ? 4 : 8;
      if (std::cmp_less(end - p, w)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += w;
      continue;
    }
    if ((m >= 0xd9 && m <= 0xdb) || (m >= 0xc4 && m <= 0xc6)) {
      const unsigned w = 1u << (m >= 0xd9 ? (m - 0xd9) : (m - 0xc4));
      if (std::cmp_less(end - p, w)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      const std::uint64_t n = load_be(p, w);
      p += w;
      if (std::cmp_greater(n, end - p)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += static_cast<std::size_t>(n);
      continue;
    }
    if (m >= 0xdc && m <= 0xdf) {
      const unsigned w = (m & 1) ? 4 : 2;
      if (std::cmp_less(end - p, w)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      const std::uint64_t n = load_be(p, w);
      p += w;
      if (base_depth + sp >= MaxDepth) {
        err = ErrorCode::depth_limit_exceeded;
        return false;
      }
      const std::uint64_t items = m >= 0xde ? n * 2ULL : n;
      if (items > 0) stack[++sp] = items;
      continue;
    }
    if ((m >= 0xc7 && m <= 0xc9) || (m >= 0xd4 && m <= 0xd8)) {
      std::uint64_t n = 0;
      if (m <= 0xc9) {
        const unsigned w = 1u << (m - 0xc7);
        if (std::cmp_less(end - p, w)) {
          err = ErrorCode::unexpected_eof;
          return false;
        }
        n = load_be(p, w);
        p += w;
      } else {
        n = std::uint64_t{1} << (m - 0xd4);
      }
      if (n + 1 > static_cast<std::uint64_t>(end - p)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += static_cast<std::size_t>(n + 1);
      continue;
    }
    err = ErrorCode::invalid_type_marker;
    return false;
  }
}

inline auto read_array_length(const unsigned char*& cur, const unsigned char* end,
                              std::uint64_t& len) noexcept -> bool {
  if (cur >= end) return false;
  const unsigned m = *cur;
  if (m >= 0x90 && m <= 0x9f) {
    len = m & 15;
    ++cur;
  } else if (m == 0xdc) {
    if (end - cur < 3) return false;
    len = msgpack::detail::load_be(cur + 1, 2);
    cur += 3;
  } else if (m == 0xdd) {
    if (end - cur < 5) return false;
    len = msgpack::detail::load_be(cur + 1, 4);
    cur += 5;
  } else {
    return false;
  }
  if (std::cmp_greater(len, end - cur)) return false;
  return true;
}

HOSQ_ALWAYS_INLINE auto read_string_span(const unsigned char*& p, const unsigned char* end,
                                         std::string_view& out) noexcept -> bool {
  if (p >= end) return false;
  const unsigned m = *p;
  if (m >= 0xa0 && m <= 0xbf) {
    const std::size_t n = m & 31;
    if (static_cast<std::size_t>(end - p) < 1 + n) return false;
    out = {::hosq::detail::char_data(p + 1), n};
    p += 1 + n;
    return true;
  }
  if (m >= 0xd9 && m <= 0xdb) {
    const unsigned w = 1u << (m - 0xd9);
    if (std::cmp_less(end - p, 1 + w)) return false;
    const std::uint64_t n = load_be(p + 1, w);
    if (std::cmp_greater(n, end - (p + 1 + w))) return false;
    out = {::hosq::detail::char_data(p + 1 + w), static_cast<std::size_t>(n)};
    p += 1 + w + static_cast<std::size_t>(n);
    return true;
  }
  return false;
}

template <bool CheckUtf8>
inline auto read_document_string(const unsigned char*& p, const unsigned char* end,
                                 std::string_view& text) -> bool {
  if (!read_string_span(p, end, text)) return false;
  if (text.empty()) {
    text = {};  // DocumentStorage::save normalizes empty views.
    return true;
  }
  return !CheckUtf8 || ::hosq::detail::valid_binary_owned_utf8(text);
}

// Ordered decoding compares a short key and its canonical header in one
// operation. A different encoding can still match in the unordered decoder.
template <StringLiteral Key>
HOSQ_ALWAYS_INLINE auto read_ordered_key(const unsigned char*& p, const unsigned char* end) noexcept
    -> bool {
  if constexpr (Key.size() <= 31) {
    static constexpr auto wire = []() -> auto {
      constexpr auto name = Key.view();
      std::array<unsigned char, name.size() + 1> bytes{};
      bytes[0] = static_cast<unsigned char>(0xa0 + name.size());
      std::copy(name.begin(), name.end(), bytes.begin() + 1);
      return bytes;
    }();
    if (std::cmp_less(end - p, wire.size()) || std::memcmp(p, wire.data(), wire.size()) != 0)
      return false;
    p += wire.size();
    return true;
  } else {
    std::string_view key;
    return read_string_span(p, end, key) && key == Key.view();
  }
}

// The frame counts individual key and value slots. A partial read leaves
// the first unread key and the remaining slot count together for fallback.
template <class State>
HOSQ_ALWAYS_INLINE auto finish_map(State& s, std::size_t offset, std::uint64_t remaining) -> bool {
  s.pos = offset;
  if (remaining != 0) {
    s.frames.back().set_remaining(remaining);
    return false;
  }
  s.frames.pop_back();
  s.token = {offset, 0, TokenType::ObjectEnd, 0};
  return true;
}

// When CheckBounds is false the caller must guarantee room for the full
// nine-byte integer form. Tag and target range validation still apply.
inline constexpr std::size_t kMaxNumberWireSize = 1 + sizeof(std::uint64_t);

template <class T, bool CheckBounds = true>
HOSQ_ALWAYS_INLINE auto read_int_local(const unsigned char*& p, const unsigned char* end,
                                       T& out) noexcept -> bool {
  if constexpr (CheckBounds) {
    if (p >= end) return false;
  }
  const unsigned m = *p;
  if (m <= 0x7f) {
    if (!std::in_range<T>(static_cast<std::uint64_t>(m))) return false;
    out = static_cast<T>(m);
    ++p;
    return true;
  }
  if (m >= 0xe0) {
    const auto v = static_cast<int>(m) - 256;
    if (!std::in_range<T>(v)) return false;
    out = static_cast<T>(v);
    ++p;
    return true;
  }
  // Select the wire type before loading to make each width a compile-time
  // constant and let the cast do the sign extension.
  auto read_fixed = [&]<class Wire>() -> auto {
    if constexpr (CheckBounds) {
      if (end - p < 1 + static_cast<std::ptrdiff_t>(sizeof(Wire))) return false;
    }
    const auto bits = static_cast<std::make_unsigned_t<Wire>>(load_be(p + 1, sizeof(Wire)));
    const auto v = +std::bit_cast<Wire>(bits);
    if (!std::in_range<T>(v)) return false;
    out = static_cast<T>(v);
    p += 1 + sizeof(Wire);
    return true;
  };
  switch (m) {
    case 0xcc:
      return read_fixed.template operator()<std::uint8_t>();
    case 0xcd:
      return read_fixed.template operator()<std::uint16_t>();
    case 0xce:
      return read_fixed.template operator()<std::uint32_t>();
    case 0xcf:
      return read_fixed.template operator()<std::uint64_t>();
    case 0xd0:
      return read_fixed.template operator()<std::int8_t>();
    case 0xd1:
      return read_fixed.template operator()<std::int16_t>();
    case 0xd2:
      return read_fixed.template operator()<std::int32_t>();
    case 0xd3:
      return read_fixed.template operator()<std::int64_t>();
    default:
      return false;
  }
}

// Prove the byte bound once before unchecked loads. Tag and range checks
// still apply, and the caller commits the cursor only after all values pass.
template <class T>
inline auto read_integer_vector(const unsigned char* p, const unsigned char* end,
                                std::vector<T>& dst) noexcept -> const unsigned char* {
  if (dst.size() <= static_cast<std::size_t>(end - p) / kMaxNumberWireSize) {
    for (auto& v : dst)
      if (!read_int_local<T, false>(p, end, v)) return nullptr;
  } else {
    for (auto& v : dst)
      if (!read_int_local(p, end, v)) return nullptr;
  }
  return p;
}

template <bool Checked = true>
HOSQ_ALWAYS_INLINE auto read_double_local(const unsigned char*& p, const unsigned char* end,
                                          double& out) noexcept -> bool {
  if (Checked && p >= end) return false;
  const unsigned m = *p;
  if (m == 0xcb) {
    if (Checked && end - p < 9) return false;
    out = std::bit_cast<double>(load_be(p + 1, 8));
    p += 9;
    return true;
  }
  if (m == 0xca) {
    if (Checked && end - p < 5) return false;
    out = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(load_be(p + 1, 4))));
    p += 5;
    return true;
  }
  return false;
}

inline auto read_double_vector(const unsigned char*& p, const unsigned char* end,
                               std::vector<double>& out) noexcept -> bool {
  // Binary64 is the longest accepted representation (one marker + 8 bytes).
  // Only omit repeated bounds checks after proving the bound for every item.
  if (out.size() <= static_cast<std::size_t>(end - p) / kMaxNumberWireSize) {
    for (auto& v : out)
      if (!read_double_local<false>(p, end, v)) return false;
  } else {
    for (auto& v : out)
      if (!read_double_local(p, end, v)) return false;
  }
  return true;
}

template <bool Floating, bool Checked = true, class T>
HOSQ_ALWAYS_INLINE auto read_typed_array_element(const unsigned char*& p, const unsigned char* end,
                                                 T& value) noexcept -> bool {
  if constexpr (!Floating) {
    return read_int_local<T, Checked>(p, end, value);
  } else if constexpr (std::same_as<T, double>) {
    return read_double_local<Checked>(p, end, value);
  } else {
    return false;
  }
}

// Return the first unconsumed byte, or nullptr without publishing a partial
// cursor. The caller owns the destination and the single bounds proof.
template <bool Floating, bool Checked, class T>
inline auto read_fixed_array_items(const unsigned char* p, const unsigned char* end, T* dest,
                                   T* last) noexcept -> const unsigned char* {
  for (; dest != last; ++dest) {
    if (!read_typed_array_element<Floating, Checked>(p, end, *dest)) return nullptr;
  }
  return p;
}

// Limit eager initialization and speculative document storage from wire counts.
inline constexpr std::size_t kEagerBytes = std::size_t{1024} * 1024;

template <bool Floating, class T>
HOSQ_ALWAYS_INLINE auto read_number_array(const unsigned char*& p, const unsigned char* end,
                                          std::vector<T>& out) -> bool {
  const auto* cur = p;
  std::uint64_t len{};
  if (!read_array_length(cur, end, len)) return false;
  const auto count = static_cast<std::size_t>(len);
  if (!count) {
    out = std::vector<T>{};
    p = cur;
    return true;
  }
  // A fixarray has at most fifteen items. Validate in bounded stack storage
  // before allocating the result and publishing the cursor.
  if constexpr ((Floating && std::same_as<T, double>) ||
                (!Floating && std::integral<T> && !std::same_as<T, bool>)) {
    if ((*p >> 4) == 9) {
      std::array<T, 15> items{};
      const auto stop = items.data() + count;
      if (count <= static_cast<std::size_t>(end - cur) / kMaxNumberWireSize)
        cur = read_fixed_array_items<Floating, false>(cur, end, items.data(), stop);
      else
        cur = read_fixed_array_items<Floating, true>(cur, end, items.data(), stop);
      if (!cur) return false;
      out = std::vector<T>(items.data(), stop);
      p = cur;
      return true;
    }
  }

  // Keep existing storage untouched until all elements have been accepted.
  std::vector<T> values;
  if (count > kEagerBytes / sizeof(T)) {
    values.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      T v{};
      if (!read_typed_array_element<Floating>(cur, end, v)) return false;
      values.push_back(v);
    }
  } else if constexpr (!Floating &&
                       (std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t>)) {
    // Only an untouched destination can be restored by discarding its allocation.
    const bool direct = out.capacity() == 0 && out.data() == nullptr;
    auto& target = direct ? out : values;
    target.resize(count);
    cur = read_integer_vector(cur, end, target);
    if (!cur) {
      if (direct) std::vector<T>{}.swap(out);
      return false;
    }
    if (direct) {
      p = cur;
      return true;
    }
  } else {
    values.resize(count);
    if constexpr (Floating && std::same_as<T, double>) {
      if (!read_double_vector(cur, end, values)) return false;
    } else {
      for (auto& item : values)
        if (!read_typed_array_element<Floating>(cur, end, item)) return false;
    }
  }
  out = std::move(values);
  p = cur;
  return true;
}

// Scalar map values whose complete wire width is known from the first byte.
inline constexpr auto dom_scalar_tags = []() -> std::array<::hosq::detail::ScalarTag, 256> {
  std::array<::hosq::detail::ScalarTag, 256> map{};
  auto integer = [&](unsigned b, int n) -> void {
    map[b] = {
        .kind = DomKind::Int64, .aux = 0, .width = 1, .immediate = static_cast<std::int8_t>(n)};
  };
  for (unsigned i = 0; i < 128; ++i) integer(i, static_cast<int>(i));
  for (unsigned i = 224; i < 256; ++i) integer(i, static_cast<int>(i) - 256);
  map[0xc0] = {.kind = DomKind::Null, .aux = 0, .width = 1, .immediate = 0};
  map[0xc2] = {.kind = DomKind::Bool, .aux = 0, .width = 1, .immediate = 0};
  map[0xc3] = {.kind = DomKind::Bool, .aux = 1, .width = 1, .immediate = 0};
  map[0xcb] = {.kind = DomKind::Double, .aux = 0, .width = 9, .immediate = 0};
  map[0xcc] = {.kind = DomKind::Int64, .aux = 0, .width = 2, .immediate = 0};
  map[0xcd] = {.kind = DomKind::Int64, .aux = 0, .width = 3, .immediate = 0};
  map[0xce] = {.kind = DomKind::Int64, .aux = 0, .width = 5, .immediate = 0};
  return map;
}();

inline auto decode_timestamp(const unsigned char* p, std::size_t len, InstantValue& out)
    -> ErrorCode {
  InstantValue result;
  switch (len) {
    case 4:
      result.seconds = static_cast<std::int64_t>(load_be(p, 4));
      break;
    case 8: {
      const auto packed = load_be(p, 8);
      result.nanoseconds = static_cast<std::uint32_t>(packed >> 34);
      result.seconds = static_cast<std::int64_t>(packed & 0x3ffffffffULL);
      break;
    }
    case 12:
      result.nanoseconds = static_cast<std::uint32_t>(load_be(p, 4));
      result.seconds = std::bit_cast<std::int64_t>(load_be(p + 4, 8));
      break;
    default:
      return ErrorCode::invalid_length;
  }
  if (result.nanoseconds >= 1000000000) return ErrorCode::out_of_range;
  out = result;
  return ErrorCode::ok;
}

}  // namespace hosq::msgpack::detail

namespace hosq::msgpack::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, InstantValue& output) const -> bool {
  output = {};
  if (!extension_token(s)) return false;
  const auto raw = s.input.substr(s.token.offset, s.token.length);
  if (static_cast<unsigned char>(raw.front()) != 0xff) {
    ::hosq::detail::report_reader_error(
        *this, s,
        {ErrorCode::type_mismatch, s.token.offset, "expected MessagePack timestamp extension"});
    return false;
  }
  const auto payload = raw.substr(1);
  const auto code =
      detail::decode_timestamp(::hosq::detail::byte_data(payload.data()), payload.size(), output);
  if (code != ErrorCode::ok) {
    ::hosq::detail::report_reader_error(
        *this, s,
        {code, s.token.offset,
         code == ErrorCode::invalid_length ? "MessagePack timestamp requires 4, 8, or 12 bytes"
                                           : "MessagePack timestamp nanoseconds exceed 999999999"});
    return false;
  }
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, ExtensionValue& output) const -> bool {
  output = {};
  if (!extension_token(s)) return false;
  const auto raw = s.input.substr(s.token.offset, s.token.length);
  if (static_cast<unsigned char>(raw.front()) == 0xff) {
    InstantValue timestamp;
    if (!read_semantic(s, timestamp)) return false;
  }
  output.type = std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(raw.front()));
  output.payload.reserve(raw.size() - 1);
  for (unsigned char byte : raw.substr(1)) output.payload.push_back(static_cast<std::byte>(byte));
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
template <Expect E>
  requires(E == Expect::next_element_or_end)
HOSQ_ALWAYS_INLINE auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(
    state_type& s) const -> bool {
  if (!s.failure && !s.frames.empty() && s.frames.size() < MaxDepth && s.pos < s.input.size()) {
    const auto ib = static_cast<unsigned char>(s.input[s.pos]);
    auto& frame = s.frames.back();
    if (ib >= 0x80 && ib <= 0x8f && frame.end() == TokenType::ArrayEnd && frame.count()) {
      frame.consume();
      s.scalar = {};
      s.started = true;
      s.token = {s.pos++, 1, TokenType::ObjectBegin, 0};
      s.frames.emplace_back(
          PackedCountedFrame::counted(TokenType::ObjectEnd, std::size_t{2} * (ib - 0x80u)));
      return true;
    }
  }
  return next_token_impl(s);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(state_type& s) const
    -> bool {
  using C = ::hosq::detail::NativeContext;
  if (s.failure) return false;
  if (!s.frames.empty() && s.frames.back().count() == 0) {
    const auto end = s.frames.back().end();
    s.frames.pop_back();
    s.token = {s.pos, 0, end, 0};
    return true;
  }
  if (s.started && s.frames.empty()) {
    if (s.pos != s.input.size())
      return fail(s, ErrorCode::trailing_data, "data after MessagePack root");
    s.token = {s.pos, 0, TokenType::End, 0};
    return true;
  }
  if (!need(s, 1, s.input.size())) return false;
  const auto start = s.pos;
  const unsigned m = static_cast<unsigned char>(s.input[s.pos++]);
  if (!s.frames.empty()) s.frames.back().consume();
  s.started = true;
  s.scalar = {};
  auto count = [&](unsigned n, std::uint64_t& result) -> auto {
    if (!need(s, n, s.input.size())) return false;
    result = uint_bytes(s, n);
    return true;
  };
  auto payload = [&](std::uint64_t n, C context) -> auto {
    if (n > std::numeric_limits<std::size_t>::max())
      return fail(s, ErrorCode::invalid_length, "MessagePack payload exceeds address space");
    if (!need(s, static_cast<std::size_t>(n), s.input.size())) return false;
    const auto offset = s.pos;
    s.pos += static_cast<std::size_t>(n);
    scalar_token(s, offset, context);
    return true;
  };
  auto container = [&](std::uint64_t n, bool map) -> auto {
    if (s.frames.size() >= MaxDepth)
      return fail(s, ErrorCode::depth_limit_exceeded, "MessagePack container depth");
    s.frames.push_back(PackedCountedFrame::counted(map ? TokenType::ObjectEnd : TokenType::ArrayEnd,
                                                   map ? n * 2 : n));
    s.token = {start, s.pos - start, map ? TokenType::ObjectBegin : TokenType::ArrayBegin, 0};
    return true;
  };
  if (m <= 0x7f) {
    s.scalar = std::uint64_t{m};
    scalar_token(s, start, C::number);
    return true;
  }
  if (m >= 0xe0) {
    s.scalar = signed_bits(m, 1);
    scalar_token(s, start, C::number);
    return true;
  }
  if (m >= 0xa0 && m <= 0xbf) return payload(m & 31, C::string);
  if (m >= 0x90 && m <= 0x9f) return container(m & 15, false);
  if (m >= 0x80 && m <= 0x8f) return container(m & 15, true);
  std::uint64_t n = 0;
  if (m == 0xc0) {
    scalar_token(s, start, C::null);
    return true;
  }
  if (m == 0xc2 || m == 0xc3) {
    s.scalar = m == 0xc3;
    scalar_token(s, start, C::boolean);
    return true;
  }
  if (m >= 0xcc && m <= 0xd3) {
    const bool sign = m >= 0xd0;
    const unsigned width = 1u << (m - (sign ? 0xd0 : 0xcc));
    if (!count(width, n)) return false;
    if (sign)
      s.scalar = signed_bits(n, width);
    else
      s.scalar = n;
    scalar_token(s, start, C::number);
    return true;
  }
  if (m == 0xca || m == 0xcb) {
    if (!count(m == 0xca ? 4 : 8, n)) return false;
    s.scalar = m == 0xca ? static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(n)))
                         : std::bit_cast<double>(n);
    scalar_token(s, start, C::number);
    return true;
  }
  if (m >= 0xd9 && m <= 0xdb) {
    if (!count(1u << (m - 0xd9), n)) return false;
    return payload(n, C::string);
  }
  if (m >= 0xc4 && m <= 0xc6) {
    if (!count(1u << (m - 0xc4), n)) return false;
    return payload(n, C::binary);
  }
  if (m >= 0xdc && m <= 0xdf) {
    if (!count((m & 1) ? 4 : 2, n)) return false;
    return container(n, m >= 0xde);
  }
  if ((m >= 0xc7 && m <= 0xc9) || (m >= 0xd4 && m <= 0xd8)) {
    if (m <= 0xc9) {
      if (!count(1u << (m - 0xc7), n)) return false;
    } else
      n = std::uint64_t{1} << (m - 0xd4);
    // Include the signed extension type byte in the opaque token.
    return payload(n + 1, C::extension);
  }
  return fail(s, ErrorCode::invalid_type_marker, "reserved MessagePack marker");
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::extension_token(
    const state_type& s) const -> bool {
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(::hosq::detail::NativeContext::extension)) {
    ::hosq::detail::report_reader_error(
        *this, s, {ErrorCode::type_mismatch, s.token.offset, "expected MessagePack extension"});
    return false;
  }
  if (s.token.length == 0 || s.token.offset > s.input.size() ||
      s.token.length > s.input.size() - s.token.offset) {
    ::hosq::detail::report_reader_error(
        *this, s,
        {ErrorCode::invalid_length, s.token.offset,
         "MessagePack extension token requires an in-bounds type byte"});
    return false;
  }
  return true;
}

}  // namespace hosq::msgpack::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    try_read_text_mapping(State& s, MappingValue<std::string_view, std::string_view>& entries)
        -> bool {
  if (!s.document_storage || s.frames.empty() || s.pos > s.input.size()) return false;
  const auto input = s.document_storage->input();
  if (input.data() != s.input.data() || input.size() < s.input.size()) return false;
  const auto& frame = s.frames.back();
  const auto slots = frame.remaining();
  if (frame.end() != TokenType::ObjectEnd || slots % 2 || slots > s.input.size() - s.pos)
    return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  // Keep the cursor at ObjectBegin. The pipeline discards tentative pairs
  // and replays the scalar decoders if either string fails validation.
  for (std::size_t i = 0; i < slots; i += 2) {
    std::string_view key, text;
    if (!msgpack::detail::read_document_string<CheckUtf8>(p, end, key) ||
        !msgpack::detail::read_document_string<CheckUtf8>(p, end, text))
      return false;
    entries.emplace_back(key, text);
  }
  return msgpack::detail::finish_map(s, static_cast<std::size_t>(p - base), 0);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T>
auto EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_read_array(
    State& s, std::span<T> out) -> bool {
  if (s.frames.empty() || s.pos > s.input.size()) return false;
  const auto& frame = s.frames.back();
  if (frame.end() != TokenType::ArrayEnd || frame.remaining() != out.size()) return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  if constexpr (std::same_as<T, std::string_view>) {
    if (!s.document_storage) return false;
    const auto input = s.document_storage->input();
    if (input.data() != s.input.data() || input.size() < s.input.size()) return false;
    for (auto& text : out)
      if (!msgpack::detail::read_document_string<CheckUtf8>(p, end, text)) return false;
  } else {
    constexpr bool floating = std::floating_point<T>;
    auto* last = out.data() + out.size();
    if (out.size() <= static_cast<std::size_t>(end - p) / msgpack::detail::kMaxNumberWireSize)
      p = msgpack::detail::read_fixed_array_items<floating, false>(p, end, out.data(), last);
    else
      p = msgpack::detail::read_fixed_array_items<floating, true>(p, end, out.data(), last);
    if (!p) return false;
  }
  s.pos = static_cast<std::size_t>(p - base);
  s.frames.pop_back();
  s.token = {s.pos, 0, TokenType::ArrayEnd, 0};
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
inline auto DecodeArraySizeHint<
    msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
    Element>::operator()(const typename msgpack::reader_impl::Reader<N, StorageMode, CheckKeys,
                                                                     CheckUtf8>::state_type& s) const
    -> std::size_t {
  if (s.failure || s.frames.empty() || s.token.type != TokenType::ArrayBegin ||
      s.pos > s.input.size())
    return 0;
  const auto& frame = s.frames.back();
  // Each element requires at least a marker byte. Keep eager reservation
  // bounded even if a hostile header advertises a plausible count.
  if (frame.end() != TokenType::ArrayEnd || frame.count() > s.input.size() - s.pos) return 0;
  const auto limit = s.document_storage && s.input.size() >= msgpack::detail::kEagerBytes
                         ? std::min<std::size_t>(s.input.size(), 4 * msgpack::detail::kEagerBytes)
                         : msgpack::detail::kEagerBytes;
  const auto max_count = limit / sizeof(Element);
  return frame.count() <= max_count ? static_cast<std::size_t>(frame.count()) : max_count;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx) const -> void {
  auto& reader = ctx.reader();
  auto& s = ctx.reader_state();
  if constexpr (Phase == TryPhase::normal) {
    if (!reader.next_token(s)) [[unlikely]]
      return;
  }
  const auto type = s.token.type;
  if (type == TokenType::Scalar) return;
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (s.frames.empty()) return;
    const auto frame = s.frames.back();
    s.frames.pop_back();
    const auto* base = ::hosq::detail::byte_data(s.input.data());
    const auto* p = base + s.pos;
    const auto* end = base + s.input.size();
    ErrorCode err = ErrorCode::ok;
    if (!msgpack::detail::skip_items<N>(p, end, frame.count(), s.frames.size() + 1, err)) {
      s.pos = static_cast<std::size_t>(p - base);
      ::hosq::detail::report_reader_error(reader, s, {err, s.pos, "MessagePack skip failed"});
      s.token = {s.pos, 0, TokenType::Error, 0};
      return;
    }
    s.pos = static_cast<std::size_t>(p - base);
    s.token = {s.pos, 0, frame.end(), 0};
    return;
  }
  ::hosq::detail::report_reader_error(
      reader, s,
      {ErrorCode::type_mismatch, s.token.offset,
       "MessagePack decode::skip expected scalar, array, or object"});
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void {}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool Once, class Slot>
HOSQ_ALWAYS_INLINE auto
EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::read_owned_string(
    Slot& slot, const unsigned char*& p, const unsigned char* end) -> bool {
  std::string_view sv;
  if (!msgpack::detail::read_string_span(p, end, sv)) return false;
  if constexpr (Once) {
    return ::hosq::detail::read_new_binary_owned_string<CheckUtf8>(slot, sv);
  } else {
    if (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)) return false;
    slot.assign(sv.data(), sv.size());
    return true;
  }
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_decode_local(
    Value& value, const unsigned char*& p, const unsigned char* end, std::size_t depth,
    ::hosq::detail::DocumentStorage* storage) -> bool {
  using Dec = typename Value::decoder_type;
  using Storage = typename Value::storage_type;
  if constexpr (::hosq::detail::document_text<Dec>) {
    std::string_view sv;
    if (!storage || !msgpack::detail::read_string_span(p, end, sv) ||
        (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)))
      return false;
    value.value() = sv;
    return true;
  } else if constexpr (::hosq::detail::DocumentArray<Dec>::value ||
                       ::hosq::detail::DocumentArray<Dec>::text) {
    using Info = ::hosq::detail::DocumentArray<Dec>;
    using T = typename Storage::value_type;
    if (!storage || depth >= N || p >= end) return false;
    std::uint64_t len = 0;
    const auto* cur = p;
    if (!msgpack::detail::read_array_length(cur, end, len)) return false;
    // Bound speculative allocation. Publish the slice only after the entire
    // array passes validation, leaving diagnostics to the normal reader.
    if (len > msgpack::detail::kEagerBytes / sizeof(T)) return false;
    T* out = len ? storage->slots<T>(len) : nullptr;
    for (std::size_t i = 0; i < len; ++i) {
      T item;
      if constexpr (Info::text) {
        if (!msgpack::detail::read_string_span(cur, end, item) ||
            (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(item)))
          return false;
      } else if (!msgpack::detail::read_typed_array_element<Info::floating>(cur, end, item))
        return false;
      std::construct_at(out + i, item);
    }
    value.value() = Storage(out, static_cast<std::size_t>(len));
    p = cur;
    return true;
  } else if constexpr (::hosq::detail::BinaryOwnedStringPipeline<Dec>::value) {
    return read_owned_string<::hosq::detail::BinaryOwnedStringPipeline<Dec>::is_once>(value.value(),
                                                                                      p, end);
  } else if constexpr (!CheckKeys && ::hosq::detail::binary_string_mapping<Dec>) {
    // Keep duplicates in input order. Until every pair is valid, both
    // the field and the reader stay at the original fallback point.
    if (depth >= N || p >= end) return false;
    const auto* cur = p + 1;
    std::uint64_t count = 0;
    if ((*p >> 4) == 8)
      count = *p & 15u;
    else if (*p == 0xde || *p == 0xdf) {
      const unsigned width = *p == 0xde ? 2 : 4;
      if (std::cmp_less(end - cur, width)) return false;
      count = msgpack::detail::load_be(cur, width);
      cur += width;
    } else
      return false;
    if (std::cmp_greater(count, (end - cur) / 2) ||
        count > msgpack::detail::kEagerBytes / sizeof(std::pair<std::string, std::string>))
      return false;
    Storage entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::string_view key, text;
      if (!msgpack::detail::read_string_span(cur, end, key) ||
          !msgpack::detail::read_string_span(cur, end, text))
        return false;
      auto& item = entries.emplace_back();
      if (!::hosq::detail::read_new_binary_owned_string<CheckUtf8>(item.first, key) ||
          !::hosq::detail::read_new_binary_owned_string<CheckUtf8>(item.second, text))
        return false;
    }
    p = cur;
    value.value() = std::move(entries);
    return true;
  } else if constexpr (::hosq::detail::BinaryStringArray<Dec>::value) {
    if (depth >= N || p >= end) return false;
    const auto* cur = p;
    std::uint64_t len = 0;
    if (!msgpack::detail::read_array_length(cur, end, len)) return false;
    // Do not reserve from a large untrusted count. Fall back with the
    // cursor and destination unchanged on any mismatch.
    if (len > msgpack::detail::kEagerBytes / sizeof(std::string)) return false;
    std::vector<std::string> strings;
    strings.reserve(static_cast<std::size_t>(len));
    for (std::size_t i = 0; i < len; ++i) {
      std::string_view sv;
      if (!msgpack::detail::read_string_span(cur, end, sv) ||
          !::hosq::detail::read_new_binary_owned_string<CheckUtf8>(strings.emplace_back(), sv))
        return false;
    }
    p = cur;
    value.value() = std::move(strings);
    return true;
  } else if constexpr (::hosq::detail::TypedNumArrayPipelineInfo<Dec>::value) {
    using Array = ::hosq::detail::TypedNumArrayPipelineInfo<Dec>;
    return depth < N && msgpack::detail::read_number_array<Array::floating>(p, end, value.value());
  }
  if constexpr (::hosq::detail::BinaryIntegerPipeline<Dec, Storage>) {
    Storage v{};
    if (!msgpack::detail::read_int_local(p, end, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryDoublePipeline<Dec, Storage>) {
    double v{};
    if (!msgpack::detail::read_double_local(p, end, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryStringViewPipeline<Dec>) {
    std::string_view sv;
    if (!msgpack::detail::read_string_span(p, end, sv)) return false;
    value.value() = sv;
    return true;
  } else if constexpr (::hosq::detail::BinaryBooleanPipeline<Dec>) {
    if (p >= end || (*p != 0xc2 && *p != 0xc3)) return false;
    value.value() = (*p++ == 0xc3);
    return true;
  } else if constexpr (::hosq::detail::BinaryNullPipeline<Dec>) {
    if (p >= end || *p != 0xc0) return false;
    ++p;
    value.value() = nullptr;
    return true;
  }
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class... Entries>
consteval auto
EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::distinct_short_keys()
    -> bool {
  if constexpr (sizeof...(Entries) == 0 || sizeof...(Entries) > 12) return false;
  std::array<bool, 256> seen{};
  constexpr std::array<std::string_view, sizeof...(Entries)> keys{
      std::remove_cvref_t<Entries>::key_literal.view()...};
  for (const auto key : keys) {
    if (key.empty() || key.size() > 31) return false;
    const auto c = static_cast<unsigned char>(key.front());
    if (seen[c]) return false;
    seen[c] = true;
  }
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <StringLiteral Key>
HOSQ_ALWAYS_INLINE auto
EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::short_key_equal(
    std::string_view key) -> bool {
  constexpr auto target = Key.view();
  return key.front() == target.front() && key.size() == target.size() &&
         std::memcmp(key.data() + 1, target.data() + 1, target.size() - 1) == 0;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
auto EntryInput<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                              ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end() != TokenType::ObjectEnd) return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  std::uint64_t rem = s.frames.back().count();
  bool ok = true;
  auto depth = s.frames.size();

  auto member = [&]<std::size_t I>() HOSQ_ALWAYS_INLINE_ATTR -> auto {
    if (seen[I]) {
      ok = false;
      return;
    }
    auto& item = std::get<I>(entries);
    auto& val = ::hosq::detail::EntryAccess::value_elem(item);
    using Value = std::remove_cvref_t<decltype(val)>;
    using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
    if constexpr (std::is_void_v<decltype(val.decode(std::declval<Ctx&>()))>) {
      const auto* cur = p;
      if (try_decode_local(val, cur, end, depth, s.document_storage)) {
        p = cur;
        seen.set(I);
        return;
      }
      s.pos = static_cast<std::size_t>(p - base);
      s.frames.back().set_remaining(rem + 1);
      if (!msgpack::detail::decode_member_value<Ctx>(val, reader, s)) {
        ok = false;
        return;
      }
      p = base + s.pos;
      rem = s.frames.back().count();
      depth = s.frames.size();
      seen.set(I);
      return;
    }
    ok = false;
  };

  auto match_member = [&](std::string_view key) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    if constexpr (distinct_short_keys<Entries...>()) {
      if (key.empty()) return false;
      return [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> auto {
        return ((short_key_equal<std::remove_cvref_t<Entries>::key_literal>(key) &&
                 (member.template operator()<I>(), true)) ||
                ...);
      }(std::index_sequence_for<Entries...>{});
    } else {
      auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
        return std::tuple{meta::make_handler<std::remove_cvref_t<Entries>::key_literal>(
            [&]() HOSQ_ALWAYS_INLINE_ATTR -> auto { member.template operator()<I>(); })...};
      }(std::index_sequence_for<Entries...>{});
      return meta::match(key, handlers);
    }
  };
  while (rem >= 2) {
    const auto* key_start = p;
    std::string_view key;
    const bool text_key = msgpack::detail::read_string_span(p, end, key);
    rem -= 2;
    if (text_key && match_member(key)) {
      if (ok) continue;
      if (s.failure) return false;
    } else if constexpr (SkipUnknown) {
      // Non-text keys leave both slots unread. A text key leaves only its value.
      ErrorCode err = ErrorCode::ok;
      if (msgpack::detail::skip_items<N>(p, end, text_key ? 1 : 2, s.frames.size(), err)) continue;
    }
    // A declined field is retried from its key. Never replay earlier handlers.
    s.pos = static_cast<std::size_t>(key_start - base);
    s.frames.back().set_remaining(rem + 2);
    return false;
  }
  return msgpack::detail::finish_map(s, static_cast<std::size_t>(p - base), rem);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class... Entries, class Fallback>
HOSQ_ALWAYS_INLINE auto EntryInput<msgpack::reader_impl::Reader<
    N, StorageMode, CheckKeys, CheckUtf8>>::decode_ordered_entries(std::tuple<Entries&...>& entries,
                                                                   Reader&, State& s,
                                                                   Fallback& fallback,
                                                                   std::size_t* prefix) const
    -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end() != TokenType::ObjectEnd) return false;
  // A fixstr tag mismatch leaves the entire map for unordered dispatch.
  if constexpr (sizeof...(Entries) > 1) {
    using First = std::tuple_element_t<0, std::tuple<Entries...>>;
    if constexpr (::hosq::detail::ConstKeyEntryT<First>) {
      constexpr auto key = First::key_literal.view();
      if constexpr (key.size() <= 31) {
        if (prefix && s.pos < s.input.size() &&
            static_cast<unsigned char>(s.input[s.pos]) != 0xa0 + key.size()) {
          *prefix = 0;
          return false;
        }
      }
    }
  }
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  std::uint64_t rem = s.frames.back().count();
  const std::size_t depth = s.frames.size();
  std::size_t consumed = 0;
  auto read_next_declared_member = [&]<class Entry>(Entry& entry) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    using RawEntry = std::remove_cvref_t<Entry>;
    if constexpr (::hosq::detail::ConstKeyEntryT<RawEntry>) {
      const auto* cur = p;
      if (!msgpack::detail::read_ordered_key<RawEntry::key_literal>(cur, end)) return false;
      auto& val = ::hosq::detail::EntryAccess::value_elem(entry);
      if (!try_decode_local(val, cur, end, depth, s.document_storage)) return false;
      p = cur;
      ++consumed;
      return true;
    }
    return false;
  };
  // Only the verified prefix is committed. After a mismatch the original
  // decoder resumes at the first unread key, never repeating field effects.
  bool complete = false;
  if (rem >= 2 * sizeof...(Entries)) {
    complete = std::apply(
        [&](auto&... entry) -> auto { return (read_next_declared_member(entry) && ...); }, entries);
    rem -= 2 * consumed;
  }
  if (prefix) *prefix = consumed;
  if (!complete) {
    s.pos = static_cast<std::size_t>(p - base);
    s.frames.back().set_remaining(rem);
    if (prefix) return false;
    const auto resume = [&](auto& entry) -> auto {
      if (consumed) {
        --consumed;
        return true;
      }
      return fallback(entry) && !s.failure;
    };
    if (!std::apply([&](auto&... entry) -> auto { return (resume(entry) && ...); }, entries))
      return false;
    rem = s.frames.back().count();
    p = base + s.pos;
  }
  return msgpack::detail::finish_map(s, static_cast<std::size_t>(p - base), rem);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const
    -> Dom {
  auto& reader = const_cast<Reader&>(ctx.reader());
  auto& s = const_cast<typename Reader::state_type&>(ctx.reader_state());
  return capture(reader, s, max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto DecodeDom<msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::capture(
    Reader& reader, typename Reader::state_type& s, std::size_t max_depth) -> Dom {
  if (s.failure) return {};

  using Keys = ::hosq::detail::CaptureKeys<
      msgpack::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>;
  auto fallback = [&]() -> Dom {
    ::hosq::detail::DomData data;
    std::string scratch;
    if (!::hosq::detail::append_dom_value<Keys>(data, reader, s, 0, max_depth, scratch)) return {};
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  };

  const bool is_obj = s.token.type == TokenType::ObjectBegin;
  const bool is_arr = s.token.type == TokenType::ArrayBegin;
  if ((!is_obj && !is_arr) || s.frames.empty() || max_depth == 0) return fallback();

  const std::uint64_t rem = s.frames.back().count();
  if (is_obj && (rem & 1u) != 0) return fallback();
  const std::uint64_t root_count = is_obj ? (rem >> 1) : rem;
  if (root_count > std::numeric_limits<std::uint32_t>::max()) return fallback();

  const std::size_t eff_max_depth =
      std::min(max_depth, N >= s.frames.size() ? N - s.frames.size() + 1 : std::size_t{0});
  if (eff_max_depth == 0) return fallback();

  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* const end = base + s.input.size();

  ::hosq::detail::DomData data;
  ::hosq::detail::prepare_dom_capture(data, s, true);
  const auto remaining = static_cast<std::size_t>(end - p);
  if (remaining >= 64) {
    ::hosq::detail::reserve_binary_nodes(data, s.input.substr(s.pos), 4);
    if (data.wire.external.empty()) data.arena.reserve(remaining);
  }

  auto push_leaf = [&](DomKind kind, std::uint8_t aux, std::uint32_t count,
                       std::uint64_t payload) -> auto {
    const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
    data.nodes.push_back(::hosq::detail::DomNode::leaf(kind, aux, next, count, payload));
  };

  auto push_str = [&](std::uint32_t len) -> bool {
    if (len > static_cast<std::size_t>(end - p)) return false;
    const std::string_view sv(::hosq::detail::char_data(p), len);
    if (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)) return false;
    const auto off = ::hosq::detail::capture_slice(data, sv.data(), sv.size());
    p += len;
    push_leaf(DomKind::String, 0, len, off);
    return true;
  };

  auto push_bin = [&](std::uint32_t len) -> bool {
    if (len > static_cast<std::size_t>(end - p)) return false;
    const auto off = ::hosq::detail::capture_slice(data, p, len);
    p += len;
    push_leaf(DomKind::Binary, 0, len, off);
    return true;
  };

  auto parse_container = [&](auto&& self, bool obj, std::uint32_t count, std::size_t depth) -> bool {
    const auto cidx = static_cast<std::uint32_t>(data.nodes.size());
    data.nodes.push_back({.kind = obj ? DomKind::Object : DomKind::Array});
    if (count == 0) {
      data.nodes[cidx].set_children(::hosq::detail::kDomNullIdx, ::hosq::detail::kDomNullIdx);
      data.nodes[cidx].next_sibling = cidx + 1;
      return true;
    }

    auto parse_val = [&]() -> bool {
      if (p >= end) return false;
      const unsigned b = *p++;
      if (b <= 0x7fu) {
        push_leaf(DomKind::Int64, 0, 0, b);
        return true;
      }
      if (b >= 0xe0u) {
        const auto v = static_cast<std::int64_t>(b) - 256;
        push_leaf(DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(v));
        return true;
      }
      if ((b & 0xe0u) == 0xa0u) return push_str(b & 0x1fu);
      if ((b & 0xe0u) == 0x80u) {
        if (depth + 1 >= eff_max_depth) [[unlikely]]
          return false;
        return self(self, b < 0x90u, b & 0x0fu, depth + 1);
      }
      switch (b) {
        case 0xc0u:
          push_leaf(DomKind::Null, 0, 0, 0);
          return true;
        case 0xc2u:
        case 0xc3u:
          push_leaf(DomKind::Bool, static_cast<std::uint8_t>(b == 0xc3u), 0, 0);
          return true;
        case 0xc4u:
        case 0xc5u:
        case 0xc6u: {
          const auto width = 1u << (b - 0xc4u);
          if (std::cmp_less(end - p, width)) return false;
          const auto len = static_cast<std::uint32_t>(msgpack::detail::load_be(p, width));
          p += width;
          return push_bin(len);
        }
        case 0xcau: {
          if (end - p < 4) return false;
          const auto bits = ::hosq::detail::wire_integer::load<std::uint32_t>(p, false);
          p += 4;
          const auto d = static_cast<double>(std::bit_cast<float>(bits));
          push_leaf(DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
          return true;
        }
        case 0xcbu: {
          if (end - p < 8) return false;
          const auto bits = ::hosq::detail::wire_integer::load<std::uint64_t>(p, false);
          p += 8;
          push_leaf(DomKind::Double, 0, 0, bits);
          return true;
        }
        case 0xccu:
          if (end - p < 1) return false;
          push_leaf(DomKind::Int64, 0, 0, *p++);
          return true;
        case 0xcdu: {
          if (end - p < 2) return false;
          const auto v = ::hosq::detail::wire_integer::load<std::uint16_t>(p, false);
          p += 2;
          push_leaf(DomKind::Int64, 0, 0, v);
          return true;
        }
        case 0xceu: {
          if (end - p < 4) return false;
          const auto v = ::hosq::detail::wire_integer::load<std::uint32_t>(p, false);
          p += 4;
          push_leaf(DomKind::Int64, 0, 0, v);
          return true;
        }
        case 0xcfu: {
          if (end - p < 8) return false;
          const auto v = ::hosq::detail::wire_integer::load<std::uint64_t>(p, false);
          p += 8;
          const auto kind = v <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                                ? DomKind::Int64
                                : DomKind::Uint64;
          push_leaf(kind, 0, 0, v);
          return true;
        }
        case 0xd0u: {
          if (end - p < 1) return false;
          const auto v = static_cast<std::int64_t>(*p++ ^ 0x80U) - 128;
          push_leaf(DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(v));
          return true;
        }
        case 0xd1u: {
          if (end - p < 2) return false;
          const auto v = static_cast<std::int64_t>(static_cast<std::int16_t>(
              ::hosq::detail::wire_integer::load<std::uint16_t>(p, false)));
          p += 2;
          push_leaf(DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(v));
          return true;
        }
        case 0xd2u: {
          if (end - p < 4) return false;
          const auto v = static_cast<std::int64_t>(static_cast<std::int32_t>(
              ::hosq::detail::wire_integer::load<std::uint32_t>(p, false)));
          p += 4;
          push_leaf(DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(v));
          return true;
        }
        case 0xd3u: {
          if (end - p < 8) return false;
          const auto v = ::hosq::detail::wire_integer::load<std::uint64_t>(p, false);
          p += 8;
          push_leaf(DomKind::Int64, 0, 0, v);
          return true;
        }
        case 0xd9u:
        case 0xdau:
        case 0xdbu: {
          const auto width = 1u << (b - 0xd9u);
          if (std::cmp_less(end - p, width)) return false;
          const auto len = static_cast<std::uint32_t>(msgpack::detail::load_be(p, width));
          p += width;
          return push_str(len);
        }
        case 0xdcu:
        case 0xddu:
        case 0xdeu:
        case 0xdfu: {
          const unsigned width = (b & 1u) ? 4 : 2;
          if (depth + 1 >= eff_max_depth || std::cmp_less(end - p, width)) return false;
          const auto n = static_cast<std::uint32_t>(msgpack::detail::load_be(p, width));
          p += width;
          return self(self, b >= 0xdeu, n, depth + 1);
        }
        case 0xc7u:
        case 0xc8u:
        case 0xc9u:
        case 0xd4u:
        case 0xd5u:
        case 0xd6u:
        case 0xd7u:
        case 0xd8u: {
          std::uint32_t len = 0;
          if (b <= 0xc9u) {
            const auto width = 1u << (b - 0xc7u);
            if (std::cmp_less(end - p, width)) return false;
            len = static_cast<std::uint32_t>(msgpack::detail::load_be(p, width));
            p += width;
          } else {
            len = 1u << (b - 0xd4u);
          }
          if (std::cmp_less_equal(end - p, len)) return false;
          const auto tag = *p++;
          if (tag == 0xffu) {
            InstantValue instant;
            if (msgpack::detail::decode_timestamp(p, len, instant) != ErrorCode::ok) return false;
            ::hosq::detail::capture_binary_pod(data, s, DomKind::Instant, instant);
          } else {
            const auto off = ::hosq::detail::capture_slice(data, p, len);
            push_leaf(DomKind::Extension, tag, len, off);
          }
          p += len;
          return true;
        }
        default:
          return false;
      }
    };

    std::uint32_t last = ::hosq::detail::kDomNullIdx;
    if (!obj) {
      auto i = ::hosq::detail::append_number_run<0xcb, 0xce>(
          data.nodes, p, end, static_cast<std::uint32_t>(count),
          [](unsigned char b, std::int64_t& value) -> bool {
            // Positive and negative fixints carry their value in the tag.
            if (b >= 128 && b < 224) return false;
            value = b < 128 ? b : b - 256;
            return true;
          },
          msgpack::detail::read_int_local<std::int64_t>);
      if (i == count) last = static_cast<std::uint32_t>(data.nodes.size() - 1);
      if (count - i >= 4 && depth + 1 < eff_max_depth)
        i += ::hosq::detail::append_float_pairs<0x92, 0xcb>(
            data.nodes, p, end, static_cast<std::uint32_t>(count - i), last);
      for (; i < count; ++i) {
        last = static_cast<std::uint32_t>(data.nodes.size());
        if (!parse_val()) return false;
      }
    } else {
      constexpr auto& specs = msgpack::detail::dom_scalar_tags;
      Keys keys;
      for (std::uint32_t i = 0; i < count; ++i) {
        const auto key = static_cast<std::uint32_t>(data.nodes.size());
        if (p >= end) return false;
        const auto len = static_cast<unsigned>(*p) - 0xa0;
        if (::hosq::detail::short_ascii_key(p, end, len) && !data.wire.external.empty()) {
          const auto off = ::hosq::detail::capture_slice(data, p + 1, len);
          p += len + 1;
          if constexpr (!CheckKeys) {
            if (::hosq::detail::append_scalar_pair(data.nodes, p, end, specs, off, len, last))
              continue;
          }
          push_leaf(DomKind::String, 0, len, off);
        } else if ((*p & 0xe0u) == 0xa0u) [[likely]] {
          if (!push_str(*p++ & 0x1fu)) return false;
        } else if (!parse_val()) {
          return false;
        }
        if (!keys.insert(data, key)) return false;
        last = static_cast<std::uint32_t>(data.nodes.size());
        if (end - p >= 9) {
          const auto tag = specs[*p];
          if (tag.width) {
            push_leaf(tag.kind, tag.aux, 0, tag.bits(p + 1));
            p += tag.width;
            continue;
          }
        }
        if (!parse_val()) return false;
      }
    }

    data.nodes[last].next_sibling = ::hosq::detail::kDomNullIdx;
    data.nodes[cidx].count = count;
    data.nodes[cidx].set_children(cidx + 1, last);
    data.nodes[cidx].next_sibling = static_cast<std::uint32_t>(data.nodes.size());
    return true;
  };

  if (!parse_container(parse_container, is_obj, static_cast<std::uint32_t>(root_count), 0))
    return fallback();
  data.nodes[0].next_sibling = ::hosq::detail::kDomNullIdx;

  s.pos = static_cast<std::size_t>(p - base);
  s.frames.pop_back();
  s.token = {s.pos, 0, is_obj ? TokenType::ObjectEnd : TokenType::ArrayEnd, 0};
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext
