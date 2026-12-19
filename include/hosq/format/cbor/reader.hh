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
#include "hosq/detail/binary_map_text.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/conversion/wire_integer.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/frame_stack.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/format/cbor/typed_array.hh"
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

namespace hosq::cbor {

struct ReaderOptions {
  bool check_duplication = false;
  std::size_t max_depth = 64;
  FrameStorage frames = FrameStorage::dynamic;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace reader_impl {

// RFC 8949 CBOR reader supporting definite and indefinite arrays/maps,
// float16/32/64, negative integers, binary payloads, and RFC 8746 numeric arrays.
/// Not thread-safe. Use a separate reader and state per thread.
template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
class Reader : public ReaderBase<Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>> {
  static constexpr std::uint64_t indefinite_remaining = std::numeric_limits<std::uint64_t>::max();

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
    static constexpr auto indefinite = std::numeric_limits<std::uint64_t>::max();

    std::uint64_t bits;

    static constexpr auto counted(TokenType end, std::uint64_t count) -> PackedCountedFrame {
      assert(count == indefinite || count < count_mask);
      return {(end == TokenType::ObjectEnd ? map_bit : 0) |
              (count == indefinite ? count_mask : count)};
    }

    [[nodiscard]] auto end() const noexcept -> TokenType {
      return (bits & map_bit) ? TokenType::ObjectEnd : TokenType::ArrayEnd;
    }

    [[nodiscard]] auto count() const noexcept -> std::uint64_t { return bits & count_mask; }

    [[nodiscard]] auto remaining() const noexcept -> std::uint64_t {
      const auto n = count();
      return n == count_mask ? indefinite : n;
    }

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
    // Only the innermost frame can contain packed numeric elements.
    std::uint8_t array_tag = 0;
    mutable ::hosq::detail::ErrorInfo failure = ::hosq::detail::ErrorInfo::ok();

    struct Checkpoint {
      std::size_t pos{};
      bool started{};
      Frames frames;
      Token token{};
      Scalar scalar;
      std::uint8_t binary_subtype{};
      std::uint8_t scalar_marker{};
      std::uint8_t array_tag{};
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

  // A definite sequence of records supplies the common map header directly.
  // All tags, other element types, and exceptional boundaries use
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

}  // namespace hosq::cbor

namespace hosq {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderTraits<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using direct_collect_reader = cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  static constexpr bool check_dom_keys = CheckKeys;
  static constexpr bool prefer_binary_utf8 = true;
  static constexpr Format format = Format::cbor;
  static constexpr bool is_binary_format = true;
};

namespace ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeNumber<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
struct DecodeArraySizeHint<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
                           Element> {
  [[nodiscard]] auto operator()(
      const typename cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>::state_type& s)
      const -> std::size_t;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeBoolean<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeStringView<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeSkipValue<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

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
struct DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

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
struct EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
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

  template <bool DecodeShortArraysOnStack = false, class Value>
  static HOSQ_ALWAYS_INLINE auto try_decode_local(Value& value, const unsigned char*& p,
                                                  const unsigned char* end, std::size_t depth,
                                                  ::hosq::detail::DocumentStorage* storage) -> bool;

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

static_assert(ReaderConcept<cbor::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderErrorAccess<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class State>
  static auto get(const cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                  const State& state) -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                     const State& state, ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::cbor::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::state_type::checkpoint() const -> Checkpoint {
  return {pos, started, frames, token, scalar, binary_subtype, scalar_marker, array_tag};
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
  array_tag = c.array_tag;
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

}  // namespace hosq::cbor::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, class Context>
auto DecodeNumber<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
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
auto DecodeBoolean<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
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
auto DecodeStringView<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> std::string_view {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::string))
    return s.input.substr(s.token.offset, s.token.length);
  ::hosq::detail::report_reader_error(ctx.reader(), s,
                                      {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext

namespace hosq::cbor::detail {

template <class Ctx, class Value, class Reader>
inline auto decode_member_value(Value& val, Reader& reader, typename Reader::state_type& state)
    -> bool {
  // A matched key leaves its value pending on the parent frame. For
  // short definite arrays consume the header here and run the original
  // pipeline once, with the same state as next_token would produce.
  if constexpr (::hosq::detail::record_array<typename Value::decoder_type>) {
    if (state.frames.size() < Reader::options.max_depth && state.pos < state.input.size() &&
        static_cast<unsigned char>(state.input[state.pos]) >= 0x80 &&
        static_cast<unsigned char>(state.input[state.pos]) <= 0x97) {
      const auto length = static_cast<unsigned char>(state.input[state.pos]) & 31u;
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

// RFC 8949 Appendix D half-precision IEEE-754 float16 decode.
[[gnu::noinline]] inline auto decode_half(std::uint16_t half) noexcept -> double {
  const unsigned exponent = (half >> 10) & 31;
  const unsigned fraction = half & 1023;
  const auto sign = static_cast<std::uint64_t>(half >> 15) << 63;
  if (exponent == 0) {
    // The smallest binary16 subnormal is exactly 2^-24.
    const double value = static_cast<double>(fraction) * 0x1p-24;
    return sign ? -value : value;
  }
  // Widen a normal by rebiasing its exponent (1023 - 15). Preserve the
  // existing canonical quiet NaN and its sign, rather than its payload.
  const auto magnitude =
      exponent == 31
          ? std::bit_cast<std::uint64_t>(fraction == 0 ? std::numeric_limits<double>::infinity()
                                                       : std::numeric_limits<double>::quiet_NaN())
          : (static_cast<std::uint64_t>(exponent + 1008) << 52) |
                (static_cast<std::uint64_t>(fraction) << 42);
  return std::bit_cast<double>(sign | magnitude);
}

HOSQ_ALWAYS_INLINE auto read_arg(const unsigned char*& p, const unsigned char* end, unsigned ai,
                                 std::uint64_t& arg) noexcept -> bool {
  if (ai < 24) {
    arg = ai;
    return true;
  }
  const auto available = end - p;
  switch (ai) {
    case 24:
      if (available < 1) return false;
      arg = *p++;
      return true;
    case 25:
      if (available < 2) return false;
      arg = load_be(p, 2);
      p += 2;
      return true;
    case 26:
      if (available < 4) return false;
      arg = load_be(p, 4);
      p += 4;
      return true;
    case 27:
      if (available < 8) return false;
      arg = load_be(p, 8);
      p += 8;
      return true;
    default:
      return false;
  }
}

HOSQ_ALWAYS_INLINE auto read_array_length(const unsigned char*& cur, const unsigned char* end,
                                          std::uint64_t& len) noexcept -> bool {
  if (cur >= end || (*cur >> 5) != 4u) return false;
  const auto info = *cur++ & 31u;
  // Indefinite arrays need the ordinary token loop.
  return read_arg(cur, end, info, len) && std::cmp_less_equal(len, end - cur);
}

inline auto read_string_span(const unsigned char*& p, const unsigned char* end,
                             std::string_view& out) noexcept -> bool {
  if (p >= end) return false;
  const unsigned ib = *p;
  if ((ib >> 5) != 3) return false;
  const unsigned ai = ib & 31;
  if (ai == 31) return false;
  const unsigned char* q = p + 1;
  std::uint64_t n = 0;
  if (!read_arg(q, end, ai, n)) return false;
  if (std::cmp_greater(n, end - q)) return false;
  out = {::hosq::detail::char_data(q), static_cast<std::size_t>(n)};
  p = q + static_cast<std::size_t>(n);
  return true;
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
  if constexpr (Key.size() <= 23) {
    static constexpr auto wire = []() -> auto {
      constexpr auto name = Key.view();
      std::array<unsigned char, name.size() + 1> bytes{};
      bytes[0] = static_cast<unsigned char>(0x60 + name.size());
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

template <std::integral T>
HOSQ_ALWAYS_INLINE auto read_int_local(const unsigned char*& p, const unsigned char* end,
                                       T& out) noexcept -> bool {
  if (p >= end) return false;
  const unsigned ib = *p;
  // Negative integer encodings cannot fit an unsigned destination.
  constexpr unsigned major_limit = std::signed_integral<T> ? 2u : 1u;
  if (ib >= (major_limit << 5)) return false;
  const unsigned major = ib >> 5;
  const unsigned ai = ib & 31;
  if constexpr (std::signed_integral<T> && std::numeric_limits<T>::digits >= 16) {
    // Wider signed destinations can consume a 16-bit CBOR argument directly:
    // both arg and -1 - arg are representable for any 16-bit argument.
    if (ai == 25) {
      if (end - p < 3) return false;
      const auto arg = static_cast<T>(load_be(p + 1, 2));
      out = static_cast<T>(major == 0 ? arg : -1 - arg);
      p += 3;
      return true;
    }
  }
  const unsigned char* q = p + 1;
  std::uint64_t arg = 0;
  if (!read_arg(q, end, ai, arg)) return false;
  // Major type 1 encodes -1 - arg, so signed positive and negative
  // destinations share the same maximum representable argument.
  if (!std::in_range<T>(arg)) return false;
  const auto magnitude = static_cast<T>(arg);
  if constexpr (std::signed_integral<T>)
    out = static_cast<T>(major == 0 ? magnitude : -1 - magnitude);
  else
    out = magnitude;
  p = q;
  return true;
}

template <bool Checked = true>
HOSQ_ALWAYS_INLINE auto read_double_local(const unsigned char*& p, const unsigned char* end,
                                          double& out) noexcept -> bool {
  if (Checked && p >= end) return false;
  const unsigned ib = *p;
  if (ib == 0xfb) {
    if (Checked && end - p < 9) return false;
    out = std::bit_cast<double>(load_be(p + 1, 8));
    p += 9;
    return true;
  }
  if (ib == 0xfa) {
    if (Checked && end - p < 5) return false;
    out = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(load_be(p + 1, 4))));
    p += 5;
    return true;
  }
  if (ib == 0xf9) {
    if (Checked && end - p < 3) return false;
    out = decode_half(static_cast<std::uint16_t>(load_be(p + 1, 2)));
    p += 3;
    return true;
  }
  return false;
}

template <std::size_t MaxDepth>
inline auto skip_items(const unsigned char*& p, const unsigned char* end, std::uint64_t count,
                       bool indefinite_root, std::size_t base_depth, ErrorCode& err) noexcept
    -> bool {
  struct Frame {
    std::uint64_t remaining;
    bool indefinite;
  };

  std::array<Frame, MaxDepth + 2> stack{};
  std::size_t sp = 0;
  stack[0] = {count, indefinite_root};
  while (true) {
    auto& top = stack[sp];
    if (!top.indefinite && top.remaining == 0) {
      if (sp == 0) return true;
      --sp;
      continue;
    }
    if (p >= end) {
      err = ErrorCode::unexpected_eof;
      return false;
    }
    if (top.indefinite && *p == 0xff) {
      ++p;
      if (sp == 0) return true;
      --sp;
      continue;
    }
    if (!top.indefinite) --top.remaining;

    const unsigned ib = *p++;
    const unsigned major = ib >> 5;
    const unsigned ai = ib & 31;
    if (major == 0 || major == 1) {
      std::uint64_t arg = 0;
      if (!read_arg(p, end, ai, arg)) {
        err = ai > 27 ? ErrorCode::invalid_type_marker : ErrorCode::unexpected_eof;
        return false;
      }
      continue;
    }
    if (major == 2 || major == 3) {
      if (ai == 31) {
        while (true) {
          if (p >= end) {
            err = ErrorCode::unexpected_eof;
            return false;
          }
          if (*p == 0xff) {
            ++p;
            break;
          }
          const unsigned cb = *p++;
          if ((cb >> 5) != major || (cb & 31) == 31) {
            err = ErrorCode::invalid_token;
            return false;
          }
          std::uint64_t len = 0;
          if (!read_arg(p, end, cb & 31, len) || std::cmp_greater(len, end - p)) {
            err = ErrorCode::unexpected_eof;
            return false;
          }
          p += static_cast<std::size_t>(len);
        }
        continue;
      }
      std::uint64_t len = 0;
      if (!read_arg(p, end, ai, len) || std::cmp_greater(len, end - p)) {
        err = ai > 27 ? ErrorCode::invalid_type_marker : ErrorCode::unexpected_eof;
        return false;
      }
      p += static_cast<std::size_t>(len);
      continue;
    }
    if (major == 4 || major == 5) {
      if (base_depth + sp >= MaxDepth) {
        err = ErrorCode::depth_limit_exceeded;
        return false;
      }
      if (ai == 31) {
        stack[++sp] = {0, true};
        continue;
      }
      std::uint64_t n = 0;
      if (!read_arg(p, end, ai, n)) {
        err = ai > 27 ? ErrorCode::invalid_type_marker : ErrorCode::unexpected_eof;
        return false;
      }
      const std::uint64_t items = major == 5 ? n * 2ULL : n;
      if (items > 0) stack[++sp] = {items, false};
      continue;
    }
    if (major == 6) {
      std::uint64_t tag = 0;
      if (!read_arg(p, end, ai, tag)) {
        err = ErrorCode::invalid_token;
        return false;
      }
      if (tag >= 64 && tag <= 87) {
        const auto width = array_width(static_cast<unsigned>(tag));
        if (tag == 76 || width > 8) {
          err = ErrorCode::unsupported_type;
          return false;
        }
        if (base_depth + sp >= MaxDepth) {
          err = ErrorCode::depth_limit_exceeded;
          return false;
        }
        std::uint64_t bytes{};
        if (p == end || (*p >> 5) != 2) {
          err = ErrorCode::invalid_token;
          return false;
        }
        const auto info = *p++ & 31u;
        if (!read_arg(p, end, info, bytes) || bytes % width || std::cmp_greater(bytes, end - p)) {
          err = ErrorCode::invalid_length;
          return false;
        }
        p += bytes;
        continue;
      }
      // Tagged item still consumes the same slot; restore count.
      if (!top.indefinite) ++top.remaining;
      continue;
    }
    // Major type 7: simple values and floats.
    if (ai <= 23) continue;
    if (ai == 24) {
      if (p >= end) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      ++p;
      continue;
    }
    if (ai >= 25 && ai <= 27) {
      const unsigned w = 1u << (ai - 24);
      if (std::cmp_less(end - p, w)) {
        err = ErrorCode::unexpected_eof;
        return false;
      }
      p += w;
      continue;
    }
    err = ErrorCode::invalid_type_marker;
    return false;
  }
}

// Limit eager initialization and speculative document storage from wire counts.
inline constexpr std::size_t kEagerBytes = std::size_t{1024} * 1024;

// The same conversion fills document slots, a short stack buffer, or a
// vector. Only a complete sequence is published to the destination.
template <bool Floating, class T>
HOSQ_ALWAYS_INLINE auto read_number_items(const unsigned char*& p, const unsigned char* end, T* out,
                                          std::size_t count) noexcept -> bool {
  if constexpr (Floating && std::same_as<T, double>) {
    // A marker and binary64 payload bound all three accepted float widths.
    // Prove the bound once when possible. Every item still needs its marker.
    constexpr auto max_width = 1 + sizeof(double);
    if (count <= static_cast<std::size_t>(end - p) / max_width) {
      for (std::size_t i = 0; i < count; ++i) {
        double value{};
        if (!read_double_local<false>(p, end, value)) return false;
        std::construct_at(out + i, value);
      }
      return true;
    }
  }
  for (std::size_t i = 0; i < count; ++i) {
    T value{};
    if constexpr (!Floating) {
      if (!read_int_local(p, end, value)) return false;
    } else if constexpr (std::same_as<T, double>) {
      if (!read_double_local(p, end, value)) return false;
    } else {
      return false;
    }
    std::construct_at(out + i, value);
  }
  return true;
}

template <bool Floating, bool DecodeShortArraysOnStack, class T>
HOSQ_ALWAYS_INLINE auto read_number_array(const unsigned char*& p, const unsigned char* end,
                                          std::vector<T>& out) -> bool {
  const auto* cur = p;
  std::uint64_t len{};
  if (!read_array_length(cur, end, len)) return false;
  const auto count = static_cast<std::size_t>(len);
  if (count == 0) {
    out = std::vector<T>{};
    p = cur;
    return true;
  }
  // Inline-length arrays fit in bounded stack storage. The ordered prefix
  // uses a sized vector to avoid a large stack frame for wide schemas.
  if constexpr (DecodeShortArraysOnStack &&
                ((Floating && std::same_as<T, double>) || (!Floating && std::integral<T>))) {
    if ((*p & 31u) < 24u) {
      std::array<T, 23> decoded{};
      if (!read_number_items<Floating>(cur, end, decoded.data(), count)) return false;
      out = std::vector<T>(decoded.data(), decoded.data() + count);
      p = cur;
      return true;
    }
  }
  std::vector<T> values(count);
  if (!read_number_items<Floating>(cur, end, values.data(), count)) return false;
  out = std::move(values);
  p = cur;
  return true;
}

// RFC 8746 arrays carry a single numeric tag and a definite byte string.
// Both root and nested arrays use this path after the byte count is checked.
inline auto append_typed_array(::hosq::detail::DomData& data, const unsigned char*& p, unsigned tag,
                               std::uint64_t count) -> bool {
  using ::hosq::detail::DomNode;
  using ::hosq::detail::kDomNullIdx;
  const auto start = static_cast<std::uint32_t>(data.nodes.size());
  if (count >= kDomNullIdx - start) return false;
  const auto last = start + static_cast<std::uint32_t>(count);
  const auto width = array_width(tag);
  const bool little = (tag & 4u) != 0;
  data.nodes.reserve(last + 1);
  auto* nodes = data.nodes.data();
  nodes[start] = {
      .kind = DomKind::Array, .next_sibling = last + 1, .count = static_cast<std::uint32_t>(count)};
  nodes[start].set_children(count ? start + 1 : kDomNullIdx, count ? last : kDomNullIdx);
  if (count) {
    auto fill = [&](auto convert) -> void {
      for (auto i = start + 1; i <= last; ++i, p += width) {
        const auto bits = ::hosq::detail::wire_integer::load(p, width, little);
        nodes[i] = convert(bits, i + 1);
      }
    };
    if (tag < 72) {
      fill([](std::uint64_t bits, std::uint32_t next) -> DomNode {
        return DomNode::leaf(bits >> 63 ? DomKind::Uint64 : DomKind::Int64, 0, next, 0, bits);
      });
    } else if (tag < 80) {
      const auto sign = std::uint64_t{1} << (width * 8 - 1);
      fill([sign](std::uint64_t bits, std::uint32_t next) -> DomNode {
        return DomNode::leaf(DomKind::Int64, 0, next, 0, (bits ^ sign) - sign);
      });
    } else {
      fill([width](std::uint64_t bits, std::uint32_t next) -> DomNode {
        if (width == 2)
          bits = std::bit_cast<std::uint64_t>(decode_half(static_cast<std::uint16_t>(bits)));
        else if (width == 4)
          bits = std::bit_cast<std::uint64_t>(
              static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits))));
        return DomNode::leaf(DomKind::Double, 0, next, 0, bits);
      });
    }
    nodes[last].next_sibling = kDomNullIdx;
  }
  data.nodes.set_size_unchecked(last + 1);
  return true;
}

// Scalar map values whose complete wire width is known from the first byte.
inline constexpr auto dom_scalar_tags = []() -> std::array<::hosq::detail::ScalarTag, 256> {
  std::array<::hosq::detail::ScalarTag, 256> map{};
  auto integer = [&](unsigned b, int n) -> void {
    map[b] = {
        .kind = DomKind::Int64, .aux = 0, .width = 1, .immediate = static_cast<std::int8_t>(n)};
  };
  for (unsigned i = 0; i < 24; ++i) {
    integer(i, static_cast<int>(i));
    integer(32 + i, -static_cast<int>(i) - 1);
  }
  map[0xf6] = {.kind = DomKind::Null, .aux = 0, .width = 1, .immediate = 0};
  map[0xf4] = {.kind = DomKind::Bool, .aux = 0, .width = 1, .immediate = 0};
  map[0xf5] = {.kind = DomKind::Bool, .aux = 1, .width = 1, .immediate = 0};
  map[0xfb] = {.kind = DomKind::Double, .aux = 0, .width = 9, .immediate = 0};
  map[0x18] = {.kind = DomKind::Int64, .aux = 0, .width = 2, .immediate = 0};
  map[0x19] = {.kind = DomKind::Int64, .aux = 0, .width = 3, .immediate = 0};
  map[0x1a] = {.kind = DomKind::Int64, .aux = 0, .width = 5, .immediate = 0};
  return map;
}();

}  // namespace hosq::cbor::detail

namespace hosq::cbor::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
template <Expect E>
  requires(E == Expect::next_element_or_end)
HOSQ_ALWAYS_INLINE auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(
    state_type& s) const -> bool {
  if (!s.array_tag && !s.failure && !s.frames.empty()) {
    auto& frame = s.frames.back();
    if (frame.end() == TokenType::ArrayEnd && frame.remaining() != indefinite_remaining) {
      if (frame.remaining() == 0) {
        s.frames.pop_back();
        s.token = {s.pos, 0, TokenType::ArrayEnd, 0};
        return true;
      }
      if (s.pos >= s.input.size()) return next_token_impl(s);
      const auto ib = static_cast<unsigned char>(s.input[s.pos]);
      if (ib == 0xfb && s.input.size() - s.pos >= 9) {
        const auto start = s.pos++;
        frame.consume();
        s.scalar = std::bit_cast<double>(uint_bytes(s, 8));
        scalar_token(s, start, ::hosq::detail::NativeContext::number);
        return true;
      }
      // Major types 4 and 5 with an inline count need no argument bytes.
      if ((ib >> 6) == 2 && (ib & 31u) < 24 && s.frames.size() < MaxDepth) {
        const bool map = (ib & 32u) != 0;
        frame.consume();
        s.scalar = {};
        s.token = {s.pos++, 1, map ? TokenType::ObjectBegin : TokenType::ArrayBegin, 0};
        s.frames.emplace_back(PackedCountedFrame::counted(
            map ? TokenType::ObjectEnd : TokenType::ArrayEnd, (ib & 31u) << map));
        return true;
      }
    }
  }
  return next_token_impl(s);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(state_type& s) const
    -> bool {
  using C = ::hosq::detail::NativeContext;
  if (s.failure) return false;
  if (!s.frames.empty()) {
    const auto& top = s.frames.back();
    if (top.remaining() == 0) {
      s.array_tag = 0;
      const auto end = top.end();
      s.frames.pop_back();
      s.token = {s.pos, 0, end, 0};
      return true;
    }
    if (const unsigned tag = s.array_tag) {
      const auto start = s.pos;
      const unsigned width = detail::array_width(tag);
      const auto bits = uint_bytes(s, width, (tag & 4u) != 0);
      if (tag < 72)
        s.scalar = bits;
      else if (tag < 80)
        s.scalar = signed_bits(bits, width);
      else if (width == 2)
        s.scalar = detail::decode_half(static_cast<std::uint16_t>(bits));
      else if (width == 4)
        s.scalar = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits)));
      else
        s.scalar = std::bit_cast<double>(bits);
      s.frames.back().consume();
      scalar_token(s, start, C::number);
      return true;
    }
    if (top.remaining() == indefinite_remaining) {
      if (!need(s, 1, s.input.size())) return false;
      if (static_cast<unsigned char>(s.input[s.pos]) == 0xff) {
        if (top.end() == TokenType::ObjectEnd && !top.key())
          return fail(s, ErrorCode::invalid_token, "odd number of items in indefinite CBOR map");
        ++s.pos;
        const auto end = top.end();
        s.frames.pop_back();
        s.token = {s.pos - 1, 1, end, 0};
        return true;
      }
    }
  }
  if (s.started && s.frames.empty()) {
    if (s.pos != s.input.size()) return fail(s, ErrorCode::trailing_data, "data after CBOR root");
    s.token = {s.pos, 0, TokenType::End, 0};
    return true;
  }

  // Unrecognized semantic tags remain transparent.
  unsigned array_tag = 0;
  while (true) {
    if (!need(s, 1, s.input.size())) return false;
    const unsigned ib = static_cast<unsigned char>(s.input[s.pos]);
    if ((ib >> 5) != 6) break;
    if (array_tag) return fail(s, ErrorCode::invalid_token, "expected CBOR typed array byte string");
    ++s.pos;
    const unsigned ai = ib & 31;
    if (ai >= 24 && ai <= 27) {
      const unsigned w = 1u << (ai - 24);
      if (!need(s, w, s.input.size())) return false;
      const auto tag = uint_bytes(s, w);
      if (tag >= 64 && tag <= 87) array_tag = static_cast<unsigned>(tag);
    } else if (ai > 27) {
      return fail(s, ErrorCode::invalid_type_marker, "invalid CBOR tag");
    }
  }

  if (!need(s, 1, s.input.size())) return false;
  const auto start = s.pos;
  const unsigned ib = static_cast<unsigned char>(s.input[s.pos++]);
  const unsigned major = ib >> 5;
  const unsigned ai = ib & 31;
  if (!s.frames.empty()) {
    auto& top = s.frames.back();
    if (top.remaining() != indefinite_remaining)
      top.consume();
    else if (top.end() == TokenType::ObjectEnd)
      top.toggle_key();
  }
  s.started = true;
  s.scalar = {};

  auto read_uint = [&](std::uint64_t& out) -> bool {
    if (ai < 24) {
      out = ai;
      return true;
    }
    if (ai > 27) return fail(s, ErrorCode::invalid_type_marker, "reserved CBOR additional info");
    const unsigned w = 1u << (ai - 24);
    if (!need(s, w, s.input.size())) return false;
    out = uint_bytes(s, w);
    return true;
  };

  if (array_tag) {
    if (major != 2 || ai == 31)
      return fail(s, ErrorCode::invalid_token, "expected definite CBOR typed array byte string");
    const auto width = detail::array_width(array_tag);
    if (array_tag == 76 || width > 8)
      return fail(s, ErrorCode::unsupported_type, "unsupported CBOR typed array tag");
    if (s.frames.size() >= MaxDepth)
      return fail(s, ErrorCode::depth_limit_exceeded, "CBOR container depth");
    std::uint64_t bytes{};
    if (!read_uint(bytes)) return false;
    if (bytes % width || bytes / width >= PackedCountedFrame::count_mask)
      return fail(s, ErrorCode::invalid_length, "invalid CBOR typed array length");
    if (bytes > s.input.size() - s.pos)
      return fail(s, ErrorCode::unexpected_eof, "truncated CBOR typed array");
    s.frames.emplace_back(PackedCountedFrame::counted(TokenType::ArrayEnd, bytes / width));
    s.array_tag = static_cast<std::uint8_t>(array_tag);
    s.token = {start, s.pos - start, TokenType::ArrayBegin, 0};
    return true;
  }
  if (major == 0) {
    std::uint64_t v = 0;
    if (!read_uint(v)) return false;
    s.scalar = v;
    scalar_token(s, start, C::number);
    return true;
  }
  if (major == 1) {
    std::uint64_t mag = 0;
    if (!read_uint(mag)) return false;
    if (mag > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return fail(s, ErrorCode::out_of_range, "CBOR negative integer below int64 min");
    s.scalar = static_cast<std::int64_t>(-1 - static_cast<std::int64_t>(mag));
    scalar_token(s, start, C::number);
    return true;
  }
  if (major == 2 || major == 3) {
    if (ai == 31)
      return fail(s, ErrorCode::unsupported_type, "indefinite-length CBOR strings are unsupported");
    std::uint64_t n = 0;
    if (!read_uint(n)) return false;
    if (n > std::numeric_limits<std::size_t>::max())
      return fail(s, ErrorCode::invalid_length, "CBOR payload exceeds address space");
    if (!need(s, static_cast<std::size_t>(n), s.input.size())) return false;
    const auto offset = s.pos;
    s.pos += static_cast<std::size_t>(n);
    scalar_token(s, offset, major == 3 ? C::string : C::binary);
    return true;
  }
  if (major == 4 || major == 5) {
    if (s.frames.size() >= MaxDepth)
      return fail(s, ErrorCode::depth_limit_exceeded, "CBOR container depth");
    const bool map = major == 5;
    std::uint64_t rem = indefinite_remaining;
    if (ai != 31) {
      std::uint64_t n = 0;
      if (!read_uint(n)) return false;
      if (map && n > std::numeric_limits<std::uint64_t>::max() / 2)
        return fail(s, ErrorCode::invalid_length, "CBOR map count overflow");
      rem = map ? n * 2ULL : n;
      if (rem >= PackedCountedFrame::count_mask)
        return fail(s, ErrorCode::invalid_length, "CBOR container count");
    }
    s.frames.push_back(
        PackedCountedFrame::counted(map ? TokenType::ObjectEnd : TokenType::ArrayEnd, rem));
    s.token = {start, s.pos - start, map ? TokenType::ObjectBegin : TokenType::ArrayBegin, 0};
    return true;
  }
  if (major == 7) {
    if (ai == 20 || ai == 21) {
      s.scalar = (ai == 21);
      scalar_token(s, start, C::boolean);
      return true;
    }
    if (ai == 22 || ai == 23) {
      scalar_token(s, start, C::null);
      return true;
    }
    if (ai == 25) {
      if (!need(s, 2, s.input.size())) return false;
      s.scalar = detail::decode_half(static_cast<std::uint16_t>(uint_bytes(s, 2)));
      scalar_token(s, start, C::number);
      return true;
    }
    if (ai == 26) {
      if (!need(s, 4, s.input.size())) return false;
      s.scalar =
          static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(uint_bytes(s, 4))));
      scalar_token(s, start, C::number);
      return true;
    }
    if (ai == 27) {
      if (!need(s, 8, s.input.size())) return false;
      s.scalar = std::bit_cast<double>(uint_bytes(s, 8));
      scalar_token(s, start, C::number);
      return true;
    }
  }
  return fail(s, ErrorCode::invalid_type_marker, "unsupported CBOR simple value or marker");
}

}  // namespace hosq::cbor::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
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
    if (!cbor::detail::read_document_string<CheckUtf8>(p, end, key) ||
        !cbor::detail::read_document_string<CheckUtf8>(p, end, text))
      return false;
    entries.emplace_back(key, text);
  }
  return cbor::detail::finish_map(s, static_cast<std::size_t>(p - base), 0);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T>
auto EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_read_array(
    State& s, std::span<T> out) -> bool {
  if (s.frames.empty() || s.pos > s.input.size()) return false;
  const auto& frame = s.frames.back();
  if (frame.end() != TokenType::ArrayEnd || frame.remaining() != out.size()) return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  if constexpr (std::same_as<T, std::string_view>) {
    if (s.array_tag || !s.document_storage) return false;
    const auto input = s.document_storage->input();
    if (input.data() != s.input.data() || input.size() < s.input.size()) return false;
    for (auto& text : out)
      if (!cbor::detail::read_document_string<CheckUtf8>(p, end, text)) return false;
  } else {
    if (s.array_tag) {
      // RFC 8746 payloads omit the per-element markers. Leave byte-order
      // changes and numeric conversions to normal token traversal.
      if (s.array_tag != cbor::detail::array_tag<T>() ||
          out.size_bytes() > static_cast<std::size_t>(end - p))
        return false;
      std::memcpy(out.data(), p, out.size_bytes());
      p += out.size_bytes();
      s.array_tag = 0;
    } else if (!cbor::detail::read_number_items<std::floating_point<T>>(p, end, out.data(),
                                                                        out.size())) {
      return false;
    }
  }
  s.pos = static_cast<std::size_t>(p - base);
  s.frames.pop_back();
  s.token = {s.pos, 0, TokenType::ArrayEnd, 0};
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
inline auto DecodeArraySizeHint<
    cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
    Element>::operator()(const typename cbor::reader_impl::Reader<N, StorageMode, CheckKeys,
                                                                  CheckUtf8>::state_type& s) const
    -> std::size_t {
  if (s.failure || s.frames.empty() || s.token.type != TokenType::ArrayBegin) return 0;
  const auto& f = s.frames.back();
  if (f.end() != TokenType::ArrayEnd || f.remaining() > s.input.size() - s.pos) return 0;
  // Never speculatively allocate an arbitrary amount on an unverified count.
  const auto limit = s.document_storage && s.input.size() >= cbor::detail::kEagerBytes
                         ? std::min<std::size_t>(s.input.size(), 4 * cbor::detail::kEagerBytes)
                         : cbor::detail::kEagerBytes;
  const auto count_limit = limit / sizeof(Element);
  return f.remaining() <= count_limit ? static_cast<std::size_t>(f.remaining()) : count_limit;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx) const -> void {
  auto& reader = ctx.reader();
  auto& s = ctx.reader_state();
  if constexpr (Phase == TryPhase::normal) {
    if (!reader.next_token(s)) [[unlikely]]
      return;
  }
  if (s.token.type == TokenType::Scalar) return;
  if (s.token.type == TokenType::ObjectBegin || s.token.type == TokenType::ArrayBegin) {
    if (s.frames.empty()) return;
    const auto frame = s.frames.back();
    s.frames.pop_back();
    if (s.array_tag) {
      s.pos += frame.remaining() * cbor::detail::array_width(s.array_tag);
      s.array_tag = 0;
      s.token = {s.pos, 0, frame.end(), 0};
      return;
    }
    const auto* base = ::hosq::detail::byte_data(s.input.data());
    const auto* p = base + s.pos;
    const auto* end = base + s.input.size();
    const bool indef = frame.remaining() == std::numeric_limits<std::uint64_t>::max();
    ErrorCode err = ErrorCode::ok;
    if (!cbor::detail::skip_items<N>(p, end, indef ? 0 : frame.remaining(), indef,
                                     s.frames.size() + 1, err)) {
      s.pos = static_cast<std::size_t>(p - base);
      ::hosq::detail::report_reader_error(reader, s, {err, s.pos, "CBOR skip failed"});
      s.token = {s.pos, 0, TokenType::Error, 0};
      return;
    }
    s.pos = static_cast<std::size_t>(p - base);
    s.token = {s.pos, 0, frame.end(), 0};
    return;
  }
  ::hosq::detail::report_reader_error(reader, s,
                                      {ErrorCode::type_mismatch, s.token.offset,
                                       "CBOR decode::skip expected scalar, array, or object"});
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void {}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool DecodeShortArraysOnStack, class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_decode_local(
    Value& value, const unsigned char*& p, const unsigned char* end, std::size_t depth,
    ::hosq::detail::DocumentStorage* storage) -> bool {
  using Dec = typename Value::decoder_type;
  using Storage = typename Value::storage_type;
  if constexpr (::hosq::detail::document_text<Dec>) {
    std::string_view sv;
    if (!storage || !cbor::detail::read_string_span(p, end, sv) ||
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
    // Matching native payloads still need aligned, document-owned storage.
    // Other widths and byte orders use the checked scalar conversion path.
    if constexpr (!Info::text && std::is_arithmetic_v<T> && !std::same_as<T, bool> &&
                  sizeof(T) <= 8) {
      if (*p == 0xd8 && end - p >= 3 && p[1] == cbor::detail::array_tag<T>() && (p[2] >> 5) == 2) {
        cur = p + 3;
        if (!cbor::detail::read_arg(cur, end, p[2] & 31u, len) || len % sizeof(T) ||
            std::cmp_greater(len, end - cur) || len > cbor::detail::kEagerBytes)
          return false;
        const auto count = static_cast<std::size_t>(len / sizeof(T));
        T* out = count ? storage->slots<T>(count) : nullptr;
        if (count) std::memcpy(out, cur, static_cast<std::size_t>(len));
        value.value() = Storage(out, count);
        p = cur + len;
        return true;
      }
    }
    if (!cbor::detail::read_array_length(cur, end, len)) return false;
    // Bound speculative allocation. Publish the slice only after the entire
    // array passes validation, leaving diagnostics to the normal reader.
    if (len > cbor::detail::kEagerBytes / sizeof(T)) return false;
    T* out = len ? storage->slots<T>(len) : nullptr;
    if constexpr (Info::text) {
      for (std::size_t i = 0; i < len; ++i) {
        T item;
        if (!cbor::detail::read_string_span(cur, end, item) ||
            (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(item)))
          return false;
        std::construct_at(out + i, item);
      }
    } else if (!cbor::detail::read_number_items<Info::floating>(cur, end, out, len)) {
      return false;
    }
    value.value() = Storage(out, static_cast<std::size_t>(len));
    p = cur;
    return true;
  } else if constexpr (::hosq::detail::BinaryOwnedStringPipeline<Dec>::value) {
    std::string_view sv;
    if (!cbor::detail::read_string_span(p, end, sv)) return false;
    if constexpr (::hosq::detail::BinaryOwnedStringPipeline<Dec>::is_once) {
      return ::hosq::detail::read_new_binary_owned_string<CheckUtf8>(value.value(), sv);
    } else {
      if (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)) return false;
      value.value().assign(sv.data(), sv.size());
      return true;
    }
  } else if constexpr (!CheckKeys && ::hosq::detail::binary_string_mapping<Dec>) {
    // Keep duplicates in input order. Until every pair is valid, both
    // the field and the reader stay at the original fallback point.
    if (depth >= N || p >= end) return false;
    const auto* cur = p + 1;
    std::uint64_t count = 0;
    if ((*p >> 5) != 5 || !cbor::detail::read_arg(cur, end, *p & 31u, count)) return false;
    if (std::cmp_greater(count, (end - cur) / 2) ||
        count > cbor::detail::kEagerBytes / sizeof(std::pair<std::string, std::string>))
      return false;
    Storage entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::string_view key, text;
      if (!cbor::detail::read_string_span(cur, end, key) ||
          !cbor::detail::read_string_span(cur, end, text))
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
    if (!cbor::detail::read_array_length(cur, end, len)) return false;
    // Do not reserve from a large untrusted count. Fall back with the
    // cursor and destination unchanged on any mismatch.
    if (len > cbor::detail::kEagerBytes / sizeof(std::string)) return false;
    std::vector<std::string> strings;
    strings.reserve(static_cast<std::size_t>(len));
    for (std::size_t i = 0; i < len; ++i) {
      std::string_view sv;
      if (!cbor::detail::read_string_span(cur, end, sv) ||
          !::hosq::detail::read_new_binary_owned_string<CheckUtf8>(strings.emplace_back(), sv))
        return false;
    }
    p = cur;
    value.value() = std::move(strings);
    return true;
  } else if constexpr (::hosq::detail::TypedNumArrayPipelineInfo<Dec>::value) {
    using Array = ::hosq::detail::TypedNumArrayPipelineInfo<Dec>;
    return depth < N && cbor::detail::read_number_array<Array::floating, DecodeShortArraysOnStack>(
                            p, end, value.value());
  }
  if constexpr (::hosq::detail::BinaryIntegerPipeline<Dec, Storage>) {
    Storage v{};
    if (!cbor::detail::read_int_local(p, end, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryDoublePipeline<Dec, Storage>) {
    double v{};
    if (!cbor::detail::read_double_local(p, end, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryStringViewPipeline<Dec>) {
    std::string_view sv;
    if (!cbor::detail::read_string_span(p, end, sv)) return false;
    value.value() = sv;
    return true;
  } else if constexpr (::hosq::detail::BinaryBooleanPipeline<Dec>) {
    if (p >= end || (*p != 0xf4 && *p != 0xf5)) return false;
    value.value() = (*p++ == 0xf5);
    return true;
  } else if constexpr (::hosq::detail::BinaryNullPipeline<Dec>) {
    if (p >= end || (*p != 0xf6 && *p != 0xf7)) return false;
    ++p;
    value.value() = nullptr;
    return true;
  }
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
auto EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                              ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end() != TokenType::ObjectEnd ||
      s.frames.back().remaining() == std::numeric_limits<std::uint64_t>::max())
    return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  std::uint64_t rem = s.frames.back().remaining();
  bool ok = true;

  auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
    return std::tuple{meta::make_handler<std::remove_cvref_t<Entries>::key_literal>(
        [&]() HOSQ_ALWAYS_INLINE_ATTR -> void {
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
            if (try_decode_local<true>(val, cur, end, s.frames.size(), s.document_storage)) {
              p = cur;
              seen.set(I);
              return;
            }
            s.pos = static_cast<std::size_t>(p - base);
            s.frames.back().set_remaining(rem + 1);
            if (!cbor::detail::decode_member_value<Ctx>(val, reader, s)) {
              ok = false;
              return;
            }
            p = base + s.pos;
            rem = s.frames.back().remaining();
            seen.set(I);
            return;
          }
          ok = false;
        })...};
  }(std::index_sequence_for<Entries...>{});

  while (rem >= 2) {
    const auto* key_start = p;
    std::string_view key;
    const bool text_key = cbor::detail::read_string_span(p, end, key);
    rem -= 2;
    if (text_key && meta::match(key, handlers)) {
      if (ok) continue;
      if (s.failure) return false;
    } else if constexpr (SkipUnknown) {
      // Non-text keys leave both slots unread. A text key leaves only its value.
      ErrorCode err = ErrorCode::ok;
      if (cbor::detail::skip_items<N>(p, end, text_key ? 1 : 2, false, s.frames.size(), err))
        continue;
    }
    // A declined field is retried from its key. Never replay earlier handlers.
    s.pos = static_cast<std::size_t>(key_start - base);
    s.frames.back().set_remaining(rem + 2);
    return false;
  }
  return cbor::detail::finish_map(s, static_cast<std::size_t>(p - base), rem);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class... Entries, class Fallback>
auto EntryInput<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s, Fallback& fallback,
                           std::size_t* prefix) const -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end() != TokenType::ObjectEnd) return false;
  if (s.frames.back().remaining() == std::numeric_limits<std::uint64_t>::max()) {
    (void)std::apply([&](auto&... entry) -> bool { return (fallback(entry) && ...); }, entries);
    return false;
  }
  // A short CBOR text key encodes its byte length in the first byte.
  // On a mismatch, leave the key untouched for the unordered decoder,
  // which also accepts longer encodings of the same length.
  if constexpr (sizeof...(Entries) > 1) {
    using First = std::tuple_element_t<0, std::tuple<Entries...>>;
    if constexpr (::hosq::detail::ConstKeyEntryT<First>) {
      constexpr auto key = First::key_literal.view();
      if constexpr (key.size() <= 23) {
        if (prefix && s.pos < s.input.size() &&
            static_cast<unsigned char>(s.input[s.pos]) != 0x60 + key.size()) {
          *prefix = 0;
          return false;
        }
      }
    }
  }
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* end = base + s.input.size();
  std::uint64_t rem = s.frames.back().remaining();
  const std::size_t depth = s.frames.size();
  std::size_t consumed = 0;
  auto read_next_declared_member = [&]<class Entry>(Entry& entry) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    using RawEntry = std::remove_cvref_t<Entry>;
    if constexpr (::hosq::detail::ConstKeyEntryT<RawEntry>) {
      const auto* cur = p;
      if (!cbor::detail::read_ordered_key<RawEntry::key_literal>(cur, end)) return false;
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
    rem = s.frames.back().remaining();
    p = base + s.pos;
  }
  return cbor::detail::finish_map(s, static_cast<std::size_t>(p - base), rem);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const
    -> Dom {
  auto& reader = const_cast<Reader&>(ctx.reader());
  auto& s = const_cast<typename Reader::state_type&>(ctx.reader_state());
  return capture(reader, s, max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto DecodeDom<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::capture(
    Reader& reader, typename Reader::state_type& s, std::size_t max_depth) -> Dom {
  if (s.failure) return {};

  using Keys =
      ::hosq::detail::CaptureKeys<cbor::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>;
  auto fallback = [&]() -> Dom {
    ::hosq::detail::DomData data;
    std::string scratch;
    if (!::hosq::detail::append_dom_value<Keys>(data, reader, s, 0, max_depth, scratch)) return {};
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  };

  const bool is_obj = s.token.type == TokenType::ObjectBegin;
  const bool is_arr = s.token.type == TokenType::ArrayBegin;
  if ((!is_obj && !is_arr) || s.frames.empty() || max_depth == 0) return fallback();

  constexpr auto indefinite = Reader::PackedCountedFrame::indefinite;
  const auto rem = s.frames.back().remaining();
  const auto root_count = is_obj && rem != indefinite ? rem >> 1 : rem;
  if (rem != indefinite && is_obj && (rem & 1u) != 0) return fallback();

  const std::size_t eff_max_depth =
      std::min(max_depth, N >= s.frames.size() ? N - s.frames.size() + 1 : std::size_t{0});
  if (eff_max_depth == 0) return fallback();

  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto* p = base + s.pos;
  const auto* const end = base + s.input.size();

  ::hosq::detail::DomData data;
  ::hosq::detail::prepare_dom_capture(data, s, true);
  const auto remaining = static_cast<std::size_t>(end - p);
  if (remaining >= 64 && !s.array_tag) {
    ::hosq::detail::reserve_binary_nodes(data, s.input.substr(s.pos), 4);
    if (data.wire.external.empty()) data.arena.reserve(remaining);
  }

  auto push_leaf = [&](DomKind kind, std::uint8_t aux, std::uint32_t count,
                       std::uint64_t payload) -> auto {
    const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
    data.nodes.push_back(::hosq::detail::DomNode::leaf(kind, aux, next, count, payload));
  };

  auto parse_text = [&](unsigned ai) -> bool {
    std::uint64_t len = 0;
    if (!cbor::detail::read_arg(p, end, ai, len)) return false;
    if (len > static_cast<std::uint64_t>(end - p) || len > std::numeric_limits<std::uint32_t>::max())
      return false;
    const std::string_view sv(::hosq::detail::char_data(p), static_cast<std::size_t>(len));
    if constexpr (CheckUtf8) {
      if (len && *p >= 0xe0) {
        if (!::hosq::detail::valid_map_text(sv)) return false;
      } else if (!::hosq::detail::valid_binary_owned_utf8(sv)) {
        return false;
      }
    }
    const auto off = ::hosq::detail::capture_slice(data, sv.data(), sv.size());
    p += len;
    push_leaf(DomKind::String, 0, static_cast<std::uint32_t>(len), off);
    return true;
  };

  auto parse_container = [&](auto&& self, bool obj, std::uint64_t count, std::size_t depth) -> bool {
    if (count != indefinite && count > std::numeric_limits<std::uint32_t>::max()) return false;
    const auto cidx = static_cast<std::uint32_t>(data.nodes.size());
    data.nodes.push_back({.kind = obj ? DomKind::Object : DomKind::Array});
    if (count == 0) {
      data.nodes[cidx].set_children(::hosq::detail::kDomNullIdx, ::hosq::detail::kDomNullIdx);
      data.nodes[cidx].next_sibling = cidx + 1;
      return true;
    }

    auto parse_val = [&]() -> bool {
      if (p >= end) return false;
      unsigned b = *p++;
      // Ordinary tags are transparent. A typed array tag must immediately
      // precede its byte string, even if another tag wrapped the array.
      while ((b >> 5) == 6) [[unlikely]] {
        std::uint64_t tag = 0;
        if (!cbor::detail::read_arg(p, end, b & 31u, tag) || p == end) return false;
        b = *p++;
        if (tag >= 64 && tag <= 87) {
          const auto id = static_cast<unsigned>(tag);
          const auto width = cbor::detail::array_width(id);
          std::uint64_t bytes = 0;
          if (depth + 1 >= eff_max_depth || id == 76 || width > 8 || (b >> 5) != 2 ||
              !cbor::detail::read_arg(p, end, b & 31u, bytes) || std::cmp_greater(bytes, end - p) ||
              bytes % width != 0)
            return false;
          return cbor::detail::append_typed_array(data, p, id, bytes / width);
        }
      }
      const unsigned major = b >> 5;
      const unsigned ai = b & 31u;
      switch (major) {
        case 0: {
          std::uint64_t arg = 0;
          if (!cbor::detail::read_arg(p, end, ai, arg)) return false;
          const auto kind =
              arg <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                  ? DomKind::Int64
                  : DomKind::Uint64;
          push_leaf(kind, 0, 0, arg);
          return true;
        }
        case 1: {
          std::uint64_t arg = 0;
          if (!cbor::detail::read_arg(p, end, ai, arg)) return false;
          if (arg > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return false;
          push_leaf(DomKind::Int64, 0, 0, ~arg);
          return true;
        }
        case 2: {
          std::uint64_t len = 0;
          if (!cbor::detail::read_arg(p, end, ai, len)) return false;
          if (len > static_cast<std::uint64_t>(end - p) ||
              len > std::numeric_limits<std::uint32_t>::max())
            return false;
          const auto off = ::hosq::detail::capture_slice(data, p, static_cast<std::size_t>(len));
          p += len;
          push_leaf(DomKind::Binary, 0, static_cast<std::uint32_t>(len), off);
          return true;
        }
        case 3:
          return parse_text(ai);
        case 4:
        case 5: {
          if (depth + 1 >= eff_max_depth) [[unlikely]]
            return false;
          std::uint64_t n = indefinite;
          if (ai != 31 && (!cbor::detail::read_arg(p, end, ai, n) || n == indefinite)) return false;
          return self(self, major == 5, n, depth + 1);
        }
        case 7: {
          if (ai == 20 || ai == 21) {
            push_leaf(DomKind::Bool, static_cast<std::uint8_t>(ai == 21), 0, 0);
            return true;
          }
          if (ai == 22 || ai == 23) {
            push_leaf(DomKind::Null, 0, 0, 0);
            return true;
          }
          --p;
          double d{};
          if (!cbor::detail::read_double_local(p, end, d)) return false;
          push_leaf(DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
          return true;
        }
        default:
          return false;
      }
    };

    std::uint32_t last = ::hosq::detail::kDomNullIdx;
    if (count == indefinite) [[unlikely]] {
      Keys keys;
      count = 0;
      while (p != end && *p != 0xff) {
        if (count == std::numeric_limits<std::uint32_t>::max()) return false;
        if (obj) {
          const auto key = static_cast<std::uint32_t>(data.nodes.size());
          if (!parse_val() || !keys.insert(data, key)) return false;
        }
        last = static_cast<std::uint32_t>(data.nodes.size());
        if (!parse_val()) return false;
        ++count;
      }
      if (p == end) return false;
      ++p;
    } else if (!obj) {
      auto i = ::hosq::detail::append_number_run<0xfb, 0x1a>(
          data.nodes, p, end, static_cast<std::uint32_t>(count),
          [](unsigned char b, std::int64_t& value) -> bool {
            // Major types zero and one with an inline argument.
            if (b >= 56 || (b & 31) >= 24) return false;
            value = b < 24 ? b : 31 - b;
            return true;
          },
          cbor::detail::read_int_local<std::int64_t>);
      if (i == count) last = static_cast<std::uint32_t>(data.nodes.size() - 1);
      if (count - i >= 4 && depth + 1 < eff_max_depth)
        i += ::hosq::detail::append_float_pairs<0x82, 0xfb>(
            data.nodes, p, end, static_cast<std::uint32_t>(count - i), last);
      for (; i < count; ++i) {
        last = static_cast<std::uint32_t>(data.nodes.size());
        if (!parse_val()) return false;
      }
    } else {
      constexpr auto& specs = cbor::detail::dom_scalar_tags;
      Keys keys;
      for (std::uint64_t i = 0; i < count; ++i) {
        const auto key = static_cast<std::uint32_t>(data.nodes.size());
        if (p >= end) return false;
        const auto len = static_cast<unsigned>(*p) - 0x60;
        if (::hosq::detail::short_ascii_key(p, end, len) && !data.wire.external.empty()) {
          const auto off = ::hosq::detail::capture_slice(data, p + 1, len);
          p += len + 1;
          if constexpr (!CheckKeys) {
            if (::hosq::detail::append_scalar_pair(data.nodes, p, end, specs, off, len, last))
              continue;
          }
          push_leaf(DomKind::String, 0, len, off);
        } else if ((*p >> 5) == 3) [[likely]] {
          const unsigned kb = *p++;
          if (!parse_text(kb & 31u)) return false;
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

    if (count) data.nodes[last].next_sibling = ::hosq::detail::kDomNullIdx;
    data.nodes[cidx].count = static_cast<std::uint32_t>(count);
    data.nodes[cidx].set_children(count ? cidx + 1 : ::hosq::detail::kDomNullIdx, last);
    data.nodes[cidx].next_sibling = static_cast<std::uint32_t>(data.nodes.size());
    return true;
  };

  if (s.array_tag) {
    if (!cbor::detail::append_typed_array(data, p, s.array_tag, root_count)) return fallback();
    s.array_tag = 0;
  } else if (!parse_container(parse_container, is_obj, root_count, 0)) {
    return fallback();
  }
  data.nodes[0].next_sibling = ::hosq::detail::kDomNullIdx;

  s.pos = static_cast<std::size_t>(p - base);
  s.frames.pop_back();
  const std::size_t stop = rem == indefinite ? 1 : 0;
  s.token = {s.pos - stop, stop, is_obj ? TokenType::ObjectEnd : TokenType::ArrayEnd, 0};
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext
