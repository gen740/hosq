#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <memory_resource>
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
#include "hosq/detail/conversion/temporal.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/conversion/wire_integer.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/frame_stack.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/format/bson/detail/array_index.hh"
#include "hosq/format/detail/binary_dom.hh"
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

namespace hosq::bson {

struct ReaderOptions {
  bool check_duplication = false;
  std::size_t max_depth = 64;
  FrameStorage frames = FrameStorage::dynamic;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace reader_impl {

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

  struct Frame {
    TokenType end{};
    bool key = true;
    std::uint8_t marker = 0;
    std::uint32_t index = 0;
    std::size_t limit{};

    static constexpr auto bounded(TokenType end, std::size_t limit) -> Frame {
      return {.end = end, .limit = limit};
    }
  };

  using Frames = ::hosq::detail::FrameStack<Frame, MaxDepth, Storage>;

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

  auto next_token_impl(state_type& s) const -> bool;
  template <Expect E>
    requires(E == Expect::next_element_or_end)
  HOSQ_ALWAYS_INLINE auto next_token_impl(state_type& s) const -> bool;

  auto read_semantic(const state_type& s, SemanticNumber& output) const -> bool;

  auto read_semantic(const state_type& s, bool& output) const -> bool;

  auto read_semantic(const state_type& s, std::nullptr_t&) const -> bool;

  auto read_string_source(const state_type& s, std::string_view& output) const -> bool;

  auto read_string(const state_type& s, std::string& output) const -> bool;

  auto read_bytes(const state_type& s, BytesValue& output) const -> bool;

  auto read_semantic(const state_type& s, InstantValue& output) const -> bool;

  auto read_semantic(const state_type& s, Decimal128Value& output) const -> bool;

  auto read_semantic(const state_type& s, ObjectIdValue& output) const -> bool;

  auto read_semantic(const state_type& s, BsonTimestampValue& output) const -> bool;

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;

  static auto need(state_type& s, std::size_t count, std::size_t limit) -> bool;

  static auto uint_bytes(state_type& s, unsigned n, bool little = false) -> std::uint64_t;

  static auto signed_bits(std::uint64_t bits, unsigned n) -> std::int64_t;

  static void scalar_token(state_type& s, std::size_t start, ::hosq::detail::NativeContext context);

  [[nodiscard]] auto semantic_payload(const state_type& s, unsigned marker, std::size_t width) const
      -> bool;

  static auto semantic_uint(const state_type& s, std::size_t offset, unsigned width)
      -> std::uint64_t;

  static auto cstring(state_type& s, std::size_t limit) -> bool;

  static auto length(state_type& s, std::size_t limit, std::uint64_t& n) -> bool;

  static auto document(state_type& s, bool array, std::size_t limit) -> bool;

  static auto value(state_type& s, unsigned m, std::size_t limit) -> bool;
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

}  // namespace hosq::bson

namespace hosq {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderTraits<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using direct_collect_reader = bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  static constexpr bool check_dom_keys = CheckKeys;
  static constexpr Format format = Format::bson;
  static constexpr bool is_binary_format = true;
};

namespace ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeNumber<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeBoolean<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeStringView<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  using State = typename Reader::state_type;

  static auto mapping_size_hint(const State& s) noexcept -> std::size_t {
    if (s.frames.empty() || s.frames.back().limit <= s.pos) return 0;
    const auto bytes = s.frames.back().limit - s.pos - 1;
    return bytes ? std::bit_ceil(std::min<std::size_t>(64, 1 + (bytes - 1) / 32)) : 0;
  }

  template <class T>
  static auto try_read_array(State& s, std::span<T> out) -> bool;

  static auto try_read_text_mapping(State& s,
                                    MappingValue<std::string_view, std::string_view>& entries)
      -> bool;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto try_decode_local(Value& value, unsigned marker, const char*& p,
                                                  const char* limit, std::size_t depth,
                                                  ::hosq::detail::DocumentStorage* storage) -> bool;

  template <bool SkipUnknown = true, class... Entries>
  auto decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                                 ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool;

  template <class... Entries, class Fallback>
  auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s,
                              Fallback& fallback, std::size_t* prefix = nullptr) const -> bool;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeDom<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(Context& ctx, std::size_t max_depth) const -> Dom;
};

}  // namespace ext

static_assert(ReaderConcept<bson::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderErrorAccess<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class State>
  static auto get(const bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                  const State& state) -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                     const State& state, ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::bson::reader_impl {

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

}  // namespace hosq::bson::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, class Context>
auto DecodeNumber<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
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
auto DecodeBoolean<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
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
auto DecodeStringView<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> std::string_view {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::string))
    return s.input.substr(s.token.offset, s.token.length);
  ::hosq::detail::report_reader_error(ctx.reader(), s,
                                      {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext

namespace hosq::bson::detail {

[[gnu::noinline]] inline auto match_long_array_index(const char*& p, const char* limit,
                                                     std::size_t index) noexcept -> bool {
  // Beyond the three-digit table, compare two decimal pairs without
  // allocating a larger table. Adding 100 preserves a leading zero.
  if (index < 10000) {
    if (limit - p < 5 || p[4] != '\0') return false;
    const auto& high = array_index::kTable[index / 100].text;
    const auto& low = array_index::kTable[100 + index % 100].text;
    if (std::memcmp(p, high.data(), 2) != 0 || std::memcmp(p + 2, low.data() + 1, 2) != 0)
      return false;
    p += 5;
    return true;
  }
  std::array<char, 32> digits{};
  const auto res = std::to_chars(digits.data(), digits.data() + digits.size() - 1, index);
  *res.ptr = '\0';
  const std::size_t n = static_cast<std::size_t>(res.ptr - digits.data()) + 1;
  if (std::cmp_less(limit - p, n) || std::memcmp(p, digits.data(), n) != 0) return false;
  p += n;
  return true;
}

inline auto match_array_index(const char*& p, const char* limit, std::size_t index) noexcept
    -> bool {
  if (index < array_index::kTable.size()) [[likely]] {
    const auto& e = array_index::kTable[index];
    const std::size_t n = static_cast<std::size_t>(e.len) + 1;
    if (std::cmp_less(limit - p, n) || std::memcmp(p, e.text.data(), n) != 0) return false;
    p += n;
    return true;
  }
  return match_long_array_index(p, limit, index);
}

inline auto load_le32(const char* p) noexcept -> std::uint32_t {
  if constexpr (std::endian::native == std::endian::little) {
    std::uint32_t v{};
    std::memcpy(&v, p, 4);
    return v;
  }
  return static_cast<std::uint32_t>(static_cast<unsigned char>(p[0])) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(p[1])) << 8) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(p[2])) << 16) |
         (static_cast<std::uint32_t>(static_cast<unsigned char>(p[3])) << 24);
}

inline auto load_le64(const char* p) noexcept -> std::uint64_t {
  if constexpr (std::endian::native == std::endian::little) {
    std::uint64_t v{};
    std::memcpy(&v, p, 8);
    return v;
  }
  return static_cast<std::uint64_t>(load_le32(p)) |
         (static_cast<std::uint64_t>(load_le32(p + 4)) << 32);
}

// A run of ten adjacent 64-bit numbers changes only the final decimal
// digit of its array index. Check tag, index and terminator together.
// Stop before an incomplete group and let the ordinary decoder resume.
inline auto append_number_groups(::hosq::detail::DomNodeVector& nodes, const char*& p,
                                 const char* limit) -> std::uint32_t {
  using ::hosq::detail::DomNode;
  if (p == limit) return 0;
  const auto marker = static_cast<unsigned char>(*p);
  if (marker != 0x01 && marker != 0x12) return 0;
  const auto kind = marker == 0x01 ? DomKind::Double : DomKind::Int64;
  std::uint32_t count = 0;
  // One tag, up to six digits and the NUL must fit a single word.
  while (count < 1'000'000) {
    std::array<char, 8> header{};
    header[0] = static_cast<char>(marker);
    const auto digits = std::to_chars(header.data() + 1, header.data() + 7, count);
    const auto len = static_cast<unsigned>(digits.ptr - header.data()) + 1;
    const std::size_t stride = len + 8;
    if (std::cmp_less(limit - p, 10 * stride) || nodes.capacity() - nodes.size() < 10) break;
    const auto mask = ~std::uint64_t{0} >> (8 * (8 - len));
    const auto first = load_le64(header.data());
    const auto step = std::uint64_t{1} << (8 * (len - 2));
    const auto base = static_cast<std::uint32_t>(nodes.size());
    for (unsigned i = 0; i < 10; ++i) {
      const auto* cur = p + i * stride;
      if ((load_le64(cur) & mask) != first + i * step) return count;
      nodes[base + i] = DomNode::leaf(kind, 0, base + i + 1, 0, load_le64(cur + len));
    }
    nodes.set_size_unchecked(base + 10);
    count += 10;
    p += 10 * stride;
  }
  return count;
}

// The local decoders work within the parent's payload, excluding its terminator.
// Return the nested terminator so callers can use the same convention at every depth.
HOSQ_ALWAYS_INLINE auto document_end(const char* p, const char* limit) noexcept -> const char* {
  if (limit - p < 5) return nullptr;
  const auto n = load_le32(p);
  if (n < 5 || n > 0x7fffffffU || std::cmp_less(limit - p, n) || p[n - 1] != '\0') return nullptr;
  return p + n - 1;
}

// Unlike a document, the string's length excludes the length word itself.
// It includes the final NUL and permits embedded NULs.
HOSQ_ALWAYS_INLINE auto read_string_span(const char*& p, const char* limit,
                                         std::string_view& out) noexcept -> bool {
  if (limit - p < 4) return false;
  const auto n = load_le32(p);
  const char* body = p + 4;
  if (!n || n > 0x7fffffffU || std::cmp_less(limit - body, n) || body[n - 1] != '\0') return false;
  out = {body, n - 1};
  p = body + n;
  return true;
}

inline auto read_indexed_string(const char*& p, const char* end, std::size_t index,
                                std::string_view& out) noexcept -> bool {
  if (p >= end || *p != 0x02) return false;
  ++p;
  return match_array_index(p, end, index) && read_string_span(p, end, out);
}

template <std::integral T>
HOSQ_ALWAYS_INLINE auto read_int_local(unsigned marker, const char*& p, const char* end,
                                       T& out) noexcept -> bool {
  std::int64_t value{};
  if (marker == 0x10 && end - p >= 4)
    value = std::bit_cast<std::int32_t>(load_le32(p));
  else if (marker == 0x12 && end - p >= 8)
    value = std::bit_cast<std::int64_t>(load_le64(p));
  else
    return false;
  if (!std::in_range<T>(value)) return false;
  out = static_cast<T>(value);
  p += marker == 0x10 ? 4 : 8;
  return true;
}

inline auto read_double_local(unsigned marker, const char*& p, const char* end, double& out) noexcept
    -> bool {
  if (marker != 0x01 || end - p < 8) return false;
  out = std::bit_cast<double>(load_le64(p));
  p += 8;
  return true;
}

// For a fixed-width numeric BSON array both the byte stride and the
// canonical index spelling are known in each decimal digit range.
template <class T, class Wire = T, class Prepare>
  requires(std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t> || std::same_as<T, double>)
inline auto read_fixed_number_array(const char* p, const char* end, Prepare prepare) -> bool {
  constexpr unsigned marker = std::same_as<T, double> ? 0x01U : sizeof(Wire) == 4 ? 0x10U : 0x12U;
  constexpr auto width = sizeof(Wire);
  const auto bytes = static_cast<std::size_t>(end - p);
  if (bytes == 0) return true;
  if (static_cast<unsigned char>(*p) != marker) return false;
  constexpr std::size_t first = 10 * (width + 3);
  constexpr std::size_t second = first + 90 * (width + 4);
  const std::size_t one = std::min(bytes, first) / (width + 3);
  const std::size_t two = bytes <= first ? 0 : (std::min(bytes, second) - first) / (width + 4);
  constexpr std::size_t third = second + 900 * (width + 5);
  const std::size_t three = bytes <= second ? 0 : (std::min(bytes, third) - second) / (width + 5);
  const std::size_t four = bytes <= third ? 0 : (bytes - third) / (width + 6);
  if (four > 9000 ||
      one * (width + 3) + two * (width + 4) + three * (width + 5) + four * (width + 6) != bytes)
    return false;

  auto out = prepare(one + two + three + four);
  const auto store = [&](std::size_t index, const char* v) -> bool {
    Wire value;
    if constexpr (sizeof(Wire) == 4)
      value = std::bit_cast<Wire>(load_le32(v));
    else
      value = std::bit_cast<Wire>(load_le64(v));
    if constexpr (!std::same_as<Wire, T>)
      if (!std::in_range<T>(value)) return false;
    out[index] = static_cast<T>(value);
    return true;
  };
  for (std::size_t i = 0; i < one; ++i, p += width + 3) {
    const auto header = marker | (static_cast<unsigned>('0' + i) << 8);
    if ((load_le32(p) & 0xffffffU) != header) return false;
    if (!store(i, p + 3)) return false;
  }
  for (std::size_t i = one; i < one + two; ++i, p += width + 4) {
    const auto header = marker | (load_le32(array_index::kTable[i].text.data()) << 8);
    if (load_le32(p) != header) return false;
    if (!store(i, p + 4)) return false;
  }
  for (std::size_t i = one + two; i < one + two + three; ++i, p += width + 5) {
    if ((load_le64(p) & 0xffffffffffULL) !=
        (static_cast<std::uint64_t>(marker) |
         (static_cast<std::uint64_t>(load_le32(array_index::kTable[i].text.data())) << 8)))
      return false;
    if (!store(i, p + 5)) return false;
  }
  // Four-digit indices start at 1000. The high decimal pair and marker
  // are constant for each group of 100. Preserve the terminating NUL check.
  for (std::size_t start = 1000; start < out.size(); start += 100) {
    const auto& high = array_index::kTable[start / 100].text;
    const auto prefix = static_cast<std::uint64_t>(marker) |
                        (static_cast<std::uint64_t>(load_le32(high.data()) & 0xffffu) << 8);
    const auto count = std::min<std::size_t>(100, out.size() - start);
    for (std::size_t j = 0; j < count; ++j, p += width + 6) {
      const auto& low = array_index::kTable[100 + j].text;
      const auto header = prefix | (static_cast<std::uint64_t>(load_le32(low.data()) >> 8) << 24);
      if ((load_le64(p) & 0xffffffffffffULL) != header) return false;
      if (!store(start + j, p + 6)) return false;
    }
  }
  return true;
}

// BSON supplies a byte length, not an element count. A small mixed-width
// array can be collected in local storage and copied to exact-sized output
// once, rather than making a series of growing vector allocations.
template <class Allocator>
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline auto read_small_int64_array(const char* p, const char* end,
                                   std::vector<std::int64_t, Allocator>& out) -> bool {
  constexpr auto capacity = std::size_t{48};
  // Each valid int32 element needs at least 7/8 bytes (through index 48).
  // A complete 49-element array cannot fit a smaller span.
  constexpr auto too_large = 10 * std::size_t{7} + (capacity + 1 - 10) * 8;
  if (std::cmp_greater_equal(end - p, too_large)) return false;
  std::array<std::int64_t, capacity> values{};
  std::size_t n = 0;
  while (p < end) {
    const auto marker = static_cast<unsigned char>(*p++);
    std::int64_t value{};
    if (!match_array_index(p, end, n) || !read_int_local(marker, p, end, value)) return false;
    values[n++] = value;
  }
  out.assign(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(n));
  return true;
}

// Small document views can copy an entire validated run without a temporary vector.
// With single-digit indices and one marker, every element has the same stride.
template <class T, class View>
inline auto read_short_number_view(const char* p, const char* end,
                                   ::hosq::detail::DocumentStorage& storage, View& out) -> bool {
  if (p == end) {
    out = {};
    return true;
  }
  const auto tag = static_cast<unsigned char>(*p);
  if constexpr (std::same_as<T, double>) {
    if (tag != 0x01) return false;
  } else if (tag != 0x10 && !(sizeof(T) == 8 && tag == 0x12)) {
    return false;
  }
  const auto width = tag == 0x10 ? 4u : 8u;
  const std::size_t stride = 3u + width;
  const auto bytes = static_cast<std::size_t>(end - p);
  if (bytes > 10 * stride || bytes % stride != 0) return false;
  const auto n = bytes / stride;
  // Only the validated prefix is copied.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<T, 10> local;
  for (std::size_t i = 0; i < n; ++i, p += stride) {
    if (static_cast<unsigned char>(p[0]) != tag || p[1] != static_cast<char>('0' + i) || p[2] != 0)
      return false;
    if constexpr (std::same_as<T, double>)
      local[i] = std::bit_cast<double>(load_le64(p + 3));
    else if (width == 4)
      local[i] = std::bit_cast<std::int32_t>(load_le32(p + 3));
    else if constexpr (sizeof(T) == 8)
      local[i] = std::bit_cast<std::int64_t>(load_le64(p + 3));
  }
  out = storage.copy<T>({local.data(), n});
  return true;
}

template <bool Floating, class T, class Allocator>
inline auto read_number_array(const char* p, const char* end, std::vector<T, Allocator>& out)
    -> bool {
  if constexpr ((Floating && std::same_as<T, double>) ||
                (!Floating && (std::same_as<T, std::int32_t> || std::same_as<T, std::int64_t>))) {
    if constexpr (std::same_as<Allocator, std::allocator<T>>) {
      if (read_fixed_number_array<T>(p, end, [&](std::size_t count) -> auto {
            out.resize(count);
            return std::span(out);
          }))
        return true;
      out.clear();
    }
    if constexpr (std::same_as<T, std::int64_t>)
      if (read_small_int64_array(p, end, out)) return true;
  }
  // Mixed wire widths still need the scalar range checks.
  while (p < end) {
    const auto marker = static_cast<unsigned char>(*p++);
    if (!match_array_index(p, end, out.size())) return false;
    T value{};
    if constexpr (Floating) {
      if constexpr (std::same_as<T, double>) {
        if (!read_double_local(marker, p, end, value)) return false;
      } else {
        return false;
      }
    } else if (!read_int_local(marker, p, end, value))
      return false;
    out.push_back(value);
  }
  return p == end;
}

template <bool CheckUtf8>
inline auto read_key_span(const char*& p, const char* end, std::string_view& key) noexcept -> bool {
  // The first flagged byte is either NUL or non-ASCII. A borrow from
  // subtracting one can only affect bytes after that first match.
  const auto* cur = p;
  if constexpr (std::endian::native == std::endian::little) {
    for (unsigned i = 0; i < 2 && end - cur >= 8; ++i) {
      const auto word = load_le64(cur);
      const auto flags = ((word - 0x0101010101010101ULL) | word) & 0x8080808080808080ULL;
      if (flags) {
        cur += std::countr_zero(flags) / 8;
        if (*cur != '\0') break;
        key = {p, static_cast<std::size_t>(cur - p)};
        p = cur + 1;
        return true;
      }
      cur += 8;
    }
  }
  const auto* nul =
      static_cast<const char*>(std::memchr(cur, 0, static_cast<std::size_t>(end - cur)));
  if (!nul) return false;
  if constexpr (CheckUtf8) {
    const std::string_view tail{cur, static_cast<std::size_t>(nul - cur)};
    if (!::hosq::detail::valid_binary_owned_utf8(tail)) return false;
  }
  key = {p, static_cast<std::size_t>(nul - p)};
  p = nul + 1;
  return true;
}

template <bool CheckKey>
inline auto read_string_pair(const char*& p, const char* end, std::string_view& key,
                             std::string_view& text) noexcept -> bool {
  if (p >= end || *p != 0x02) return false;
  ++p;
  return read_key_span<CheckKey>(p, end, key) && read_string_span(p, end, text);
}

template <bool CheckUtf8, class Storage>
inline auto read_string_mapping(const char* p, const char* end, Storage& entries) -> bool {
  const auto bytes = static_cast<std::size_t>(end - p);
  while (p < end) {
    std::string_view key, text;
    // The owning path checks the key while copying it below.
    if (!read_string_pair<false>(p, end, key, text)) return false;
    // Reserve only once we have seen a complete element and more remain.
    if (entries.empty() && p < end)
      entries.reserve(std::bit_ceil(std::min<std::size_t>(64, (bytes + 31) / 32)));
    auto& item = entries.emplace_back();
    if (!::hosq::detail::read_new_binary_owned_string<CheckUtf8>(item.first, key) ||
        !::hosq::detail::read_new_binary_owned_string<CheckUtf8>(item.second, text))
      return false;
  }
  return true;
}

template <bool CheckUtf8>
inline auto skip_scalar_local(unsigned marker, const char*& p, const char* limit) noexcept -> bool {
  switch (marker) {
    case 0x01:
    case 0x09:
    case 0x11:
    case 0x12:
      if (limit - p < 8) return false;
      p += 8;
      return true;
    case 0x10:
      if (limit - p < 4) return false;
      p += 4;
      return true;
    case 0x08:
      if (limit - p < 1 || static_cast<unsigned char>(*p) > 1) return false;
      ++p;
      return true;
    case 0x0a:
    case 0x06:
    case 0x7f:
    case 0xff:
      return true;
    case 0x07:
      if (limit - p < 12) return false;
      p += 12;
      return true;
    case 0x13:
      if (limit - p < 16) return false;
      p += 16;
      return true;
    case 0x02:
    case 0x0d:
    case 0x0e: {
      std::string_view text;
      const char* cur = p;
      if (!read_string_span(cur, limit, text) ||
          (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(text) != text.size()))
        return false;
      p = cur;
      return true;
    }
    default:
      return false;
  }
}

template <class State>
inline auto finish_object(State& s, const char* p, const char* limit) -> bool {
  s.pos = static_cast<std::size_t>(p - s.input.data());
  if (p != limit || *p != '\0') return false;
  s.frames.pop_back();
  s.token = {s.pos, 1, TokenType::ObjectEnd, 0};
  ++s.pos;
  return true;
}

template <class State>
[[gnu::noinline]] inline auto append_dom_extended(::hosq::detail::DomData& data, const State& s,
                                                  unsigned marker, const char*& p, const char* limit)
    -> bool {
  switch (marker) {
    case 0x07:  // ObjectId and Decimal128 preserve their wire bytes.
    case 0x13: {
      const bool id = marker == 0x07;
      const auto width = id ? 12u : 16u;
      if (std::cmp_less(limit - p, width)) return false;
      const auto off = ::hosq::detail::capture_slice(data, p, width);
      ::hosq::detail::push_dom_leaf(data, id ? DomKind::ObjectId : DomKind::Decimal128, 0, width,
                                    off);
      p += width;
      return true;
    }
    case 0x09: {  // UTC datetime
      if (limit - p < 8) return false;
      const auto ms = std::bit_cast<std::int64_t>(load_le64(p));
      ::hosq::detail::capture_binary_pod(data, s, DomKind::Instant,
                                         ::hosq::detail::instant_from_milliseconds(ms));
      p += 8;
      return true;
    }
    case 0x11: {  // Timestamp stores the increment first.
      if (limit - p < 8) return false;
      const BsonTimestampValue value{.seconds = load_le32(p + 4), .increment = load_le32(p)};
      ::hosq::detail::capture_binary_pod(data, s, DomKind::BsonTimestamp, value);
      p += 8;
      return true;
    }
    default:
      return false;
  }
}

}  // namespace hosq::bson::detail

namespace hosq::bson::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
template <Expect E>
  requires(E == Expect::next_element_or_end)
HOSQ_ALWAYS_INLINE auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(
    state_type& s) const -> bool {
  // Match the canonical array key and document header before consuming
  // anything. The general reader reports all errors at its usual positions.
  if (!s.failure && !s.frames.empty() && s.frames.size() < MaxDepth) {
    auto& parent = s.frames.back();
    if (parent.end == TokenType::ArrayEnd && parent.key && s.pos < parent.limit - 1 &&
        s.input[s.pos] == 0x03) {
      const auto* base = s.input.data();
      const auto* limit = base + parent.limit - 1;
      const char* p = base + s.pos + 1;
      if (detail::match_array_index(p, limit, parent.index) && limit - p >= 5) {
        const auto len = detail::load_le32(p);
        if (len >= 5 && len <= 0x7fffffff && std::cmp_less_equal(len, limit - p)) {
          ++parent.index;
          parent.marker = 3;
          s.scalar = {};
          s.scalar_marker = 3;
          s.binary_subtype = 0;
          const auto start = static_cast<std::size_t>(p - base);
          s.pos = start + 4;
          s.frames.push_back(Frame::bounded(TokenType::ObjectEnd, start + len));
          s.token = {start, 4, TokenType::ObjectBegin, 0};
          return true;
        }
      }
    }
  }
  return next_token_impl(s);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(state_type& s) const
    -> bool {
  if (s.failure) return false;
  if (!s.started) {
    s.started = true;
    return document(s, false, s.input.size());
  }
  if (s.frames.empty()) {
    if (s.pos != s.input.size())
      return fail(s, ErrorCode::trailing_data, "data after BSON document");
    s.token = {s.pos, 0, TokenType::End, 0};
    return true;
  }
  auto& f = s.frames.back();
  if (!f.key) {
    f.key = true;
    return value(s, f.marker, f.limit - 1);
  }
  if (!need(s, 1, f.limit)) return false;
  if (s.pos == f.limit - 1) {
    if (s.input[s.pos++] != '\0')
      return fail(s, ErrorCode::invalid_length, "missing BSON document terminator");
    const auto end = f.end;
    s.frames.pop_back();
    s.token = {s.pos - 1, 1, end, 0};
    return true;
  }
  const auto marker = static_cast<unsigned char>(s.input[s.pos++]);
  if (marker == 0) return fail(s, ErrorCode::invalid_length, "early BSON terminator");
  const auto start = s.pos;
  if (!cstring(s, f.limit - 1)) return false;
  f.marker = marker;
  if (f.end == TokenType::ObjectEnd) {
    f.key = false;
    s.token = {start, s.pos - start - 1, TokenType::Scalar,
               static_cast<std::uint8_t>(::hosq::detail::NativeContext::string)};
    s.scalar = {};
    s.scalar_marker = 0;
    return true;
  }
  std::array<char, 32> digits{};
  const auto result = std::to_chars(digits.data(), digits.data() + digits.size(), f.index++);
  if (s.input.substr(start, s.pos - start - 1) !=
      std::string_view(digits.data(), static_cast<std::size_t>(result.ptr - digits.data())))
    return fail(s, ErrorCode::invalid_token, "BSON array keys must be sequential indices");
  return value(s, marker, f.limit - 1);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, InstantValue& output) const -> bool {
  output = {};
  if (!semantic_payload(s, 0x09, 8)) return false;
  output =
      ::hosq::detail::instant_from_milliseconds(std::bit_cast<std::int64_t>(semantic_uint(s, 0, 8)));
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, Decimal128Value& output) const -> bool {
  output = {};
  if (!semantic_payload(s, 0x13, output.bytes.size())) return false;
  for (std::size_t i = 0; i < output.bytes.size(); ++i)
    output.bytes[i] =
        static_cast<std::byte>(static_cast<unsigned char>(s.input[s.token.offset + i]));
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, ObjectIdValue& output) const -> bool {
  output = {};
  if (!semantic_payload(s, 0x07, output.bytes.size())) return false;
  for (std::size_t i = 0; i < output.bytes.size(); ++i)
    output.bytes[i] =
        static_cast<std::byte>(static_cast<unsigned char>(s.input[s.token.offset + i]));
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::read_semantic(
    const state_type& s, BsonTimestampValue& output) const -> bool {
  output = {};
  if (!semantic_payload(s, 0x11, 8)) return false;
  output.increment = static_cast<std::uint32_t>(semantic_uint(s, 0, 4));
  output.seconds = static_cast<std::uint32_t>(semantic_uint(s, 4, 4));
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::semantic_payload(
    const state_type& s, unsigned marker, std::size_t width) const -> bool {
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(::hosq::detail::NativeContext::extension) ||
      s.scalar_marker != marker) {
    ::hosq::detail::report_reader_error(
        *this, s,
        {ErrorCode::type_mismatch, s.token.offset, "expected matching BSON semantic type"});
    return false;
  }
  if (s.token.length != width) {
    ::hosq::detail::report_reader_error(
        *this, s,
        {ErrorCode::invalid_length, s.token.offset, "invalid BSON semantic payload length"});
    return false;
  }
  if (s.token.offset > s.input.size() || width > s.input.size() - s.token.offset) {
    ::hosq::detail::report_reader_error(
        *this, s, {ErrorCode::unexpected_eof, s.token.offset, "truncated BSON semantic payload"});
    return false;
  }
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::semantic_uint(const state_type& s,
                                                                           std::size_t offset,
                                                                           unsigned width)
    -> std::uint64_t {
  std::uint64_t result = 0;
  for (unsigned i = 0; i < width; ++i)
    result |=
        static_cast<std::uint64_t>(static_cast<unsigned char>(s.input[s.token.offset + offset + i]))
        << (8 * i);
  return result;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::cstring(state_type& s,
                                                                     std::size_t limit) -> bool {
  const auto start = s.pos;
  if (start >= limit) return fail(s, ErrorCode::unexpected_eof, "unterminated BSON cstring");
  const auto* nul =
      static_cast<const char*>(std::memchr(s.input.data() + start, '\0', limit - start));
  if (!nul) return fail(s, ErrorCode::unexpected_eof, "unterminated BSON cstring");
  const auto len = static_cast<std::size_t>(nul - (s.input.data() + start));
  s.pos = start + len + 1;
  const auto text = s.input.substr(start, len);
  if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(text) != text.size())
    return fail(s, ErrorCode::invalid_utf8, "invalid BSON cstring UTF-8");
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::length(state_type& s, std::size_t limit,
                                                                    std::uint64_t& n) -> bool {
  if (!need(s, 4, limit)) return false;
  n = uint_bytes(s, 4, true);
  if (n > 0x7fffffff) return fail(s, ErrorCode::invalid_length, "negative BSON length");
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::document(state_type& s, bool array,
                                                                      std::size_t limit) -> bool {
  const auto start = s.pos;
  std::uint64_t n = 0;
  if (!length(s, limit, n)) return false;
  if (n < 5) return fail(s, ErrorCode::invalid_length, "BSON document shorter than five bytes");
  if (!need(s, static_cast<std::size_t>(n - 4), limit)) return false;
  if (s.frames.size() >= MaxDepth)
    return fail(s, ErrorCode::depth_limit_exceeded, "BSON container depth");
  s.frames.push_back(Frame::bounded(array ? TokenType::ArrayEnd : TokenType::ObjectEnd,
                                    start + static_cast<std::size_t>(n)));
  s.token = {start, 4, array ? TokenType::ArrayBegin : TokenType::ObjectBegin, 0};
  return true;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::value(state_type& s, unsigned m,
                                                                   std::size_t limit) -> bool {
  using C = ::hosq::detail::NativeContext;
  s.scalar = {};
  s.binary_subtype = 0;
  s.scalar_marker = static_cast<std::uint8_t>(m);
  const auto start = s.pos;
  auto bytes = [&](std::size_t n, C context) -> auto {
    if (!need(s, n, limit)) return false;
    s.pos += n;
    scalar_token(s, start, context);
    return true;
  };
  auto string = [&](C context) -> auto {
    std::uint64_t n = 0;
    if (!length(s, limit, n)) return false;
    if (n == 0) return fail(s, ErrorCode::invalid_length, "zero BSON string length");
    if (!need(s, static_cast<std::size_t>(n), limit)) return false;
    const auto offset = s.pos;
    s.pos += static_cast<std::size_t>(n);
    if (s.input[s.pos - 1] != '\0')
      return fail(s, ErrorCode::invalid_token, "missing BSON string terminator");
    const auto text = s.input.substr(offset, static_cast<std::size_t>(n - 1));
    if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(text) != text.size())
      return fail(s, ErrorCode::invalid_utf8, "invalid BSON string UTF-8");
    s.token = {offset, static_cast<std::size_t>(n - 1), TokenType::Scalar,
               static_cast<std::uint8_t>(context)};
    return true;
  };
  switch (m) {
    case 0x01: {
      if (!need(s, 8, limit)) return false;
      s.scalar = std::bit_cast<double>(uint_bytes(s, 8, true));
      scalar_token(s, start, C::number);
      return true;
    }
    case 0x02:
      return string(C::string);
    case 0x03:
      return document(s, false, limit);
    case 0x04:
      return document(s, true, limit);
    case 0x05: {
      std::uint64_t n = 0;
      if (!length(s, limit, n) || !need(s, 1, limit)) return false;
      const unsigned subtype = static_cast<unsigned char>(s.input[s.pos++]);
      if (subtype > 9 && subtype < 128)
        return fail(s, ErrorCode::invalid_type_marker, "reserved BSON binary subtype");
      if (!need(s, static_cast<std::size_t>(n), limit)) return false;
      if (subtype == 2) {
        if (n < 4) return fail(s, ErrorCode::invalid_length, "short old BSON binary");
        const auto old = uint_bytes(s, 4, true);
        if (old != n - 4)
          return fail(s, ErrorCode::invalid_length, "old BSON binary length mismatch");
        n -= 4;
      }
      const auto offset = s.pos;
      s.pos += static_cast<std::size_t>(n);
      s.binary_subtype = static_cast<std::uint8_t>(subtype);
      scalar_token(s, offset, C::binary);
      return true;
    }
    case 0x08:
      if (!need(s, 1, limit)) return false;
      if (static_cast<unsigned char>(s.input[s.pos]) > 1)
        return fail(s, ErrorCode::invalid_token, "invalid BSON boolean");
      s.scalar = s.input[s.pos++] != 0;
      scalar_token(s, start, C::boolean);
      return true;
    case 0x10:
    case 0x12: {
      const unsigned n = m == 0x10 ? 4 : 8;
      if (!need(s, n, limit)) return false;
      s.scalar = signed_bits(uint_bytes(s, n, true), n);
      scalar_token(s, start, C::number);
      return true;
    }
    case 0x0a:
      return bytes(0, C::null);
    case 0x06:
    case 0x7f:
    case 0xff:
      return bytes(0, C::extension);
    case 0x07:
      return bytes(12, C::extension);
    case 0x09:
    case 0x11:
      return bytes(8, C::extension);
    case 0x13:
      return bytes(16, C::extension);
    case 0x0b: {
      if (!cstring(s, limit)) return false;
      const auto options = s.pos;
      if (!cstring(s, limit)) return false;
      char previous = 0;
      for (char option : s.input.substr(options, s.pos - options - 1)) {
        if (std::string_view("imsux").find(option) == std::string_view::npos || option < previous)
          return fail(s, ErrorCode::invalid_token, "invalid or unsorted BSON regex options");
        previous = option;
      }
      scalar_token(s, start, C::extension);
      return true;
    }
    case 0x0c:
      if (!string(C::extension) || !need(s, 12, limit)) return false;
      s.pos += 12;
      scalar_token(s, start, C::extension);
      return true;
    case 0x0d:
    case 0x0e:
      return string(C::extension);
    case 0x0f: {
      std::uint64_t total = 0;
      if (!length(s, limit, total)) return false;
      if (total < 14)
        return fail(s, ErrorCode::invalid_length,
                    "BSON code-with-scope shorter than fourteen bytes");
      if (!need(s, static_cast<std::size_t>(total - 4), limit)) return false;
      const auto end = start + static_cast<std::size_t>(total);
      std::uint64_t code_length = 0;
      if (!length(s, end, code_length)) return false;
      if (code_length == 0)
        return fail(s, ErrorCode::invalid_length, "zero BSON code string length");
      if (!need(s, static_cast<std::size_t>(code_length), end)) return false;
      const auto text = s.input.substr(s.pos, static_cast<std::size_t>(code_length - 1));
      s.pos += static_cast<std::size_t>(code_length);
      if (s.input[s.pos - 1] != '\0')
        return fail(s, ErrorCode::invalid_token, "missing BSON code terminator");
      if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(text) != text.size())
        return fail(s, ErrorCode::invalid_utf8, "invalid BSON code UTF-8");
      // Validate the scope with the same traversal and enclosing depth limit.
      // It remains an opaque scalar to application schemas and decode::skip.
      state_type scope;
      scope.input = s.input;
      scope.pos = s.pos;
      scope.started = true;
      scope.frames = s.frames;
      const auto enclosing_depth = scope.frames.size();
      if (!document(scope, false, end)) {
        s.pos = scope.pos;
        return fail(s, scope.failure.code, scope.failure.detail);
      }
      while (scope.frames.size() > enclosing_depth) {
        if (!Reader{}.next_token_impl(scope)) {
          s.pos = scope.pos;
          return fail(s, scope.failure.code, scope.failure.detail);
        }
      }
      s.pos = scope.pos;
      if (s.pos != end)
        return fail(s, ErrorCode::invalid_length, "BSON code-with-scope size mismatch");
      scalar_token(s, start, C::extension);
      return true;
    }
    default:
      return fail(s, ErrorCode::invalid_type_marker, "unknown BSON element marker");
  }
}

}  // namespace hosq::bson::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T>
auto EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_read_array(
    State& s, std::span<T> out) -> bool {
  if (s.frames.empty()) return false;
  const auto& frame = s.frames.back();
  if (frame.end != TokenType::ArrayEnd || frame.index || s.pos >= frame.limit) return false;
  const auto* p = s.input.data() + s.pos;
  const auto* end = s.input.data() + frame.limit - 1;
  if (*end != '\0') return false;
  if constexpr (std::same_as<T, std::string_view>) {
    if (!s.document_storage) return false;
    const auto input = s.document_storage->input();
    if (input.data() != s.input.data() || input.size() < s.input.size()) return false;
  }
  // A size hint can be approximate. Validate each decimal index and
  // consume the terminator only after the complete payload matches.
  unsigned marker = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (p == end) return false;
    marker = static_cast<unsigned char>(*p++);
    if (!bson::detail::match_array_index(p, end, i)) return false;
    if constexpr (std::same_as<T, std::string_view>) {
      if (marker != 0x02 || !bson::detail::read_string_span(p, end, out[i]) ||
          (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(out[i])))
        return false;
      if (out[i].empty()) out[i] = {};
    } else if constexpr (std::same_as<T, double>) {
      if (!bson::detail::read_double_local(marker, p, end, out[i])) return false;
    } else if constexpr (std::integral<T>) {
      if (!bson::detail::read_int_local(marker, p, end, out[i])) return false;
    } else {
      return false;
    }
  }
  if (p != end) return false;
  s.scalar_marker = static_cast<std::uint8_t>(marker);
  s.pos = frame.limit;
  s.frames.pop_back();
  s.token = {s.pos - 1, 1, TokenType::ArrayEnd, 0};
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    try_read_text_mapping(State& s, MappingValue<std::string_view, std::string_view>& entries)
        -> bool {
  if (!s.document_storage || s.frames.empty()) return false;
  const auto input = s.document_storage->input();
  if (input.data() != s.input.data() || input.size() < s.input.size()) return false;
  const auto& frame = s.frames.back();
  if (frame.end != TokenType::ObjectEnd || !frame.key || s.pos >= frame.limit) return false;
  const char* p = s.input.data() + s.pos;
  const char* end = s.input.data() + frame.limit - 1;
  if (*end != '\0') return false;

  // Keep the cursor at ObjectBegin until every pair is valid. BSON strings
  // need no unescaping, so each key and value needs only one UTF-8 check.
  while (p < end) {
    std::string_view key, text;
    if (!bson::detail::read_string_pair<CheckUtf8>(p, end, key, text) ||
        (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(text)))
      return false;
    // Match DocumentStorage::save for empty views.
    entries.emplace_back(key.empty() ? std::string_view{} : key,
                         text.empty() ? std::string_view{} : text);
  }
  if (!entries.empty()) s.scalar_marker = 0x02;
  return bson::detail::finish_object(s, p, end);
}

// BSON has a byte length, not an element count. Skip fixed-width numbers and
// embedded documents to reserve once. The decoder still validates every
// element, including the index and the closing NUL.
template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
struct DecodeArraySizeHint<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
                           Element> {
  auto operator()(const typename bson::reader_impl::Reader<N, StorageMode, CheckKeys,
                                                           CheckUtf8>::state_type& s) const
      -> std::size_t {
    if (s.failure || s.frames.empty() || s.token.type != TokenType::ArrayBegin ||
        s.frames.back().end != TokenType::ArrayEnd || s.pos >= s.frames.back().limit)
      return 0;
    const auto* p = s.input.data() + s.pos;
    const auto* limit = s.input.data() + s.frames.back().limit - 1;
    // A short double array has one marker, a digit, a NUL and eight
    // payload bytes per item. The decoder still checks every header.
    if constexpr (std::same_as<Element, double>) {
      const auto bytes = static_cast<std::size_t>(limit - p);
      if (bytes <= 110 && bytes % 11 == 0) return bytes / 11;
    }
    std::size_t n = 0;
    while (p < limit) {
      const auto marker = static_cast<unsigned char>(*p++);
      if (!bson::detail::match_array_index(p, limit, n)) return 0;
      std::size_t len{};
      if (marker == 2) {
        if (limit - p < 4) return 0;
        len = bson::detail::load_le32(p);
        if (!len || std::cmp_greater(len, limit - p - 4)) return 0;
        len += 4;
      } else if (marker == 3 || marker == 4) {
        if (limit - p < 5) return 0;
        len = bson::detail::load_le32(p);
        if (len < 5) return 0;
      } else if (marker == 0x01 || marker == 0x12) {
        len = 8;
      } else if (marker == 0x10) {
        len = 4;
      } else {
        return 0;
      }
      if (std::cmp_greater(len, limit - p)) return 0;
      p += len;
      if (++n >= (std::size_t{4} * 1024 * 1024) / sizeof(Element)) return 0;
    }
    return n;
  }
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_decode_local(
    Value& value, unsigned marker, const char*& p, const char* limit, std::size_t depth,
    ::hosq::detail::DocumentStorage* storage) -> bool {
  using Dec = typename Value::decoder_type;
  using Storage = typename Value::storage_type;
  using Document = ::hosq::detail::DocumentArray<Dec>;
  using Numbers = ::hosq::detail::TypedNumArrayPipelineInfo<Dec>;
  using Strings = ::hosq::detail::BinaryStringArray<Dec>;
  using OwnedText = ::hosq::detail::BinaryOwnedStringPipeline<Dec>;
  constexpr bool mapping = !CheckKeys && ::hosq::detail::binary_string_mapping<Dec>;
  if constexpr (::hosq::detail::document_text<Dec> || OwnedText::value ||
                ::hosq::detail::BinaryStringViewPipeline<Dec>) {
    if constexpr (::hosq::detail::document_text<Dec>)
      if (!storage) return false;
    std::string_view sv;
    const auto* cur = p;
    if (marker != 0x02 || !bson::detail::read_string_span(cur, limit, sv)) return false;
    if constexpr (OwnedText::value) {
      if constexpr (OwnedText::is_once) {
        if (!::hosq::detail::read_new_binary_owned_string<CheckUtf8>(value.value(), sv))
          return false;
      } else {
        if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(sv) != sv.size()) return false;
        value.value().assign(sv.data(), sv.size());
      }
    } else {
      if constexpr (::hosq::detail::document_text<Dec>) {
        if (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)) return false;
      } else if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(sv) != sv.size()) {
        return false;
      }
      value.value() = sv;
    }
    p = cur;
    return true;
  } else if constexpr (mapping || Document::text || Document::value || Strings::value ||
                       Numbers::value) {
    if constexpr (Document::text || Document::value)
      if (!storage) return false;
    if (marker != (mapping ? 0x03u : 0x04u) || depth >= N) return false;
    const auto* end = bson::detail::document_end(p, limit);
    if (!end) return false;
    // Validate the complete container before publishing the field or moving the cursor.
    const auto* cur = p + 4;
    if constexpr (mapping) {
      Storage entries;
      if (!bson::detail::read_string_mapping<CheckUtf8>(cur, end, entries)) return false;
      value.value() = std::move(entries);
    } else if constexpr (Document::text) {
      std::array<std::string_view, 16> text;
      std::size_t used = 0;
      while (cur < end) {
        if (used == text.size() || !bson::detail::read_indexed_string(cur, end, used, text[used]) ||
            (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(text[used])))
          return false;
        ++used;
      }
      auto* dest = used ? storage->slots<std::string_view>(used) : nullptr;
      if (used) std::uninitialized_copy_n(text.data(), used, dest);
      value.value() = Storage(dest, used);
    } else if constexpr (Strings::value) {
      std::vector<std::string> strings;
      while (cur < end) {
        std::string_view item;
        if (!bson::detail::read_indexed_string(cur, end, strings.size(), item) ||
            !::hosq::detail::read_new_binary_owned_string<CheckUtf8>(strings.emplace_back(), item))
          return false;
      }
      value.value() = std::move(strings);
    } else {
      using Info = std::conditional_t<Document::value, Document, Numbers>;
      using T = typename Info::elem_type;
      if constexpr (Document::value && (std::same_as<T, double> || std::same_as<T, std::int64_t> ||
                                        std::same_as<T, std::int32_t>)) {
        if (bson::detail::read_short_number_view<T>(cur, end, *storage, value.value())) {
          p = end + 1;
          return true;
        }
        // The length and marker select a candidate fixed-width range. Do
        // not publish it until every array index and marker has matched.
        std::span<T> slots;
        auto prepare = [&](std::size_t count) -> auto {
          slots = {storage->slots<T>(count), count};
          std::uninitialized_default_construct_n(slots.data(), count);
          return slots;
        };
        // A writer may use the 64-bit marker for every integer. Check
        // narrowing on every element before publishing the array.
        auto read = [&]() -> bool {
          if constexpr (std::same_as<T, std::int32_t>)
            if (cur < end && static_cast<unsigned char>(*cur) == 0x12)
              return bson::detail::read_fixed_number_array<T, std::int64_t>(cur, end, prepare);
          return bson::detail::read_fixed_number_array<T>(cur, end, prepare);
        };
        if (read()) {
          value.value() = slots;
          p = end + 1;
          return true;
        }
      }
      auto vec = [&]() -> auto {
        if constexpr (Document::value)
          return std::pmr::vector<T>(storage->resource());
        else
          return std::vector<T>{};
      }();
      if (!bson::detail::read_number_array<Info::floating>(cur, end, vec)) return false;
      if constexpr (Document::value)
        value.value() = storage->keep(std::move(vec));
      else
        value.value() = std::move(vec);
    }
    p = end + 1;
    return true;
  }

  if constexpr (::hosq::detail::BinaryIntegerPipeline<Dec, Storage>) {
    Storage v{};
    if (!bson::detail::read_int_local(marker, p, limit, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryDoublePipeline<Dec, Storage>) {
    double v{};
    if (!bson::detail::read_double_local(marker, p, limit, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryBooleanPipeline<Dec>) {
    if (marker != 0x08 || limit - p < 1 || static_cast<unsigned char>(*p) > 1) return false;
    value.value() = (*p++ != 0);
    return true;
  } else if constexpr (::hosq::detail::BinaryNullPipeline<Dec>) {
    if (marker != 0x0a) return false;
    value.value() = nullptr;
    return true;
  }
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
auto EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                              ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end != TokenType::ObjectEnd ||
      !s.frames.back().key)
    return false;
  const char* base = s.input.data();
  const char* p = base + s.pos;
  const char* limit = base + s.frames.back().limit - 1;
  unsigned marker = 0;
  bool ok = true;

  auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
    return std::tuple{meta::make_handler<std::remove_cvref_t<Entries>::key_literal>([&]() -> void {
      if (seen[I]) {
        ok = false;
        return;
      }
      auto& item = std::get<I>(entries);
      auto& val = ::hosq::detail::EntryAccess::value_elem(item);
      using Value = std::remove_cvref_t<decltype(val)>;
      using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
      if constexpr (std::is_void_v<decltype(val.decode(std::declval<Ctx&>()))>) {
        const char* saved = p;
        if (try_decode_local(val, marker, p, limit, s.frames.size(), s.document_storage)) {
          seen.set(I);
          return;
        }
        p = saved;
        s.pos = static_cast<std::size_t>(p - base);
        s.frames.back().marker = static_cast<std::uint8_t>(marker);
        s.frames.back().key = false;
        if (!reader.next_token(s)) {
          ok = false;
          return;
        }
        if constexpr (std::is_void_v<typename Value::storage_type>) {
          Ctx ctx{reader, s};
          val.decode(ctx);
        } else {
          Ctx ctx{val.value(), reader, s};
          val.decode(ctx);
        }
        if (s.failure) {
          ok = false;
          return;
        }
        p = base + s.pos;
        seen.set(I);
        return;
      }
      ok = false;
    })...};
  }(std::index_sequence_for<Entries...>{});

  auto commit_key = [&](std::size_t len) noexcept -> auto { p += len + 1; };

  while (p < limit) {
    const auto* elem_start = p;
    marker = static_cast<unsigned char>(*p++);
    if (marker != 0) {
      if (meta::match_terminated<'\0'>(std::string_view(p, static_cast<std::size_t>(limit - p)),
                                       handlers, commit_key)) {
        if (ok) continue;
        if (s.failure) return false;
        s.frames.back().key = true;
      } else if constexpr (SkipUnknown) {
        std::string_view key;
        if (bson::detail::read_key_span<CheckUtf8>(p, limit, key) &&
            bson::detail::skip_scalar_local<CheckUtf8>(marker, p, limit))
          continue;
      }
    }
    // Retry the entire element, including its marker, for precise diagnostics.
    s.pos = static_cast<std::size_t>(elem_start - base);
    return false;
  }
  return bson::detail::finish_object(s, p, limit);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class... Entries, class Fallback>
auto EntryInput<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s, Fallback& fallback,
                           std::size_t* prefix) const -> bool {
  if (s.failure || s.frames.empty() || s.frames.back().end != TokenType::ObjectEnd ||
      !s.frames.back().key)
    return false;
  const char* base = s.input.data();
  const char* p = base + s.pos;
  const char* limit = base + s.frames.back().limit - 1;
  const std::size_t depth = s.frames.size();
  bool ok = true;

  auto step_entry = [&]<class Entry>(Entry& entry) -> bool {
    using RawEntry = std::remove_cvref_t<Entry>;
    if constexpr (::hosq::detail::ConstKeyEntryT<RawEntry>) {
      constexpr auto key = RawEntry::key_literal.view();
      if constexpr (::hosq::detail::invalid_utf8_offset(key) == key.size()) {
        constexpr std::size_t key_zlen = key.size() + 1;
        if (p < limit) {
          const char* elem_start = p;
          const unsigned marker = static_cast<unsigned char>(*p++);
          if (marker != 0 && std::cmp_greater_equal(limit - p, key_zlen) &&
              std::memcmp(p, RawEntry::key_literal.data(), key_zlen) == 0) {
            p += key_zlen;
            auto& val = ::hosq::detail::EntryAccess::value_elem(entry);
            if (try_decode_local(val, marker, p, limit, depth, s.document_storage)) {
              if (prefix) ++*prefix;
              return true;
            }
          }
          p = elem_start;
        }
      }
    }
    s.pos = static_cast<std::size_t>(p - base);
    s.frames.back().key = true;
    if (!fallback(entry) || s.failure) {
      ok = false;
      return false;
    }
    p = base + s.pos;
    return true;
  };

  (void)std::apply([&](auto&... entry) -> bool { return (step_entry(entry) && ...); }, entries);
  if (!ok) return false;
  return bson::detail::finish_object(s, p, limit);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeDom<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    Context& ctx, std::size_t max_depth) const -> Dom {
  auto& reader = ctx.reader();
  auto& s = ctx.reader_state();

  using Keys =
      ::hosq::detail::CaptureKeys<bson::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>;
  auto fallback = [&]() -> Dom {
    ::hosq::detail::DomData data;
    std::string scratch;
    if (!::hosq::detail::append_dom_value<Keys>(data, reader, s, 0, max_depth, scratch)) return {};
    data.nodes[0].next_sibling = ::hosq::detail::kDomNullIdx;
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  };

  if (s.failure || s.frames.empty()) return fallback();
  const auto root_type = s.token.type;
  if (root_type != TokenType::ObjectBegin && root_type != TokenType::ArrayBegin) {
    return fallback();
  }
  const bool root_is_obj = root_type == TokenType::ObjectBegin;
  const std::size_t root_limit = s.frames.back().limit;
  if (root_limit == 0 || root_limit > s.input.size() || s.pos > root_limit - 1 ||
      s.input[root_limit - 1] != '\0') {
    return fallback();
  }
  const std::size_t base_depth = s.frames.size();
  const std::size_t reader_rem = base_depth < N ? N - base_depth : std::size_t{0};
  const std::size_t eff_max_depth = std::min(max_depth, reader_rem);

  const char* const base = s.input.data();
  const char* const root_start = base + s.pos;
  const char* const root_end = base + root_limit - 1;
  const auto total_bytes = static_cast<std::size_t>(root_end - root_start);

  ::hosq::detail::DomData data;
  ::hosq::detail::prepare_dom_capture(data, s, true);
  ::hosq::detail::reserve_binary_nodes(data, s.input.substr(s.pos, total_bytes), 7);
  if (data.wire.external.empty()) data.arena.reserve(total_bytes / 2 + 64);

  auto push_leaf = [&](DomKind kind, std::uint8_t aux, std::uint32_t count, std::uint64_t payload)
                       HOSQ_ALWAYS_INLINE_ATTR -> void {
    const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
    data.nodes.push_back(::hosq::detail::DomNode::leaf(kind, aux, next, count, payload));
  };

  bool reserved_binary = false;
  auto parse_doc = [&](auto&& self, bool obj, const char* p, const char* limit,
                       std::size_t depth) -> bool {
    const auto cidx = static_cast<std::uint32_t>(data.nodes.size());
    data.nodes.push_back({.kind = obj ? DomKind::Object : DomKind::Array});
    if (p == limit) {
      data.nodes[cidx].set_children(::hosq::detail::kDomNullIdx, ::hosq::detail::kDomNullIdx);
      data.nodes[cidx].next_sibling = cidx + 1;
      return true;
    }

    std::uint32_t count = 0;
    std::uint32_t last = ::hosq::detail::kDomNullIdx;
    Keys keys;
    if (!obj && limit - p >= 110) {
      count = bson::detail::append_number_groups(data.nodes, p, limit);
      if (count) last = static_cast<std::uint32_t>(data.nodes.size() - 1);
    }

    while (p < limit) {
      const unsigned marker = static_cast<unsigned char>(*p++);
      if (marker == 0) return false;
      if (obj) {
        std::string_view key;
        if (!bson::detail::read_key_span<CheckUtf8>(p, limit, key)) return false;
        const auto key_idx = static_cast<std::uint32_t>(data.nodes.size());
        const auto koff = ::hosq::detail::capture_slice(data, key.data(), key.size());
        push_leaf(DomKind::String, 0, static_cast<std::uint32_t>(key.size()), koff);
        if (!keys.insert(data, key_idx)) return false;
      } else {
        if (!bson::detail::match_array_index(p, limit, count)) return false;
      }

      last = static_cast<std::uint32_t>(data.nodes.size());
      switch (marker) {
        case 0x01: {  // double
          if (limit - p < 8) return false;
          const auto bits = bson::detail::load_le64(p);
          p += 8;
          push_leaf(DomKind::Double, 0, 0, bits);
          break;
        }
        case 0x02: {  // UTF-8 string
          std::string_view text;
          if (!bson::detail::read_string_span(p, limit, text) ||
              (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(text)))
            return false;
          const auto off = ::hosq::detail::capture_slice(data, text.data(), text.size());
          push_leaf(DomKind::String, 0, static_cast<std::uint32_t>(text.size()), off);
          break;
        }
        case 0x03:
        case 0x04: {  // document / array
          if (depth + 1 >= eff_max_depth) [[unlikely]]
            return false;
          const auto* end = bson::detail::document_end(p, limit);
          if (!end) return false;
          // Two BSON doubles occupy 4 + 2 * (type, index, NUL, 8 bytes)
          // bytes before the final NUL. Check both indices and both types.
          if (marker == 0x04 && end - p == 26 && std::memcmp(p + 4, "\x01\x30", 3) == 0 &&
              std::memcmp(p + 15, "\x01\x31", 3) == 0 && data.nodes.capacity() - last >= 3) {
            ::hosq::detail::write_dom_double_pair(
                data.nodes.data() + last, last,
                std::bit_cast<double>(bson::detail::load_le64(p + 7)),
                std::bit_cast<double>(bson::detail::load_le64(p + 18)));
            data.nodes.set_size_unchecked(last + 3);
          } else if (!self(self, marker == 0x03, p + 4, end, depth + 1)) {
            return false;
          }
          p = end + 1;
          break;
        }
        case 0x05: {  // binary
          if (limit - p < 5) return false;
          const auto blen = std::bit_cast<std::int32_t>(bson::detail::load_le32(p));
          const auto subtype = static_cast<std::uint8_t>(p[4]);
          p += 5;
          if (blen < 0 || limit - p < blen) return false;
          auto n = static_cast<std::size_t>(blen);
          if (subtype > 9 && subtype < 128) [[unlikely]]
            reserved_binary = true;
          if (subtype == 2) [[unlikely]] {
            if (n < 4 || bson::detail::load_le32(p) != n - 4) return false;
            p += 4;
            n -= 4;
          }
          const auto off = ::hosq::detail::capture_slice(data, p, n);
          p += n;
          push_leaf(DomKind::Binary, subtype, static_cast<std::uint32_t>(n), off);
          break;
        }
        case 0x08: {  // bool
          if (limit - p < 1) return false;
          const auto bv = static_cast<unsigned char>(*p++);
          if (bv > 1) return false;
          push_leaf(DomKind::Bool, bv, 0, 0);
          break;
        }
        case 0x0a: {  // null
          push_leaf(DomKind::Null, 0, 0, 0);
          break;
        }
        case 0x10: {  // int32
          if (limit - p < 4) return false;
          const auto iv =
              static_cast<std::int64_t>(std::bit_cast<std::int32_t>(bson::detail::load_le32(p)));
          p += 4;
          push_leaf(DomKind::Int64, 0, 0, static_cast<std::uint64_t>(iv));
          break;
        }
        case 0x12: {  // int64
          if (limit - p < 8) return false;
          const auto iv = bson::detail::load_le64(p);
          p += 8;
          push_leaf(DomKind::Int64, 0, 0, iv);
          break;
        }
        default:
          if (!bson::detail::append_dom_extended(data, s, marker, p, limit)) return false;
      }
      ++count;
    }

    if (p != limit) return false;
    data.nodes[last].next_sibling = ::hosq::detail::kDomNullIdx;
    data.nodes[cidx].count = count;
    data.nodes[cidx].set_children(cidx + 1, last);
    data.nodes[cidx].next_sibling = static_cast<std::uint32_t>(data.nodes.size());
    return true;
  };

  if (!parse_doc(parse_doc, root_is_obj, root_start, root_end, 0)) return fallback();
  // Plain DOM capture preserves opaque subtypes. Documents that require
  // BSON semantic decoding have always applied the token reader's stricter
  // subtype check. Keep its diagnostics for that combination.
  if (reserved_binary && std::ranges::any_of(data.nodes, [](const auto& node) -> bool {
        return (node.kind == DomKind::Binary && node.aux == 2) || node.kind == DomKind::ObjectId ||
               node.kind == DomKind::Decimal128 || node.kind == DomKind::Instant ||
               node.kind == DomKind::BsonTimestamp;
      }))
    return fallback();
  data.nodes[0].next_sibling = ::hosq::detail::kDomNullIdx;

  s.pos = root_limit;
  s.frames.pop_back();
  s.token = {root_limit - 1, 1, root_is_obj ? TokenType::ObjectEnd : TokenType::ArrayEnd, 0};
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext
