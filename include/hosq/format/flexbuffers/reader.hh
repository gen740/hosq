#pragma once

#include <algorithm>
#include <bit>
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

namespace hosq::flexbuffers {

struct ReaderOptions {
  bool check_duplication = false;
  std::size_t max_depth = 64;
  FrameStorage frames = FrameStorage::dynamic;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace reader_impl {

// FlatBuffers FlexBuffers wire-compatible reader. Traverses maps, vectors,
// typed vectors, strings, blobs, and inline/indirect scalars directly from the
// caller's buffer with O(1) container skipping and fast map projection.
/// Not thread-safe. Use a separate reader and state per thread.
template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
class Reader : public ReaderBase<Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>> {
  using C = ::hosq::detail::NativeContext;

 public:
  static constexpr ReaderOptions options{.check_duplication = CheckKeys,
                                         .max_depth = MaxDepth,
                                         .frames = Storage,
                                         .check_utf8 = CheckUtf8};
  static constexpr bool zero_allocation_reader = Storage == FrameStorage::fixed;

  using input_type = std::string_view;
  using Scalar = std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool>;

  struct Frame {
    TokenType end = TokenType::ObjectEnd;
    std::size_t data_pos = 0;
    std::size_t elem_width = 1;
    std::size_t len = 0;
    std::size_t index = 0;
    std::size_t keys_pos = 0;
    std::size_t keys_width = 1;
    std::uint8_t fixed_type = 0;  // 0 = heterogeneous (types array follows)
    bool key_phase = true;
  };

  struct state_type {
    ::hosq::detail::DocumentStorage* document_storage{};
    using Frames = ::hosq::detail::FrameStack<Frame, MaxDepth, Storage>;
    std::string_view input;
    std::size_t pos = 0;
    bool started = false;
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    Scalar scalar;
    std::uint8_t binary_subtype = 0;
    std::uint8_t scalar_marker = 0;
    mutable ::hosq::detail::ErrorInfo failure = ::hosq::detail::ErrorInfo::ok();
    Frames flex_frames;

    struct Checkpoint {
      std::size_t pos{};
      bool started{};
      Frames flex_frames;
      Token token{};
      Scalar scalar;
    };

    auto checkpoint() const -> Checkpoint;

    void rollback(Checkpoint c);
  };

  void reset(state_type& s, input_type input) const;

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

  auto next_token_impl(state_type& s) const -> bool;

  static auto decode_ref(state_type& s, const unsigned char* base, std::size_t size, std::size_t pos,
                         std::size_t parent_w, std::uint8_t packed) -> bool;

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;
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

}  // namespace hosq::flexbuffers

namespace hosq {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderTraits<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using direct_collect_reader =
      flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  static constexpr bool check_dom_keys = CheckKeys;
  static constexpr Format format = Format::flexbuffers;
  static constexpr bool is_binary_format = true;
};

namespace ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeNumber<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeBoolean<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeStringView<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct DecodeSkipValue<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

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
struct DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;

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
struct EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  using Reader = flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>;
  using State = typename Reader::state_type;

  static auto mapping_size_hint(const State& s) noexcept -> std::size_t {
    return s.flex_frames.empty() ? 0 : s.flex_frames.back().len;
  }

  template <class T>
  static auto try_read_array(State& s, std::span<T> out) -> bool;

  static auto try_read_text_mapping(State& s,
                                    MappingValue<std::string_view, std::string_view>& entries)
      -> bool;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto try_decode_local(Value& value, const unsigned char* base,
                                                  std::size_t size, std::size_t pos,
                                                  std::size_t parent_w, std::uint8_t packed,
                                                  std::size_t depth,
                                                  ::hosq::detail::DocumentStorage* storage) -> bool;

  template <bool SkipUnknown = true, class... Entries>
  auto decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                                 ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool;

  template <class... Entries, class Fallback>
  auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s,
                              Fallback& fallback, std::size_t* prefix = nullptr) const -> bool;
};

}  // namespace ext

static_assert(ReaderConcept<flexbuffers::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
struct ReaderErrorAccess<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>> {
  template <class State>
  static auto get(const flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                  const State& state) -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>&,
                     const State& state, ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::flexbuffers::reader_impl {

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

}  // namespace hosq::flexbuffers::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, class Context>
auto DecodeNumber<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ScalarView&, const Context& ctx) const -> T {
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
auto DecodeBoolean<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ScalarView&, const Context& ctx) const -> bool {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean))
    return std::get<bool>(s.scalar);
  ::hosq::detail::report_reader_error(
      ctx.reader(), s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean"});
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeStringView<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ScalarView&, const Context& ctx) const -> std::string_view {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::string))
    return s.input.substr(s.token.offset, s.token.length);
  ::hosq::detail::report_reader_error(ctx.reader(), s,
                                      {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext

namespace hosq::flexbuffers::detail {

// Root and map key widths are validated at their headers. All other
// widths are powers of two encoded in the two low bits of a type tag.
template <class T>
inline auto load_word(const unsigned char* p) noexcept -> T {
  using U = std::make_unsigned_t<T>;
  if constexpr (std::endian::native == std::endian::little ||
                std::endian::native == std::endian::big)
    return std::bit_cast<T>(::hosq::detail::wire_integer::load<U>(p, true));
  return std::bit_cast<T>(static_cast<U>(::hosq::detail::wire_integer::load(p, sizeof(T), true)));
}

inline auto load_le_u(const unsigned char* p, std::size_t w) noexcept -> std::uint64_t {
  switch (w) {
    case 1:
      return *p;
    case 2:
      return load_word<std::uint16_t>(p);
    case 4:
      return load_word<std::uint32_t>(p);
    case 8:
      return load_word<std::uint64_t>(p);
    default:
      return 0;
  }
}

inline auto load_le_i(const unsigned char* p, std::size_t w) noexcept -> std::int64_t {
  switch (w) {
    case 1:
      return std::bit_cast<std::int8_t>(*p);
    case 2:
      return load_word<std::int16_t>(p);
    case 4:
      return load_word<std::int32_t>(p);
    case 8:
      return load_word<std::int64_t>(p);
    default:
      return 0;
  }
}

inline auto load_le_f(const unsigned char* p, std::size_t w) noexcept -> double {
  if (w == 4) {
    const auto u = static_cast<std::uint32_t>(load_le_u(p, 4));
    return static_cast<double>(std::bit_cast<float>(u));
  }
  return std::bit_cast<double>(load_le_u(p, 8));
}

inline auto indirect(const unsigned char* base, std::size_t pos, std::size_t width, std::size_t size,
                     std::size_t& target) noexcept -> bool {
  if (pos > size || width > size - pos) return false;
  const std::uint64_t rel = load_le_u(base + pos, width);
  if (rel > pos) return false;
  target = pos - static_cast<std::size_t>(rel);
  return true;
}

template <bool CheckUtf8 = false>
HOSQ_ALWAYS_INLINE auto cstring_view(const unsigned char* base, std::size_t pos, std::size_t size,
                                     std::string_view& out) noexcept -> bool {
  if (pos >= size) return false;
  const auto* p = base + pos;
  if constexpr (std::endian::native == std::endian::little) {
    // Look for NUL or, when validating, the first non-ASCII byte.
    if (size - pos >= 16) {
      const auto stops = [](std::uint64_t word) -> std::uint64_t {
        constexpr auto high = 0x8080808080808080ULL;
        constexpr auto one = 0x0101010101010101ULL;
        if constexpr (CheckUtf8) return ((word - one) | word) & high;
        return (word - one) & ~word & high;
      };
      const auto left = stops(load_word<std::uint64_t>(p));
      const auto mask = left ? left : stops(load_word<std::uint64_t>(p + 8));
      if (mask) {
        const auto n = static_cast<unsigned>(std::countr_zero(mask)) / 8 + (left ? 0 : 8);
        if (!CheckUtf8 || p[n] == 0) {
          out = {::hosq::detail::char_data(p), n};
          return true;
        }
      }
    }
  }
  const auto* nul = static_cast<const unsigned char*>(std::memchr(p, 0, size - pos));
  if (!nul) return false;
  out = {::hosq::detail::char_data(p), static_cast<std::size_t>(nul - p)};
  return !CheckUtf8 || ::hosq::detail::valid_binary_owned_utf8(out);
}

inline auto read_string_at(const unsigned char* base, std::size_t pos, std::size_t parent_w,
                           std::size_t child_w, std::size_t size, std::string_view& out) noexcept
    -> bool {
  std::size_t str_pos = 0;
  if (!indirect(base, pos, parent_w, size, str_pos)) return false;
  if (str_pos < child_w) return false;
  const std::uint64_t len = load_le_u(base + str_pos - child_w, child_w);
  if (len > size - str_pos) return false;
  out = {::hosq::detail::char_data(base + str_pos), static_cast<std::size_t>(len)};
  return true;
}

template <class State>
inline auto has_document_input(const State& s) noexcept -> bool {
  if (!s.document_storage) return false;
  const auto input = s.document_storage->input();
  return input.data() == s.input.data() && input.size() >= s.input.size();
}

// A heterogeneous vector and a map have the same value and tag layout.
template <bool CheckUtf8, class Frame>
inline auto read_text_slot(const unsigned char* base, std::size_t size, const Frame& frame,
                           std::size_t i, std::string_view& out) noexcept -> bool {
  const auto packed = base[frame.data_pos + frame.len * frame.elem_width + i];
  if ((packed >> 2) != 5 ||
      !read_string_at(base, frame.data_pos + i * frame.elem_width, frame.elem_width,
                      std::size_t{1} << (packed & 3u), size, out))
    return false;
  if (out.empty()) {
    out = {};  // Match DocumentStorage::save.
    return true;
  }
  return !CheckUtf8 || ::hosq::detail::valid_binary_owned_utf8(out);
}

// Parse container headers without changing the reader. The token path
// reports the exact failure, while speculative projections and DOM capture
// can decline and leave diagnostics to the token path.
template <class Frame>
HOSQ_ALWAYS_INLINE auto read_map(const unsigned char* base, std::size_t size, std::size_t pos,
                                 std::size_t parent_w, std::size_t width, Frame& frame) noexcept
    -> ::hosq::detail::ErrorInfo {
  std::size_t data = 0;
  if (!indirect(base, pos, parent_w, size, data) || data < 3 * width)
    return {.code = ErrorCode::invalid_length, .offset = pos, .detail = "invalid FlexBuffers map"};
  std::size_t keys = 0;
  if (!indirect(base, data - 3 * width, width, size, keys))
    return {.code = ErrorCode::invalid_length,
            .offset = pos,
            .detail = "invalid FlexBuffers map keys vector"};
  const auto key_width = load_le_u(base + data - 2 * width, width);
  if (key_width != 1 && key_width != 2 && key_width != 4 && key_width != 8)
    return {.code = ErrorCode::invalid_type_marker,
            .offset = pos,
            .detail = "invalid FlexBuffers map key width"};
  const auto len = load_le_u(base + data - width, width);
  if (len > (size - data) / (width + 1))
    return {.code = ErrorCode::invalid_length,
            .offset = pos,
            .detail = "FlexBuffers map length exceeds buffer"};
  // Key offsets are checked lazily, so skipping a map remains constant time.
  frame = Frame{.end = TokenType::ObjectEnd,
                .data_pos = data,
                .elem_width = width,
                .len = static_cast<std::size_t>(len),
                .keys_pos = keys,
                .keys_width = static_cast<std::size_t>(key_width)};
  return ::hosq::detail::ErrorInfo::ok();
}

inline constexpr auto fixed_length_vector(unsigned type) noexcept -> bool {
  return type >= 16 && type <= 24;
}

inline constexpr auto vector_element_type(unsigned type) noexcept -> unsigned {
  if (fixed_length_vector(type)) return 1 + (type - 16) % 3;
  // Deprecated string vectors store no string length width. Read them as keys.
  if (type == 15) return 4;
  if (type == 36) return 26;  // VectorBool
  return type - 10;           // zero denotes a separate type table
}

template <class Frame>
HOSQ_ALWAYS_INLINE auto read_vector(const unsigned char* base, std::size_t size, std::size_t pos,
                                    std::size_t parent_w, std::uint8_t packed, Frame& frame) noexcept
    -> ::hosq::detail::ErrorInfo {
  const unsigned type = packed >> 2;
  const auto width = std::size_t{1} << (packed & 3u);
  std::size_t data = 0;
  const bool fixed = fixed_length_vector(type);
  if (!indirect(base, pos, parent_w, size, data) || (!fixed && data < width))
    return {
        .code = ErrorCode::invalid_length, .offset = pos, .detail = "invalid FlexBuffers vector"};
  const auto len = fixed ? 2 + (type - 16) / 3 : load_le_u(base + data - width, width);
  // Heterogeneous vectors have one type byte per value after the payload.
  if (len > (size - data) / (type == 10 ? width + 1 : width))
    return {.code = ErrorCode::invalid_length,
            .offset = pos,
            .detail = "FlexBuffers vector length exceeds buffer"};
  const auto element = vector_element_type(type);
  frame = Frame{
      .end = TokenType::ArrayEnd,
      .data_pos = data,
      .elem_width = width,
      .len = static_cast<std::size_t>(len),
      .fixed_type = static_cast<std::uint8_t>(element == 0 ? 0 : (element << 2) | (packed & 3u)),
      .key_phase = false};
  return ::hosq::detail::ErrorInfo::ok();
}

template <class State>
inline void finish_container(State& s) {
  const auto& frame = s.flex_frames.back();
  s.token = {frame.data_pos, 0, frame.end, 0};
  s.flex_frames.pop_back();
  s.scalar = {};
}

template <std::signed_integral T>
inline auto read_signed_groups(const unsigned char* payload, const unsigned char* types,
                               std::size_t len, std::size_t width, std::span<T> vec) -> std::size_t {
  if (len < 4 || width > sizeof(T)) return 0;
  std::size_t i = 0;
  // Check four tags while consuming their four values. If the
  // group is mixed, continue the general decoder at this group.
  // No values already written to the destination are read again.

  const auto convert = [&]<class Source>() -> auto {
    for (; len - i >= 4; i += 4) {
      std::uint32_t tags{};
      std::memcpy(&tags, types + i, sizeof(tags));
      if ((tags & 0xfcfcfcfcU) != 0x04040404U) break;
      const auto* src = payload + i * sizeof(Source);
      if constexpr (std::same_as<Source, T>) {
        std::memcpy(vec.data() + i, src, 4 * sizeof(Source));
      } else {
        for (std::size_t j = 0; j < 4; ++j) {
          Source v{};
          std::memcpy(&v, src + j * sizeof(Source), sizeof(Source));
          vec[i + j] = static_cast<T>(+v);
        }
      }
    }
  };
  switch (width) {
    case 1:
      convert.template operator()<std::int8_t>();
      break;
    case 2:
      convert.template operator()<std::int16_t>();
      break;
    case 4:
      convert.template operator()<std::int32_t>();
      break;
    case 8:
      convert.template operator()<std::int64_t>();
      break;
    default:
      break;
  }

  return i;
}

template <std::integral T>
inline auto read_integer(unsigned type, const unsigned char* p, std::size_t width, T& out) noexcept
    -> bool {
  if (type == 1) {
    const auto v = load_le_i(p, width);
    if (!std::in_range<T>(v)) return false;
    out = static_cast<T>(v);
    return true;
  }
  if (type == 2) {
    const auto v = load_le_u(p, width);
    if (!std::in_range<T>(v)) return false;
    out = static_cast<T>(v);
    return true;
  }
  return false;
}

// Inline floats use the vector width. Check only the six type bits in
// each byte, including the tail of a heterogeneous vector's tag table.
inline auto all_float_tags(const unsigned char* types, std::size_t len) noexcept -> bool {
  std::size_t i = 0;
  for (; len - i >= 8; i += 8) {
    std::uint64_t tags{};
    std::memcpy(&tags, types + i, sizeof(tags));
    if ((tags & 0xfcfcfcfcfcfcfcfcULL) != 0x0c0c0c0c0c0c0c0cULL) return false;
  }
  if (len - i >= 4) {
    std::uint32_t tags{};
    std::memcpy(&tags, types + i, sizeof(tags));
    if ((tags & 0xfcfcfcfcU) != 0x0c0c0c0cU) return false;
    i += 4;
  }
  if (len - i >= 2) {
    std::uint16_t tags{};
    std::memcpy(&tags, types + i, sizeof(tags));
    if ((tags & 0xfcfcU) != 0x0c0cU) return false;
    i += 2;
  }
  return i == len || (types[i] >> 2) == 3;
}

template <bool Floating, class Frame, class T>
inline auto read_number_vector(const unsigned char* base, const Frame& frame, std::span<T> out)
    -> bool {
  const auto* payload = base + frame.data_pos;
  const auto width = frame.elem_width;
  const auto len = frame.len;

  const auto fixed = frame.fixed_type;
  if (!fixed && !len) return true;
  const auto* types = payload + len * width;
  if constexpr (Floating && !std::same_as<T, double>) {
    return false;  // The scalar decoder checks narrowing.
  } else if constexpr (Floating) {
    if (width != 4 && width != 8) return false;
    if (fixed ? (fixed >> 2) != 3 : !all_float_tags(types, len)) return false;
    if (width == 4) {
      for (std::size_t i = 0; i < len; ++i) out[i] = load_le_f(payload + 4 * i, 4);
    } else if constexpr (std::endian::native == std::endian::little) {
      // Short coordinate vectors fit in one or two register pairs.
      if (len >= 2 && len <= 4) {
        std::memcpy(out.data(), payload, 2 * sizeof(double));
        std::memcpy(out.data() + len - 2, payload + (len - 2) * sizeof(double), 2 * sizeof(double));
      } else if (len) {
        std::memcpy(out.data(), payload, len * sizeof(double));
      }
    } else {
      for (std::size_t i = 0; i < len; ++i) out[i] = load_le_f(payload + 8 * i, 8);
    }
  } else {
    if (fixed) {
      const unsigned type = fixed >> 2;
      if (type != 1 && type != 2) return false;
      for (std::size_t i = 0; i < len; ++i)
        if (!read_integer(type, payload + i * width, width, out[i])) return false;
      return true;
    }
    std::size_t i = 0;
    if constexpr (std::signed_integral<T> && std::endian::native == std::endian::little)
      i = read_signed_groups(payload, types, len, width, out);
    for (; i < len; ++i) {
      if (!read_integer(types[i] >> 2, payload + i * width, width, out[i])) return false;
    }
  }
  return true;
}

// DOM capture reuses the checked layouts from token traversal, but never
// touches the live reader stack until the entire subtree has succeeded.
template <class Reader>
struct DomCapture {
  using Frame = typename Reader::Frame;
  using Keys = ::hosq::detail::CaptureKeys<Reader>;
  static constexpr bool CheckUtf8 = Reader::options.check_utf8;

  const unsigned char* base{};
  std::size_t size{};
  std::size_t max_depth{};
  ::hosq::detail::DomData data;

  HOSQ_ALWAYS_INLINE void push_leaf(DomKind kind, std::uint8_t aux, std::uint32_t count,
                                    std::uint64_t payload) {
    const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
    data.nodes.push_back(::hosq::detail::DomNode::leaf(kind, aux, next, count, payload));
  }

  void push_string(std::string_view sv) {
    const auto off = ::hosq::detail::capture_slice(data, sv.data(), sv.size());
    push_leaf(DomKind::String, 0, static_cast<std::uint32_t>(sv.size()), off);
  }

  auto push_valid_str(std::string_view sv) -> bool {
    if (CheckUtf8 && !::hosq::detail::valid_binary_owned_utf8(sv)) return false;
    push_string(sv);
    return true;
  }

  HOSQ_ALWAYS_INLINE auto push_key(std::size_t pos) -> bool {
    std::string_view key;
    if (!cstring_view<CheckUtf8>(base, pos, size, key)) return false;
    push_string(key);
    return true;
  }

  HOSQ_ALWAYS_INLINE auto push_number(unsigned type, const unsigned char* p, std::size_t width)
      -> bool {
    switch (type) {
      case 1: {
        const auto v = load_le_i(p, width);
        push_leaf(DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(v));
        return true;
      }
      case 2: {
        const auto v = load_le_u(p, width);
        const auto kind = v <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                              ? DomKind::Int64
                              : DomKind::Uint64;
        push_leaf(kind, 0, 0, v);
        return true;
      }
      case 3: {
        if (width != 4 && width != 8) return false;
        const double d = load_le_f(p, width);
        push_leaf(DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
        return true;
      }
      default:
        return false;
    }
  }

  static auto real_tags(const unsigned char* tags) noexcept -> bool {
    return (load_word<std::uint16_t>(tags) & 0xfcfcU) == 0x0c0cU;
  }

  static HOSQ_ALWAYS_INLINE void write_real_pair(::hosq::detail::DomNode* node, std::uint32_t start,
                                                 const unsigned char* p, std::size_t w) {
    ::hosq::detail::write_dom_double_pair(node, start, load_le_f(p, w), load_le_f(p + w, w));
  }

  // read_vector has checked the payload and, for untyped vectors, the type table.
  HOSQ_ALWAYS_INLINE auto append_real_pair(const Frame& frame) -> bool {
    const auto w = frame.elem_width;
    if (frame.len != 2 || (w != 4 && w != 8)) return false;
    const auto* p = base + frame.data_pos;
    if (frame.fixed_type ? (frame.fixed_type >> 2) != 3 : !real_tags(p + 2 * w)) return false;
    const auto start = static_cast<std::uint32_t>(data.nodes.size());
    if (start > ::hosq::detail::kDomNullIdx - 3) return false;
    data.nodes.reserve(start + 3);
    write_real_pair(data.nodes.data() + start, start, p, w);
    data.nodes.set_size_unchecked(start + 3);
    return true;
  }

  // A run of equally encoded pairs shares a layout, but each offset is independent.
  // Use only spare capacity. Resume ordinary traversal at the first different child.
  auto append_pair_prefix(const Frame& frame, const unsigned char* types) -> std::size_t {
    const auto packed = types[0];
    const unsigned type = packed >> 2;
    if ((type != 10 && type != 13 && type != 18) || (packed & 3u) < 2) return 0;
    auto index = static_cast<std::uint32_t>(data.nodes.size());
    const auto limit = std::min(frame.len, (data.nodes.capacity() - index) / 3);
    auto* nodes = data.nodes.data();
    auto pairs = [&]<std::size_t Width>() -> std::size_t {
      std::size_t i = 0;
      auto pos = frame.data_pos;
      for (; i < limit && types[i] == packed; ++i, pos += frame.elem_width) {
        const auto rel = load_le_u(base + pos, frame.elem_width);
        if (rel > pos) break;
        const auto target = pos - static_cast<std::size_t>(rel);
        if (size - target < 2 * Width + (type == 10 ? 2 : 0)) break;
        const auto* p = base + target;
        if (type != 18 && (target < Width || load_le_u(p - Width, Width) != 2)) break;
        if (type == 10 && !real_tags(p + 2 * Width)) break;
        write_real_pair(nodes + index, index, p, Width);
        index += 3;
      }
      data.nodes.set_size_unchecked(index);
      return i;
    };
    return (packed & 3u) == 3 ? pairs.template operator()<8>() : pairs.template operator()<4>();
  }

  // Typed and fixed vectors have no type table. Validate the width once and
  // materialize all numeric leaves without dispatching through the token reader.
  auto append_typed_numbers(const Frame& frame) -> bool {
    const auto type = frame.fixed_type >> 2;
    if (type == 4 || (type == 3 && frame.elem_width < 4)) return false;
    auto index = static_cast<std::uint32_t>(data.nodes.size());
    if (frame.len > ::hosq::detail::kDomNullIdx - index) return false;
    data.nodes.reserve(index + frame.len);
    auto* nodes = data.nodes.data();
    auto fill = [&]<unsigned Type>() -> void {
      auto* p = base + frame.data_pos;
      for (std::size_t i = 0; i < frame.len; ++i, p += frame.elem_width) {
        DomKind kind = DomKind::Int64;
        std::uint8_t aux = 0;
        std::uint64_t bits = 0;
        if constexpr (Type == 3) {
          kind = DomKind::Double;
          bits = std::bit_cast<std::uint64_t>(load_le_f(p, frame.elem_width));
        } else if constexpr (Type == 1) {
          bits = std::bit_cast<std::uint64_t>(load_le_i(p, frame.elem_width));
        } else if constexpr (Type == 2) {
          bits = load_le_u(p, frame.elem_width);
          if (bits >> 63) kind = DomKind::Uint64;
        } else {
          kind = DomKind::Bool;
          aux = load_le_u(p, frame.elem_width) != 0;
        }
        nodes[index] = ::hosq::detail::DomNode::leaf(kind, aux, index + 1, 0, bits);
        ++index;
      }
    };
    switch (type) {
      case 1:
        fill.template operator()<1>();
        break;
      case 2:
        fill.template operator()<2>();
        break;
      case 3:
        fill.template operator()<3>();
        break;
      case 26:
        fill.template operator()<26>();
        break;
      default:
        return false;
    }
    data.nodes.set_size_unchecked(index);
    return true;
  }

  auto append_number_prefix(const Frame& frame, std::size_t types_base) -> std::size_t {
    const auto vpos = frame.data_pos;
    const auto child_w = frame.elem_width;
    const auto len = frame.len;
    std::size_t i = 0;
    // Inline numbers occupy the parent vector's width. Decode a uniform
    // prefix directly, leaving any other tags to the recursive decoder.
    if (len <= ::hosq::detail::kDomNullIdx - data.nodes.size()) {
      const auto kind = base[types_base] >> 2;
      auto numbers = [&]<std::size_t Width, bool Real>() -> void {
        auto index = static_cast<std::uint32_t>(data.nodes.size());
        data.nodes.reserve(index + len);
        auto* nodes = data.nodes.data();
        for (; i < len && (base[types_base + i] >> 2) == kind; ++i) {
          const auto* p = base + vpos + i * Width;
          std::uint64_t bits = 0;
          if constexpr (Real)
            bits = std::bit_cast<std::uint64_t>(load_le_f(p, Width));
          else
            bits = std::bit_cast<std::uint64_t>(load_le_i(p, Width));
          nodes[index] = ::hosq::detail::DomNode::leaf(Real ? DomKind::Double : DomKind::Int64, 0,
                                                       index + 1, 0, bits);
          ++index;
        }
        data.nodes.set_size_unchecked(index);
      };
      if (kind == 1) {
        if (child_w == 8)
          numbers.template operator()<8, false>();
        else if (child_w == 4)
          numbers.template operator()<4, false>();
        else if (child_w == 2)
          numbers.template operator()<2, false>();
      } else if (kind == 3) {
        if (child_w == 8)
          numbers.template operator()<8, true>();
        else if (child_w == 4)
          numbers.template operator()<4, true>();
      }
    }
    return i;
  }

  auto decode_value(std::size_t pos, std::size_t parent_w, std::uint8_t packed, std::size_t depth)
      -> bool {
    const unsigned ftype = packed >> 2;
    const std::size_t child_w = std::size_t{1} << (packed & 3u);
    switch (ftype) {
      case 0:
        push_leaf(DomKind::Null, 0, 0, 0);
        return true;
      case 4: {
        std::size_t kpos = 0;
        std::string_view ksv;
        if (!indirect(base, pos, parent_w, size, kpos) || !cstring_view(base, kpos, size, ksv))
          return false;
        return push_valid_str(ksv);
      }
      case 5: {
        std::string_view sv;
        if (!read_string_at(base, pos, parent_w, child_w, size, sv)) return false;
        return push_valid_str(sv);
      }
      case 9:
      case 10:
      case 11:
      case 12:
      case 13:
      case 14:
      case 15:
      case 16:
      case 17:
      case 18:
      case 19:
      case 20:
      case 21:
      case 22:
      case 23:
      case 24:
      case 36: {
        if (depth >= max_depth) [[unlikely]]
          return false;
        Frame frame;
        if (ftype == 9) {
          if (read_map(base, size, pos, parent_w, child_w, frame)) return false;
          if (frame.len > (size - frame.keys_pos) / frame.keys_width) return false;
        } else if (read_vector(base, size, pos, parent_w, packed, frame)) {
          return false;
        }
        if (ftype != 9 && append_real_pair(frame)) return true;
        return decode_container<false>(frame, depth);
      }
      case 26: {  // Bool
        const bool b = load_le_u(base + pos, parent_w) != 0;
        push_leaf(DomKind::Bool, static_cast<std::uint8_t>(b ? 1 : 0), 0, 0);
        return true;
      }
      default:
        return false;
    }
  }

  template <bool Root>
  HOSQ_ALWAYS_INLINE auto decode_container(const Frame& frame, std::size_t depth) -> bool {
    if (frame.len > std::numeric_limits<std::uint32_t>::max()) return false;
    const auto types = frame.data_pos + frame.len * frame.elem_width;
    if constexpr (Root) {
      if (!frame.fixed_type && (types > size || frame.len > size - types)) return false;
    }
    const bool object = frame.end == TokenType::ObjectEnd;
    const auto container = static_cast<std::uint32_t>(data.nodes.size());
    data.nodes.push_back({.kind = object ? DomKind::Object : DomKind::Array});
    auto last = ::hosq::detail::kDomNullIdx;
    const auto child = [&](std::size_t i) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      const auto packed = frame.fixed_type ? frame.fixed_type : base[types + i];
      last = static_cast<std::uint32_t>(data.nodes.size());
      // Inline numbers use their parent slot width. Avoid recursive dispatch
      // for the scalar tail of a heterogeneous vector.
      const auto pos = frame.data_pos + i * frame.elem_width;
      const unsigned type = packed >> 2;
      if (pos > size || frame.elem_width > size - pos) return false;
      if (type >= 1 && type <= 3) return push_number(type, base + pos, frame.elem_width);
      if (type >= 6 && type <= 8) {
        const std::size_t width = std::size_t{1} << (packed & 3u);
        std::size_t target = 0;
        if (!indirect(base, pos, frame.elem_width, size, target) || width > size - target)
          return false;
        return push_number(type - 5, base + target, width);
      }
      if (type == 25) {  // Blob
        const std::size_t child_w = std::size_t{1} << (packed & 3u);
        std::size_t bpos = 0;
        if (!indirect(base, pos, frame.elem_width, size, bpos) || bpos < child_w) return false;
        const std::uint64_t len = load_le_u(base + bpos - child_w, child_w);
        if (len > size - bpos || len > std::numeric_limits<std::uint32_t>::max()) return false;
        const auto off =
            ::hosq::detail::capture_slice(data, base + bpos, static_cast<std::size_t>(len));
        push_leaf(DomKind::Binary, 0, static_cast<std::uint32_t>(len), off);
        return true;
      }
      return decode_value(pos, frame.elem_width, packed, depth + 1);
    };
    if (object) {
      Keys keys;
      for (std::size_t i = 0; i < frame.len; ++i) {
        std::size_t key_pos = 0;
        if (!indirect(base, frame.keys_pos + i * frame.keys_width, frame.keys_width, size, key_pos))
          return false;
        const auto key = static_cast<std::uint32_t>(data.nodes.size());
        if (!push_key(key_pos) || !keys.insert(data, key) || !child(i)) return false;
      }
    } else {
      std::size_t i = 0;
      if (frame.fixed_type) {
        if (frame.len && append_typed_numbers(frame)) {
          i = frame.len;
          last = static_cast<std::uint32_t>(data.nodes.size() - 1);
        }
      } else if (frame.len >= 4) {
        if ((base[types] >> 2) <= 3) {
          i = append_number_prefix(frame, types);
          if (i) last = static_cast<std::uint32_t>(data.nodes.size() - 1);
        } else if (depth + 1 < max_depth) {
          i = append_pair_prefix(frame, base + types);
          if (i) last = static_cast<std::uint32_t>(data.nodes.size() - 3);
        }
      }
      for (; i < frame.len; ++i)
        if (!child(i)) return false;
    }
    if (frame.len) data.nodes[last].next_sibling = ::hosq::detail::kDomNullIdx;
    auto& node = data.nodes[container];
    node.count = static_cast<std::uint32_t>(frame.len);
    node.set_children(frame.len ? container + 1 : ::hosq::detail::kDomNullIdx, last);
    node.next_sibling =
        Root ? ::hosq::detail::kDomNullIdx : static_cast<std::uint32_t>(data.nodes.size());
    return true;
  }
};

}  // namespace hosq::flexbuffers::detail

namespace hosq::flexbuffers::reader_impl {

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::state_type::checkpoint() const
    -> Checkpoint {
  return {pos, started, flex_frames, token, scalar};
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::state_type::rollback(Checkpoint c) {
  pos = c.pos;
  started = c.started;
  flex_frames = std::move(c.flex_frames);
  token = c.token;
  scalar = c.scalar;
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::reset(state_type& s,
                                                                   input_type input) const {
  s = {};
  s.input = input;
  s.flex_frames.clear();
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::next_token_impl(state_type& s) const
    -> bool {
  if (s.failure) return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const std::size_t size = s.input.size();
  if (!s.started) {
    s.started = true;
    if (size < 3)
      return fail(s, ErrorCode::unexpected_eof, "FlexBuffers buffer shorter than 3 bytes");
    const std::size_t root_w = base[size - 1];
    if (root_w != 1 && root_w != 2 && root_w != 4 && root_w != 8)
      return fail(s, ErrorCode::invalid_type_marker, "invalid FlexBuffers root byte width");
    if (size < root_w + 2)
      return fail(s, ErrorCode::unexpected_eof, "truncated FlexBuffers root value");
    const std::uint8_t packed = base[size - 2];
    const std::size_t root_pos = size - 2 - root_w;
    return decode_ref(s, base, size, root_pos, root_w, packed);
  }

  if (s.flex_frames.empty()) {
    s.token = {size, 0, TokenType::End, 0};
    s.scalar = {};
    return true;
  }

  auto& f = s.flex_frames.back();
  if (f.index >= f.len) {
    detail::finish_container(s);
    return true;
  }

  if (f.end == TokenType::ObjectEnd && f.key_phase) {
    f.key_phase = false;
    std::size_t key_pos = 0;
    if (!detail::indirect(base, f.keys_pos + f.index * f.keys_width, f.keys_width, size, key_pos))
      return fail(s, ErrorCode::invalid_length, "invalid FlexBuffers map key offset");
    std::string_view ksv;
    if (!detail::cstring_view(base, key_pos, size, ksv))
      return fail(s, ErrorCode::unexpected_eof, "unterminated FlexBuffers map key");
    s.token = {key_pos, ksv.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::string)};
    s.scalar = {};
    return true;
  }

  const std::size_t idx = f.index++;
  if (f.end == TokenType::ObjectEnd) f.key_phase = true;
  const std::size_t elem_pos = f.data_pos + idx * f.elem_width;
  std::uint8_t packed = 0;
  if (f.fixed_type != 0) {
    packed = f.fixed_type;
  } else {
    const std::size_t type_pos = f.data_pos + f.len * f.elem_width + idx;
    if (type_pos >= size)
      return fail(s, ErrorCode::unexpected_eof, "truncated FlexBuffers vector type table");
    packed = base[type_pos];
  }
  return decode_ref(s, base, size, elem_pos, f.elem_width, packed);
}

template <std::size_t MaxDepth, FrameStorage Storage, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, Storage, CheckKeys, CheckUtf8>::decode_ref(
    state_type& s, const unsigned char* base, std::size_t size, std::size_t pos,
    std::size_t parent_w, std::uint8_t packed) -> bool {
  const unsigned ftype = packed >> 2;
  const std::size_t child_w = std::size_t{1} << (packed & 3u);
  if (pos > size || parent_w > size - pos)
    return fail(s, ErrorCode::unexpected_eof, "truncated FlexBuffers value");
  s.scalar = {};
  switch (ftype) {
    case 0:  // Null
      s.token = {pos, parent_w, TokenType::Scalar, static_cast<std::uint8_t>(C::null)};
      return true;
    case 1:  // Int
      s.scalar = detail::load_le_i(base + pos, parent_w);
      s.token = {pos, parent_w, TokenType::Scalar, static_cast<std::uint8_t>(C::number)};
      return true;
    case 2:  // UInt
      s.scalar = detail::load_le_u(base + pos, parent_w);
      s.token = {pos, parent_w, TokenType::Scalar, static_cast<std::uint8_t>(C::number)};
      return true;
    case 3:  // Float
      if (parent_w != 4 && parent_w != 8)
        return fail(s, ErrorCode::invalid_type_marker,
                    "FlexBuffers float requires 4 or 8 byte width");
      s.scalar = detail::load_le_f(base + pos, parent_w);
      s.token = {pos, parent_w, TokenType::Scalar, static_cast<std::uint8_t>(C::number)};
      return true;
    case 4: {  // Key
      std::size_t kpos = 0;
      std::string_view ksv;
      if (!detail::indirect(base, pos, parent_w, size, kpos) ||
          !detail::cstring_view(base, kpos, size, ksv))
        return fail(s, ErrorCode::invalid_length, "invalid FlexBuffers key");
      s.token = {kpos, ksv.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::string)};
      return true;
    }
    case 5: {  // String
      std::string_view sv;
      if (!detail::read_string_at(base, pos, parent_w, child_w, size, sv))
        return fail(s, ErrorCode::invalid_length, "invalid FlexBuffers string");
      const auto off = static_cast<std::size_t>(::hosq::detail::byte_data(sv.data()) - base);
      s.token = {off, sv.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::string)};
      return true;
    }
    case 6:  // IndirectInt
    case 7:  // IndirectUInt
    case 8:  // IndirectFloat
    {
      std::size_t target = 0;
      if (!detail::indirect(base, pos, parent_w, size, target) || child_w > size - target)
        return fail(s, ErrorCode::invalid_length, "invalid FlexBuffers indirect scalar");
      if (ftype == 6)
        s.scalar = detail::load_le_i(base + target, child_w);
      else if (ftype == 7)
        s.scalar = detail::load_le_u(base + target, child_w);
      else {
        if (child_w != 4 && child_w != 8)
          return fail(s, ErrorCode::invalid_type_marker,
                      "FlexBuffers indirect float requires 4 or 8 bytes");
        s.scalar = detail::load_le_f(base + target, child_w);
      }
      s.token = {target, child_w, TokenType::Scalar, static_cast<std::uint8_t>(C::number)};
      return true;
    }
    case 9:   // Map
    case 10:  // Vector
    case 11:  // VectorInt
    case 12:  // VectorUInt
    case 13:  // VectorFloat
    case 14:  // VectorKey
    case 15:  // VectorString (deprecated)
    // Fixed-length typed vectors encode the length and scalar type in ftype.
    case 16:
    case 17:
    case 18:  // int2, uint2, float2
    case 19:
    case 20:
    case 21:  // int3, uint3, float3
    case 22:
    case 23:
    case 24:  // int4, uint4, float4
    case 36:  // VectorBool
    {
      if (s.flex_frames.size() >= MaxDepth)
        return fail(s, ErrorCode::depth_limit_exceeded, "FlexBuffers container depth");
      Frame frame;
      const auto error = ftype == 9 ? detail::read_map(base, size, pos, parent_w, child_w, frame)
                                    : detail::read_vector(base, size, pos, parent_w, packed, frame);
      if (error) return fail(s, error.code, error.detail);
      s.flex_frames.push_back(frame);
      s.token = {frame.data_pos, 0, ftype == 9 ? TokenType::ObjectBegin : TokenType::ArrayBegin, 0};
      return true;
    }
    case 25: {  // Blob
      std::size_t bpos = 0;
      if (!detail::indirect(base, pos, parent_w, size, bpos) || bpos < child_w)
        return fail(s, ErrorCode::invalid_length, "invalid FlexBuffers blob");
      const std::uint64_t len = detail::load_le_u(base + bpos - child_w, child_w);
      if (len > size - bpos)
        return fail(s, ErrorCode::invalid_length, "FlexBuffers blob exceeds buffer");
      s.token = {bpos, static_cast<std::size_t>(len), TokenType::Scalar,
                 static_cast<std::uint8_t>(C::binary)};
      return true;
    }
    case 26:  // Bool
      s.scalar = detail::load_le_u(base + pos, parent_w) != 0;
      s.token = {pos, parent_w, TokenType::Scalar, static_cast<std::uint8_t>(C::boolean)};
      return true;
    default:
      return fail(s, ErrorCode::invalid_type_marker, "unsupported FlexBuffers type");
  }
}

}  // namespace hosq::flexbuffers::reader_impl

namespace hosq::ext {

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8, class Element>
struct DecodeArraySizeHint<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>,
                           Element> {
  auto operator()(const typename flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys,
                                                                  CheckUtf8>::state_type& s) const
      -> std::size_t {
    if (s.failure || s.flex_frames.empty() || s.token.type != TokenType::ArrayBegin) return 0;
    const auto& frame = s.flex_frames.back();
    if (frame.end != TokenType::ArrayEnd) return 0;
    return std::min(frame.len, (std::size_t{4} * 1024 * 1024) / sizeof(Element));
  }
};

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(DecodeContext<T, Reader, Phase>& ctx) const -> void {
  auto& reader = ctx.reader();
  auto& s = ctx.reader_state();
  if constexpr (Phase == TryPhase::normal) {
    if (!reader.next_token(s)) [[unlikely]]
      return;
  }
  if (s.token.type == TokenType::Scalar) return;
  if ((s.token.type == TokenType::ObjectBegin || s.token.type == TokenType::ArrayBegin) &&
      !s.flex_frames.empty()) {
    flexbuffers::detail::finish_container(s);
    return;
  }
  ::hosq::detail::report_reader_error(
      reader, s,
      {ErrorCode::type_mismatch, s.token.offset,
       "FlexBuffers decode::skip expected scalar, array, or object"});
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void {}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T>
auto EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    try_read_array(State& s, std::span<T> out) -> bool {
  if (s.flex_frames.empty()) return false;
  const auto& frame = s.flex_frames.back();
  // A capped size hint is not enough to consume the entire vector.
  if (frame.end != TokenType::ArrayEnd || frame.index != 0 || frame.len != out.size()) return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  if constexpr (std::same_as<T, std::string_view>) {
    if (frame.fixed_type || !flexbuffers::detail::has_document_input(s)) return false;
    for (std::size_t i = 0; i < frame.len; ++i)
      if (!flexbuffers::detail::read_text_slot<CheckUtf8>(base, s.input.size(), frame, i, out[i]))
        return false;
  } else if (!flexbuffers::detail::read_number_vector<std::floating_point<T>>(base, frame, out)) {
    return false;
  }
  flexbuffers::detail::finish_container(s);
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    try_read_text_mapping(State& s, MappingValue<std::string_view, std::string_view>& entries)
        -> bool {
  if (s.flex_frames.empty() || !flexbuffers::detail::has_document_input(s)) return false;
  const auto& frame = s.flex_frames.back();
  if (frame.end != TokenType::ObjectEnd || !frame.key_phase || frame.index != 0) return false;

  // read_map has bounded the slots and type table. Resolve key offsets
  // lazily and leave the cursor at ObjectBegin on any miss.
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const auto size = s.input.size();
  if (frame.len > (size - frame.keys_pos) / frame.keys_width) return false;
  for (std::size_t i = 0; i < frame.len; ++i) {
    std::size_t key_pos = 0;
    std::string_view key, text;
    if (!flexbuffers::detail::indirect(base, frame.keys_pos + i * frame.keys_width, frame.keys_width,
                                       size, key_pos) ||
        !flexbuffers::detail::cstring_view<CheckUtf8>(base, key_pos, size, key) ||
        !flexbuffers::detail::read_text_slot<CheckUtf8>(base, size, frame, i, text))
      return false;
    entries.emplace_back(key.empty() ? std::string_view{} : key, text);
  }
  flexbuffers::detail::finish_container(s);
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::try_decode_local(
    Value& value, const unsigned char* base, std::size_t size, std::size_t pos, std::size_t parent_w,
    std::uint8_t packed, std::size_t depth, ::hosq::detail::DocumentStorage* storage) -> bool {
  using Dec = typename Value::decoder_type;
  using Storage = typename Value::storage_type;
  const unsigned ftype = packed >> 2;
  const std::size_t child_w = std::size_t{1} << (packed & 3u);
  using OwnedText = ::hosq::detail::BinaryOwnedStringPipeline<Dec>;
  if constexpr (::hosq::detail::document_text<Dec> || OwnedText::value ||
                ::hosq::detail::BinaryStringViewPipeline<Dec>) {
    if constexpr (::hosq::detail::document_text<Dec>)
      if (!storage) return false;
    std::string_view sv;
    if (ftype != 5 || !flexbuffers::detail::read_string_at(base, pos, parent_w, child_w, size, sv))
      return false;
    if constexpr (OwnedText::value) {
      if constexpr (OwnedText::is_once) {
        return ::hosq::detail::read_new_binary_owned_string<CheckUtf8>(value.value(), sv);
      } else {
        if (CheckUtf8 && ::hosq::detail::invalid_utf8_offset(sv) != sv.size()) return false;
        value.value().assign(sv.data(), sv.size());
      }
    } else {
      if constexpr (::hosq::detail::document_text<Dec> && CheckUtf8)
        if (!::hosq::detail::valid_binary_owned_utf8(sv)) return false;
      value.value() = sv;
    }
    return true;
  } else if constexpr (::hosq::detail::DocumentArray<Dec>::value ||
                       ::hosq::detail::TypedNumArrayPipelineInfo<Dec>::value) {
    constexpr bool view = ::hosq::detail::DocumentArray<Dec>::value;
    if constexpr (view)
      if (!storage) return false;
    using ArrayInfo = std::conditional_t<view, ::hosq::detail::DocumentArray<Dec>,
                                         ::hosq::detail::TypedNumArrayPipelineInfo<Dec>>;
    using ElemT = typename ArrayInfo::elem_type;
    constexpr bool is_float = ArrayInfo::floating;
    if (depth >= N) return false;
    if (!(ftype >= 10 && ftype <= 13) && !flexbuffers::detail::fixed_length_vector(ftype))
      return false;
    typename Reader::Frame frame;
    if (flexbuffers::detail::read_vector(base, size, pos, parent_w, packed, frame)) return false;
    if constexpr (view) {
      if (!frame.len) {
        value.value() = {};
        return true;
      }
      auto* slots = storage->slots<ElemT>(frame.len);
      std::uninitialized_default_construct_n(slots, frame.len);
      std::span dest(slots, frame.len);
      if (!flexbuffers::detail::read_number_vector<is_float>(base, frame, dest)) return false;
      value.value() = dest;
    } else {
      std::vector<ElemT> vec(frame.len);
      if (!flexbuffers::detail::read_number_vector<is_float>(base, frame, std::span(vec)))
        return false;
      value.value() = std::move(vec);
    }
    return true;
  }

  if constexpr (::hosq::detail::BinaryIntegerPipeline<Dec, Storage>) {
    Storage v{};
    if (!flexbuffers::detail::read_integer(ftype, base + pos, parent_w, v)) return false;
    value.value() = v;
    return true;
  } else if constexpr (::hosq::detail::BinaryDoublePipeline<Dec, Storage>) {
    if (ftype != 3 || (parent_w != 4 && parent_w != 8)) return false;
    value.value() = flexbuffers::detail::load_le_f(base + pos, parent_w);
    return true;
  } else if constexpr (::hosq::detail::BinaryBooleanPipeline<Dec>) {
    if (ftype != 26) return false;
    value.value() = flexbuffers::detail::load_le_u(base + pos, parent_w) != 0;
    return true;
  } else if constexpr (::hosq::detail::BinaryNullPipeline<Dec>) {
    if (ftype != 0) return false;
    value.value() = nullptr;
    return true;
  }
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
auto EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader, State& s,
                              ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  if (s.failure || s.flex_frames.empty() || s.flex_frames.back().end != TokenType::ObjectEnd ||
      !s.flex_frames.back().key_phase)
    return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const std::size_t size = s.input.size();
  const auto frame = s.flex_frames.back();
  std::size_t idx = frame.index;
  std::size_t elem_pos = 0;
  std::uint8_t packed = 0;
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
        if (try_decode_local(val, base, size, elem_pos, frame.elem_width, packed,
                             s.flex_frames.size(), s.document_storage)) {
          seen.set(I);
          return;
        }
        s.flex_frames.back().index = idx + 1;
        s.flex_frames.back().key_phase = true;
        if (!Reader::decode_ref(s, base, size, elem_pos, frame.elem_width, packed)) {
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
        if (s.failure)
          ok = false;
        else
          seen.set(I);
        return;
      }
      ok = false;
    })...};
  }(std::index_sequence_for<Entries...>{});

  const std::size_t types_base = frame.data_pos + frame.len * frame.elem_width;
  while (idx < frame.len) {
    std::size_t key_pos = 0;
    std::string_view key;
    if (!flexbuffers::detail::indirect(base, frame.keys_pos + idx * frame.keys_width,
                                       frame.keys_width, size, key_pos) ||
        !flexbuffers::detail::cstring_view(base, key_pos, size, key)) {
      s.flex_frames.back().index = idx;
      return false;
    }
    elem_pos = frame.data_pos + idx * frame.elem_width;
    packed = base[types_base + idx];
    if (meta::match(key, handlers)) {
      if (!ok) {
        if (!s.failure) s.flex_frames.back().index = idx;
        return false;
      }
    } else if constexpr (!SkipUnknown) {
      s.flex_frames.back().index = idx;
      return false;
    }
    ++idx;
  }
  flexbuffers::detail::finish_container(s);
  return true;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class... Entries, class Fallback>
auto EntryInput<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::
    decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s, Fallback& fallback,
                           std::size_t* prefix) const -> bool {
  if (s.failure || s.flex_frames.empty() || s.flex_frames.back().end != TokenType::ObjectEnd ||
      !s.flex_frames.back().key_phase)
    return false;
  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const std::size_t size = s.input.size();
  const auto frame = s.flex_frames.back();
  const std::size_t types_base = frame.data_pos + frame.len * frame.elem_width;
  const std::size_t depth = s.flex_frames.size();
  std::size_t idx = frame.index;
  bool ok = true;

  auto step_entry = [&]<class Entry>(Entry& entry) -> bool {
    using RawEntry = std::remove_cvref_t<Entry>;
    if constexpr (::hosq::detail::ConstKeyEntryT<RawEntry>) {
      if (idx < frame.len) {
        constexpr auto key = RawEntry::key_literal.view();
        constexpr std::size_t key_zlen = key.size() + 1;
        std::size_t key_pos = 0;
        if (flexbuffers::detail::indirect(base, frame.keys_pos + idx * frame.keys_width,
                                          frame.keys_width, size, key_pos) &&
            size - key_pos >= key_zlen &&
            std::memcmp(base + key_pos, RawEntry::key_literal.data(), key_zlen) == 0) {
          const std::size_t elem_pos = frame.data_pos + idx * frame.elem_width;
          const std::uint8_t packed = base[types_base + idx];
          auto& val = ::hosq::detail::EntryAccess::value_elem(entry);
          if (try_decode_local(val, base, size, elem_pos, frame.elem_width, packed, depth,
                               s.document_storage)) {
            ++idx;
            if (prefix) ++*prefix;
            return true;
          }
        }
      }
    }
    s.flex_frames.back().index = idx;
    s.flex_frames.back().key_phase = true;
    if (!fallback(entry) || s.failure) {
      ok = false;
      return false;
    }
    idx = s.flex_frames.back().index;
    return true;
  };

  (void)std::apply([&](auto&... entry) -> bool { return (step_entry(entry) && ...); }, entries);
  if (!ok) return false;
  if (idx == frame.len) {
    flexbuffers::detail::finish_container(s);
    return true;
  }
  s.flex_frames.back().index = idx;
  s.flex_frames.back().key_phase = true;
  return false;
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const
    -> Dom {
  auto& reader = const_cast<Reader&>(ctx.reader());
  auto& s = const_cast<typename Reader::state_type&>(ctx.reader_state());
  return capture(reader, s, max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <std::size_t N, FrameStorage StorageMode, bool CheckKeys, bool CheckUtf8>
auto DecodeDom<flexbuffers::reader_impl::Reader<N, StorageMode, CheckKeys, CheckUtf8>>::capture(
    Reader& reader, typename Reader::state_type& s, std::size_t max_depth) -> Dom {
  if (s.failure) return {};

  using Keys = ::hosq::detail::CaptureKeys<Reader>;
  auto fallback = [&]() -> Dom {
    ::hosq::detail::DomData data;
    std::string scratch;
    if (!::hosq::detail::append_dom_value<Keys>(data, reader, s, 0, max_depth, scratch)) return {};
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  };

  const bool is_obj = s.token.type == TokenType::ObjectBegin;
  const bool is_arr = s.token.type == TokenType::ArrayBegin;
  if ((!is_obj && !is_arr) || s.flex_frames.empty() || max_depth == 0) return fallback();

  const auto& root_frame = s.flex_frames.back();
  if (root_frame.index != 0) return fallback();

  const std::size_t eff_max_depth =
      std::min(max_depth, N >= s.flex_frames.size() ? N - s.flex_frames.size() + 1 : std::size_t{0});
  if (eff_max_depth == 0) return fallback();

  const auto* base = ::hosq::detail::byte_data(s.input.data());
  const std::size_t size = s.input.size();

  flexbuffers::detail::DomCapture<Reader> capture{
      .base = base, .size = size, .max_depth = eff_max_depth, .data = {}};
  auto& data = capture.data;
  ::hosq::detail::prepare_dom_capture(data, s, true);
  // Multiple references can point to the same string or blob in the external buffer.
  data.shared_payloads = !data.wire.external.empty();
  if (size >= 64) {
    ::hosq::detail::reserve_binary_nodes(data, s.input, size < 65536 ? 4 : 6);
    if (data.wire.external.empty()) data.arena.reserve(size);
  }

  if (!capture.template decode_container<true>(root_frame, 0)) return fallback();
  flexbuffers::detail::finish_container(s);
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext
