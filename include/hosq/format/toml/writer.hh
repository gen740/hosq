#pragma once

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "hosq/bytes_view.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/conversion/decimal/digits.hh"
#include "hosq/detail/conversion/decimal/integer.hh"
#include "hosq/detail/conversion/decimal/real.hh"
#include "hosq/detail/conversion/decimal/short_real.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/detail/conversion/temporal.hh"
#include "hosq/detail/direct_object.hh"
#include "hosq/detail/record_reserve.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/semantic_writer.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/dom.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/format/detail/quoted_output.hh"
#include "hosq/format/toml/detail/inline_keys.hh"
#include "hosq/format/toml/detail/table_layout.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::toml {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
  bool pretty = false;
};

namespace fast_doc_detail {

template <auto Config, std::size_t MaxOutput>
struct FastEmitter;

}

// TOML 1.0. Nested tables are inline by default. Pretty mode emits table headers.
/// Not thread-safe. Use a separate writer and output buffer per thread.
template <auto Config = 64, std::size_t MaxOutput = std::numeric_limits<std::size_t>::max()>
class Writer : public detail::SemanticWriter<Writer<Config, MaxOutput>, MaxOutput> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<WriterOptions, Config>();

 private:
  static constexpr std::size_t MaxDepth = options.max_depth;
  using Base = detail::SemanticWriter<Writer, MaxOutput>;

  struct Frame {
    bool array = false;
    bool root = false;
    bool key = true;
    std::size_t count = 0;
    std::array<std::string_view, 16> const_keys{};
    std::array<std::uint64_t, 16> compact_keys{};
    std::size_t const_key_count = 0;
    std::vector<std::string> small_keys;
    std::unordered_set<std::string> keys;

    void reset(bool is_array, bool is_root) noexcept;

    template <StringLiteral Name>
    auto insert_const_key() -> bool;

    auto insert_key(std::string_view k) -> bool;
  };

 public:
  explicit Writer(std::string& output);

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  // Encode only proven native fields into a bounded suffix. A row becomes
  // visible atomically; the normal writer diagnoses any unsupported row.
  template <class Row>
    requires(::hosq::detail::record_encode::is_record<Writer, Row, true>())
  void write_records(std::span<const Row> rows);

#endif

  template <class Row>
  [[nodiscard]] auto contains_record_output(std::span<const Row> rows) const noexcept -> bool;

  auto check_string_size(std::size_t n) -> bool;

  auto write_string(std::string_view value) -> bool;

  template <StringLiteral Name>
  HOSQ_ALWAYS_INLINE auto write_const_key() -> bool;

  template <std::integral T>
    requires(!std::same_as<T, bool>)
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  template <std::signed_integral T>
    requires(sizeof(T) <= sizeof(std::int64_t) &&
             MaxOutput == std::numeric_limits<std::size_t>::max())
  HOSQ_ALWAYS_INLINE auto write_number_array(std::span<const T> values) -> bool;

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  HOSQ_ALWAYS_INLINE auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_binary(BytesView) -> bool;

  auto write_semantic(LocalDateValue value) -> bool;

  auto write_semantic(LocalTimeValue value) -> bool;

  auto write_semantic(LocalDateTimeValue value) -> bool;

  auto write_semantic(OffsetDateTimeValue value) -> bool;

  auto write_semantic(InstantValue value) -> bool;

  auto write_dom(DomView dom) -> bool;

  template <class T>
  auto try_encode_document(const T& value) -> bool;

 private:
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  // Speculatively write within the reserved suffix. Return the number of
  // complete rows so the caller can continue at the first uncommitted row.
  template <std::size_t FixedBytes, class Row, std::size_t... I>
  HOSQ_ALWAYS_INLINE auto append_record_batch(std::span<const Row> rows,
                                              std::index_sequence<I...> fields) -> std::size_t;
#endif

  template <class F>
  using RecordField = std::remove_cvref_t<F>;

  template <class T>
  static consteval auto record_scalar_bound() -> std::size_t;

  template <class F>
  static consteval auto record_field_bound() -> std::size_t;

  template <class... F>
  static consteval auto unique_record_keys() -> bool;

  template <class T>
  static HOSQ_ALWAYS_INLINE auto append_record_scalar(char* cur, std::size_t& extra, const T& value)
      -> char*;

  template <class T>
  static HOSQ_ALWAYS_INLINE auto append_record_numbers(char* cur, std::size_t& extra, const T& value)
      -> char*;

  template <class T>
  static HOSQ_ALWAYS_INLINE auto append_record_field(char* cur, std::size_t& extra, const T& field,
                                                     const char* first_key) -> char*;

  template <class Row, std::size_t... I>
  static HOSQ_ALWAYS_INLINE auto append_record_fields(char* cur, std::size_t& extra, const Row& row,
                                                      const char* first_key,
                                                      std::index_sequence<I...>) -> char*;

  template <std::size_t Skip, std::size_t N>
  HOSQ_ALWAYS_INLINE auto append_fixed_bytes(const std::array<char, N>& literal) -> bool;

  static constexpr std::size_t kShortPlainBytes = 64;

  static HOSQ_ALWAYS_INLINE auto short_plain_ascii(std::string_view value) -> bool;

  static inline auto format_real(char* out, double value) -> char*;

  static HOSQ_ALWAYS_INLINE void decimal_pair(char* out, std::uint32_t v);

  static HOSQ_ALWAYS_INLINE void decimal_block4(char* out, std::uint32_t v);

  static HOSQ_ALWAYS_INLINE void decimal_block8(char* out, std::uint32_t v);

  static HOSQ_ALWAYS_INLINE auto first_decimal_block(char* out, std::uint32_t v) -> char*;

  static HOSQ_ALWAYS_INLINE auto leading_decimal4(char* out, std::uint32_t v) -> char*;

  // Separate the non-padded leading group from one or two fixed-width
  // 10^8 tails. Constant divisors are lowered by the target compiler.
  // Form the magnitude in unsigned space, including INT64_MIN.
  template <std::integral T>
  static HOSQ_ALWAYS_INLINE auto write_integer_digits(char* out, char*, T v) -> char*;

  auto append_toml_escaped(std::string_view value, std::size_t plain) -> bool;

  auto append_toml_quoted(std::string_view value) -> bool;

  auto write_string_unaliased(std::string_view value) -> bool;

  auto invalid_temporal() -> bool;

  auto write_temporal(std::string_view text) -> bool;

  friend Base;
  friend struct fast_doc_detail::FastEmitter<Config, MaxOutput>;

  HOSQ_ALWAYS_INLINE void write_structure(TokenType type);

  HOSQ_ALWAYS_INLINE auto before_value(TokenType type = TokenType::Scalar) -> bool;

  HOSQ_ALWAYS_INLINE auto after_value() -> bool;

  [[no_unique_address]] std::conditional_t<options.pretty, layout::Tables, layout::Inline> layout_;
  std::vector<Frame> frames_;
  std::size_t depth_ = 0;
  bool root_ = false;
};

}  // namespace hosq::toml

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<toml::Writer<D, O>> {
  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T&) noexcept -> std::size_t {
    if constexpr (O != std::numeric_limits<std::size_t>::max()) return 0;
    return n + n / 64 + 256;
  }

  using native_record_traits = WriterTraits;
  static constexpr Format format = Format::toml;
  static constexpr bool is_binary_format = false;

  template <StringLiteral Name>
  static HOSQ_ALWAYS_INLINE auto write_key(toml::Writer<D, O>& writer) -> bool;

  template <class T>
  static auto try_encode_document(toml::Writer<D, O>& writer, const T& value) -> bool;
};

static_assert(WriterConcept<toml::Writer<>>);

namespace ext {

template <auto D, std::size_t O>
struct EncodeDom<toml::Writer<D, O>> {
  auto operator()(DomView dom, toml::Writer<D, O>& writer) const -> bool;
};

}  // namespace ext

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<toml::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<toml::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::toml {

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::Frame::reset(bool is_array, bool is_root) noexcept {
  array = is_array;
  root = is_root;
  key = true;
  count = 0;
  const_key_count = 0;
  if (!small_keys.empty()) small_keys.clear();
  if (!keys.empty()) keys.clear();
}

template <auto Config, std::size_t MaxOutput>
template <StringLiteral Name>
auto Writer<Config, MaxOutput>::Frame::insert_const_key() -> bool {
  constexpr auto k = Name.view();
  constexpr auto code = []() -> std::uint64_t {
    constexpr auto text = Name.view();
    if (text.size() > 7) return std::uint64_t{0};
    auto packed = static_cast<std::uint64_t>(text.size() + 1) << 56;
    for (std::size_t i = 0; i < text.size(); ++i)
      packed |= std::uint64_t{static_cast<unsigned char>(text[i])} << (8 * i);
    return packed;
  }();
  if (keys.empty() && small_keys.empty()) [[likely]] {
    if constexpr (code != 0) {
      // With the size in the high byte this is an exact identity for
      // a key of up to seven bytes, not a hash or a sorted-key assumption.
      for (std::size_t i = 0; i < const_key_count; ++i)
        if (compact_keys[i] == code) return false;
    } else {
      for (std::size_t i = 0; i < const_key_count; ++i)
        if (const_keys[i] == k) return false;
    }
    if (const_key_count < const_keys.size()) [[likely]] {
      compact_keys[const_key_count] = code;
      const_keys[const_key_count++] = k;
      return true;
    }
    keys.reserve(32);
    for (std::size_t i = 0; i < const_key_count; ++i) keys.emplace(const_keys[i]);
    const_key_count = 0;
  }
  return insert_key(k);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::Frame::insert_key(std::string_view k) -> bool {
  if (keys.empty()) {
    for (std::size_t i = 0; i < const_key_count; ++i)
      if (const_keys[i] == k) return false;
    for (const auto& existing : small_keys)
      if (existing == k) return false;
    if (const_key_count + small_keys.size() < 16) {
      small_keys.emplace_back(k);
      return true;
    }
    keys.reserve(32);
    for (std::size_t i = 0; i < const_key_count; ++i) keys.emplace(const_keys[i]);
    const_key_count = 0;
    for (auto& existing : small_keys) keys.emplace(std::move(existing));
    small_keys.clear();
  }
  return keys.emplace(k).second;
}

template <auto Config, std::size_t MaxOutput>
inline Writer<Config, MaxOutput>::Writer(std::string& output) : Base(output) {}

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
template <auto Config, std::size_t MaxOutput>
template <class Row>
  requires(::hosq::detail::record_encode::is_record<Writer<Config, MaxOutput>, Row, true>())
void Writer<Config, MaxOutput>::write_records(std::span<const Row> rows) {
  using Fields = decltype(::hosq::detail::as_tuple(rows.front()));
  constexpr auto fixed = []<class... F>(std::type_identity<std::tuple<F...>>) -> auto {
    if constexpr ((record_field_bound<F>() && ...) && unique_record_keys<F...>())
      return std::size_t{4} + (std::size_t{0} + ... + record_field_bound<F>());
    else
      return std::size_t{0};
  }(std::type_identity<Fields>{});
  if (!::hosq::detail::encode_token(*this, TokenType::ArrayBegin)) return;
  if constexpr (!options.pretty && fixed != 0 &&
                MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (::hosq::detail::record_encode::starts_with_long_text(rows))
      ::hosq::detail::record_encode::reserve_record_hint(this->output_, rows, 6);
  }
  constexpr auto field_indices = std::make_index_sequence<std::tuple_size_v<Fields>>{};
  std::size_t index = 0;
  while (!rows.empty()) {
    if constexpr (!options.pretty && fixed != 0 &&
                  MaxOutput == std::numeric_limits<std::size_t>::max()) {
      if (MaxDepth - depth_ >= 2) {
        const auto count = append_record_batch<fixed>(rows, field_indices);
        if (count != 0) {
          frames_[depth_ - 1].count += count;
          index += count;
          rows = rows.subspan(count);
          continue;
        }
      }
    }
    // Only a committed row updates the frame. The ordinary writer handles
    // each unsupported row once, with its original offset and path.
    if (!hosq::encode_at(
            *this, [&]() -> auto { return PathSegment::element(index); },
            [&]() -> auto { return ::hosq::detail::encode_native_value(rows.front(), *this); }))
      return;
    ++index;
    rows = rows.subspan(1);
  }
  (void)::hosq::detail::encode_token(*this, TokenType::ArrayEnd);
}
#endif

template <auto Config, std::size_t MaxOutput>
template <class Row>
auto Writer<Config, MaxOutput>::contains_record_output(std::span<const Row> rows) const noexcept
    -> bool {
  return ::hosq::detail::record_encode::rows_contain_output(this->output_, rows);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::check_string_size(std::size_t n) -> bool {
  if (n > MaxOutput)
    return this->fail(ErrorCode::output_too_large, "TOML string exceeds output limit");
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready()) return false;
  if constexpr (!options.pretty && MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (value.size() <= kShortPlainBytes && depth_ != 0 &&
        (frames_[depth_ - 1].array || !frames_[depth_ - 1].key) && short_plain_ascii(value))
        [[likely]] {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
      auto& frame = frames_[depth_ - 1];
      const bool comma = frame.array && frame.count != 0;
      const auto old_size = this->output_.size();
      const auto suffix = value.size() + 2 + (comma ? 2U : 0U) + (frame.root ? 1U : 0U);
      if (suffix <= this->output_.capacity() - old_size && !this->aliases_output(value)) {
        this->output_.resize_and_overwrite(old_size + suffix,
                                           [&](char* data, std::size_t) noexcept -> std::size_t {
                                             auto* p = data + old_size;
                                             if (comma) {
                                               *p++ = ',';
                                               *p++ = ' ';
                                             }
                                             *p++ = '"';
                                             if (!value.empty()) {
                                               std::memcpy(p, value.data(), value.size());
                                               p += value.size();
                                             }
                                             *p++ = '"';
                                             if (frame.root) *p++ = '\n';
                                             return static_cast<std::size_t>(p - data);
                                           });
        frame.key = true;
        ++frame.count;
        return true;
      }
#endif
      // Copy into the final spelling before punctuation can reallocate an
      // output string overlapped by value. Prove ASCII and no escaping in
      // one scan, then append the complete string in one operation.
      // Every byte in the appended range is filled below.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
      std::array<char, kShortPlainBytes + 2> quoted{};
      quoted[0] = '"';
      if (!value.empty()) std::memcpy(quoted.data() + 1, value.data(), value.size());
      quoted[value.size() + 1] = '"';
      return before_value() && this->append({quoted.data(), value.size() + 2}) && after_value();
    }
  }
  if (!this->valid_string(value)) return false;
  if (this->aliases_output(value)) [[unlikely]] {
    const std::string copy(value);
    return write_string_unaliased(copy);
  }
  return write_string_unaliased(value);
}

template <auto Config, std::size_t MaxOutput>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_const_key() -> bool {
  constexpr auto view = Name.view();
  if constexpr (options.pretty) return write_string(view);
  if (!this->ready() || !check_string_size(view.size())) [[unlikely]]
    return false;
  if constexpr ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(view) != view.size())) {
    return this->fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if (depth_ != 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key) [[likely]] {
    auto& f = frames_[depth_ - 1];
    if (!f.template insert_const_key<Name>()) [[unlikely]]
      return this->fail(ErrorCode::duplicate_member, "duplicate TOML output key");
    constexpr bool plain = []() -> auto {
      constexpr auto v = Name.view();
      for (unsigned char c : v)
        if (c < 0x20 || c == '"' || c == '\\' || c == 0x7f) return false;
      return true;
    }();
    if constexpr (plain) {
      static constexpr auto kQuotedEq = []() -> auto {
        constexpr auto v = Name.view();
        std::array<char, v.size() + 7> buf{};
        buf[0] = ',';
        buf[1] = ' ';
        buf[2] = '"';
        for (std::size_t i = 0; i < v.size(); ++i) buf[3 + i] = v[i];
        buf[3 + v.size()] = '"';
        buf[4 + v.size()] = ' ';
        buf[5 + v.size()] = '=';
        buf[6 + v.size()] = ' ';
        return buf;
      }();
      if (!f.root && f.count) {
        if (!append_fixed_bytes<0>(kQuotedEq)) return false;
      } else if (!append_fixed_bytes<2>(kQuotedEq)) {
        return false;
      }
    } else {
      if (!f.root && f.count && !this->append(", ")) return false;
      if (!this->append_toml_quoted(view) || !this->append(" = ")) return false;
    }
    f.key = false;
    return true;
  }
  return write_string_unaliased(view);
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready()) [[unlikely]]
    return false;
  if constexpr (sizeof(T) > 8)
    return this->fail(ErrorCode::unsupported_type,
                      "TOML integers wider than 64 bits are unsupported");
  if constexpr (!std::is_signed_v<T>) {
    if (static_cast<std::uint64_t>(value) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return this->fail(ErrorCode::out_of_range, "TOML integers must fit int64");
  }
  if constexpr (!options.pretty && MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (depth_ != 0 && frames_[depth_ - 1].array &&
        this->output_.max_size() - this->output_.size() >= 32) {
      auto& f = frames_[depth_ - 1];
      std::array<char, 32> line{};
      char* begin = line.data();
      if (f.count != 0) {
        *begin++ = ',';
        *begin++ = ' ';
      }
      const auto end =
          std::to_chars(begin, line.data() + line.size(), static_cast<std::int64_t>(value)).ptr;
      this->output_.append(line.data(), static_cast<std::size_t>(end - line.data()));
      ++f.count;
      return true;
    }
  }
  std::array<char, 32> data{};
  const auto result =
      std::to_chars(data.data(), data.data() + data.size(), static_cast<std::int64_t>(value));
  return before_value() &&
         this->append({data.data(), static_cast<std::size_t>(result.ptr - data.data())}) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::signed_integral T>
  requires(sizeof(T) <= sizeof(std::int64_t) && MaxOutput == std::numeric_limits<std::size_t>::max())
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number_array(std::span<const T> values)
    -> bool {
  // Leave low headroom and invalid writer states on the regular path, whose
  // incremental bytes and element error paths are observable.
  constexpr std::size_t kElementBytes = std::numeric_limits<T>::digits10 + 4;
  constexpr std::size_t kFramingBytes = 8;
  const auto room = this->output_.max_size() - this->output_.size();
  if (depth_ == 0 || depth_ >= MaxDepth || room < kFramingBytes ||
      values.size() > (room - kFramingBytes) / kElementBytes) [[unlikely]] {
    if (!hosq::detail::encode_token(*this, TokenType::ArrayBegin)) return false;
    for (std::size_t i = 0; i < values.size(); ++i)
      if (!hosq::encode_at(
              *this, [&]() -> auto { return PathSegment::element(i); },
              [&]() -> auto { return write_number(values[i]); }))
        return false;
    return hosq::detail::encode_token(*this, TokenType::ArrayEnd);
  }

  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  const auto old_size = this->output_.size();
  const auto spare = this->output_.capacity() - old_size;
  const auto bound = values.size() * kElementBytes + 2;
  if (bound <= spare) {
    // The output buffer is already large enough. Fill one suffix and
    // commit its actual length: there is no staging memcpy or extra
    // reservation, and no per-item string size update.
    this->output_.resize_and_overwrite(
        old_size + bound,
        [old_size, values](char* data, std::size_t capacity) noexcept -> std::size_t {
          char* p = data + old_size;
          char* const end = data + capacity;
          *p++ = '[';
          if (!values.empty()) {
            p = write_integer_digits(p, end, values.front());
            for (const T value : values.subspan(1)) {
              *p++ = ',';
              *p++ = ' ';
              p = write_integer_digits(p, end, value);
            }
          }
          *p++ = ']';
          return static_cast<std::size_t>(p - data);
        });
    return after_value();
  }
#endif
  std::array<char, 768> buf{};
  char* p = buf.data();
  *p++ = '[';
  bool first = true;
  for (T value : values) {
    if (p > buf.data() + buf.size() - kElementBytes - 1) {
      this->output_.append(buf.data(), static_cast<std::size_t>(p - buf.data()));
      p = buf.data();
    }
    if (!first) {
      *p++ = ',';
      *p++ = ' ';
    }
    first = false;
    p = write_integer_digits(p, buf.data() + buf.size(), value);
  }
  *p++ = ']';
  this->output_.append(buf.data(), static_cast<std::size_t>(p - buf.data()));
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready()) [[unlikely]]
    return false;
  double converted{};
  if (!this->binary_double(value, converted)) return false;
  // Both formatters fill the exact prefix that we append.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<char, 128> data{};
  const auto* end = format_real(data.data(), converted);
  if (!end) return this->fail(ErrorCode::conversion_error, "cannot format TOML float");
  return before_value() &&
         this->append({data.data(), static_cast<std::size_t>(end - data.data())}) && after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  return this->ready() && before_value() && this->append(value ? "true" : "false") && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  if (!this->ready()) return false;
  return this->fail(ErrorCode::unsupported_type, "TOML 1.0 has no null value");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView) -> bool {
  if (!this->ready()) return false;
  return this->fail(ErrorCode::unsupported_type, "TOML 1.0 has no binary value");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(LocalDateValue value) -> bool {
  if (!this->ready()) return false;
  if (!detail::valid_date(value)) return invalid_temporal();
  return write_temporal(detail::format_local_date(value));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(LocalTimeValue value) -> bool {
  if (!this->ready()) return false;
  if (!detail::valid_time(value)) return invalid_temporal();
  return write_temporal(detail::format_local_time(value));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(LocalDateTimeValue value) -> bool {
  if (!this->ready()) return false;
  if (!detail::valid_local_datetime(value)) return invalid_temporal();
  return write_temporal(detail::format_local_datetime(value));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(OffsetDateTimeValue value) -> bool {
  if (!this->ready()) return false;
  if (!detail::valid_offset_datetime(value)) return invalid_temporal();
  return write_temporal(detail::format_offset_datetime(value));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(InstantValue value) -> bool {
  if (!this->ready()) return false;
  OffsetDateTimeValue offset;
  if (!detail::valid_instant(value) || !detail::instant_to_offset(value, offset))
    return invalid_temporal();
  return write_temporal(detail::format_offset_datetime(offset));
}

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
template <auto Config, std::size_t MaxOutput>
template <std::size_t FixedBytes, class Row, std::size_t... I>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_batch(
    std::span<const Row> rows, std::index_sequence<I...> fields) -> std::size_t {
  const auto start = this->output_.size();
  const auto target_bytes = std::min(rows.size(), std::size_t{64}) * (FixedBytes + 192);
  const auto room = ::hosq::detail::record_encode::record_batch_room(this->output_, target_bytes);
  std::size_t count = 0;
  const bool comma = frames_[depth_ - 1].count != 0;
  if (room >= FixedBytes) {
    this->output_.resize_and_overwrite(start + room, [&](char* data, std::size_t) noexcept -> auto {
      char* committed = data + start;
      const char* const end = committed + room;
      for (const Row& row : rows) {
        auto remain = static_cast<std::size_t>(end - committed);
        if (remain < FixedBytes) break;
        auto extra = remain - FixedBytes;
        auto* cur = committed;
        if (comma || count) {
          cur[0] = ',';
          cur[1] = ' ';
          cur += 2;
        }
        *cur++ = '{';
        const auto* first_key = cur;
        cur = append_record_fields(cur, extra, row, first_key, fields);
        if (!cur) break;
        *cur++ = '}';
        committed = cur;
        ++count;
      }
      return static_cast<std::size_t>(committed - data);
    });
  }
  return count;
}
#endif

template <auto Config, std::size_t MaxOutput>
template <class T>
consteval auto Writer<Config, MaxOutput>::record_scalar_bound() -> std::size_t {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>)
    return record_scalar_bound<typename T::value_type>();
  else if constexpr (std::same_as<T, std::string>)
    return 2;
  else if constexpr (std::same_as<T, bool>)
    return 5;
  else if constexpr (std::integral<T> && sizeof(T) <= 8)
    return std::numeric_limits<T>::digits10 + 3;
  else if constexpr (std::same_as<T, float> || std::same_as<T, double>)
    return 131;
  else
    return 0;
}

template <auto Config, std::size_t MaxOutput>
template <class F>
consteval auto Writer<Config, MaxOutput>::record_field_bound() -> std::size_t {
  using Field = RecordField<F>;
  constexpr auto name = Field::key_literal.view();
  for (const auto c : name)
    if (c < 0x20 || c >= 0x7f || c == '"' || c == '\\') return 0;
  constexpr auto bound =
      ::hosq::detail::record_encode::RecordNumbers<Writer, typename Field::value_type::encoder_type,
                                                   true>::value
          ? 2
          : record_scalar_bound<typename Field::value_type::storage_type>();
  return bound == 0 ? 0 : bound + name.size() + 7;
}

template <auto Config, std::size_t MaxOutput>
template <class... F>
consteval auto Writer<Config, MaxOutput>::unique_record_keys() -> bool {
  constexpr std::array<std::string_view, sizeof...(F)> names{RecordField<F>::key_literal.view()...};
  for (std::size_t i = 0; i < names.size(); ++i)
    for (std::size_t j = i + 1; j < names.size(); ++j)
      if (names[i] == names[j]) return false;
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_scalar(char* cur,
                                                                        std::size_t& extra,
                                                                        const T& value) -> char* {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
    return value ? append_record_scalar(cur, extra, *value) : nullptr;
  } else if constexpr (std::same_as<T, std::string>) {
    if (value.size() > extra) return nullptr;
    *cur++ = '"';
    // TOML basic strings use the same UTF-8 and escape policy as JSON.
    // A malformed value or a full window leaves the row uncommitted;
    // the ordinary writer then reports its original error and offset.
    using namespace ::hosq::detail::string_codec;
    const auto plain = copy_record_prefix(cur, value);
    cur += plain;
    extra -= plain;
    if (plain != value.size()) {
      const auto remaining = std::string_view(value.data() + plain, value.size() - plain);
      auto* next = (options.check_utf8
                        ? ::hosq::detail::string_codec::copy_record_escaped_tail
                        : ::hosq::detail::string_codec::copy_trusted_tail)(cur, remaining, extra);
      if (!next) return nullptr;
      extra -= static_cast<std::size_t>(next - cur);
      cur = next;
    }
    *cur++ = '"';
    return cur;
  } else if constexpr (std::same_as<T, bool>) {
    return value ? std::copy_n("true", 4, cur) : std::copy_n("false", 5, cur);
  } else if constexpr (std::integral<T> && sizeof(T) <= 8) {
    if constexpr (std::unsigned_integral<T> && sizeof(T) == 8)
      if (value > std::numeric_limits<std::int64_t>::max()) return nullptr;
    return write_integer_digits(cur, nullptr, value);
  } else if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
    return format_real(cur, static_cast<double>(value));
  } else {
    return nullptr;
  }
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_numbers(char* cur,
                                                                         std::size_t& extra,
                                                                         const T& value) -> char* {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
    return value ? append_record_numbers(cur, extra, *value) : nullptr;
  } else {
    using I = typename T::value_type;
    if constexpr (std::floating_point<I>) {
      constexpr std::size_t width = 130;
      if (value.size() > extra / width) return nullptr;
      *cur++ = '[';
      const char* const begin = cur;
      for (const auto item : value) {
        if (cur != begin) {
          cur[0] = ',';
          cur[1] = ' ';
          cur += 2;
        }
        cur = format_real(cur, static_cast<double>(item));
        if (!cur) return nullptr;
      }
      extra -= static_cast<std::size_t>(cur - begin);
      *cur++ = ']';
      return cur;
    } else if constexpr (!std::signed_integral<I>) {
      return nullptr;
    } else {
      constexpr auto width = std::numeric_limits<I>::digits10 + 4;
      if (value.size() > extra / width) return nullptr;
      *cur++ = '[';
      const char* const begin = cur;
      if (!value.empty()) {
        cur = write_integer_digits(cur, nullptr, value.front());
        for (const auto i : std::span(value).subspan(1)) {
          cur[0] = ',';
          cur[1] = ' ';
          cur = write_integer_digits(cur + 2, nullptr, i);
        }
      }
      extra -= static_cast<std::size_t>(cur - begin);
      *cur++ = ']';
      return cur;
    }
  }
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_field(char* cur, std::size_t& extra,
                                                                       const T& field,
                                                                       const char* first_key)
    -> char* {
  using F = RecordField<T>;
  constexpr auto name = F::key_literal.view();
  if constexpr (::hosq::detail::IsOmitAbsentField<F>::value)
    if (!(*field).has_value()) return cur;
  if (cur != first_key) {
    cur[0] = ',';
    cur[1] = ' ';
    cur += 2;
  }
  *cur++ = '"';
  cur = std::copy_n(name.data(), name.size(), cur);
  cur = std::copy_n("\" = ", 4, cur);
  if constexpr (::hosq::detail::record_encode::RecordNumbers<
                    Writer, typename F::value_type::encoder_type, true>::value)
    return append_record_numbers(cur, extra, *field);
  else
    return append_record_scalar(cur, extra, *field);
}

template <auto Config, std::size_t MaxOutput>
template <class Row, std::size_t... I>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_fields(
    char* cur, std::size_t& extra, const Row& row, const char* first_key, std::index_sequence<I...>)
    -> char* {
  const auto fields = ::hosq::detail::as_tuple(row);
  auto append = [&](const auto& field) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    cur = append_record_field(cur, extra, field, first_key);
    return cur != nullptr;
  };
  (void)(append(std::get<I>(fields)) && ...);
  return cur;
}

template <auto Config, std::size_t MaxOutput>
template <std::size_t Skip, std::size_t N>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_fixed_bytes(
    const std::array<char, N>& literal) -> bool {
  static_assert(Skip <= N);
  constexpr auto bytes = N - Skip;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    const auto old_size = this->output_.size();
    if (bytes <= this->output_.capacity() - old_size) {
      // The source is an independent, fixed-size compile-time key.
      // This lets the compiler emit fixed-width copies into the suffix.
      this->output_.resize_and_overwrite(
          old_size + bytes, [&literal, old_size](char* out, std::size_t) noexcept -> std::size_t {
            std::memcpy(out + old_size, literal.data() + Skip, bytes);
            return old_size + bytes;
          });
      return true;
    }
  }
#endif
  return this->append({literal.data() + Skip, bytes});
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::short_plain_ascii(std::string_view value)
    -> bool {
#if defined(__aarch64__) && defined(__ARM_NEON)
  while (value.size() >= 16) {
    uint8x16_t bytes;
    std::memcpy(&bytes, value.data(), sizeof(bytes));
    const auto non_printable =
        vorrq_u8(vcltq_u8(bytes, vdupq_n_u8(0x20)), vcgeq_u8(bytes, vdupq_n_u8(0x7f)));
    const auto escapes =
        vorrq_u8(vceqq_u8(bytes, vdupq_n_u8('"')), vceqq_u8(bytes, vdupq_n_u8('\\')));
    if (vmaxvq_u8(vorrq_u8(non_printable, escapes)) != 0) return false;
    value.remove_prefix(16);
  }
#endif
  for (const char byte : value)
    if (byte < 0x20 || byte >= 0x7f || byte == '"' || byte == '\\') return false;
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::format_real(char* out, double value) -> char* {
  if (auto* end = ::hosq::detail::write_short_real(out, value)) return end;
  // Use the same exact interval test as JSON for non-integral values.
  // Retain TOML spelling for whole values and non-finite numbers.
  if (std::trunc(value) != value) {
    if (auto* end = ::hosq::detail::real_format::try_write_fraction(out, out + 30, value))
      return end;
  }
  const auto result = std::to_chars(out, out + 30, value);
  if (result.ec != std::errc{}) return nullptr;
  char* end = result.ptr;
  // A non-integral binary64 value cannot roundtrip from an integer-only
  // decimal spelling. Only integral, finite values can need '.0'.
  if (std::isfinite(value) && std::trunc(value) == value &&
      (std::abs(value) < 10'000 ||
       std::string_view(out, static_cast<std::size_t>(end - out)).find_first_of("eE") ==
           std::string_view::npos)) {
    *end++ = '.';
    *end++ = '0';
  }
  return end;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::decimal_pair(char* out, std::uint32_t v) {
  std::memcpy(out, ::hosq::detail::decimal_digit_pairs.data() + v * std::size_t{2}, 2);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::decimal_block4(char* out, std::uint32_t v) {
  const auto high = v / 100;
  decimal_pair(out, high);
  decimal_pair(out + 2, v - high * 100);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::decimal_block8(char* out, std::uint32_t v) {
  const auto high = v / 10'000;
  decimal_block4(out, high);
  decimal_block4(out + 4, v - high * 10'000);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::first_decimal_block(char* out, std::uint32_t v)
    -> char* {
  if (v >= 10'000) {
    const auto high = v / 10'000;
    out = leading_decimal4(out, high);
    decimal_block4(out, v - high * 10'000);
    return out + 4;
  }
  return leading_decimal4(out, v);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::leading_decimal4(char* out, std::uint32_t v)
    -> char* {
  if (v >= 100) {
    const auto high = v / 100;
    if (high < 10) {
      *out++ = static_cast<char>('0' + high);
    } else {
      decimal_pair(out, high);
      out += 2;
    }
    decimal_pair(out, v - high * 100);
    return out + 2;
  }
  if (v < 10) {
    *out++ = static_cast<char>('0' + v);
    return out;
  }
  decimal_pair(out, v);
  return out + 2;
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_integer_digits(char* out, char*, T v)
    -> char* {
  using U = std::make_unsigned_t<T>;
  auto magnitude = static_cast<U>(v);
  if constexpr (std::signed_integral<T>) {
    if (v < 0) {
      *out++ = '-';
      magnitude = static_cast<U>(U{0} - magnitude);
    }
  }
  if constexpr (sizeof(T) <= 2) {
    return first_decimal_block(out, static_cast<std::uint32_t>(magnitude));
  }
  constexpr auto kBlock =
      std::conditional_t<(sizeof(U) <= 4), std::uint32_t, std::uint64_t>{100'000'000};
  if (magnitude < kBlock) return first_decimal_block(out, static_cast<std::uint32_t>(magnitude));

  const auto high = magnitude / kBlock;
  const auto tail = static_cast<std::uint32_t>(magnitude - high * kBlock);
  if constexpr (sizeof(T) <= 4) {
    out = leading_decimal4(out, static_cast<std::uint32_t>(high));
  } else if (high < kBlock) {
    out = first_decimal_block(out, static_cast<std::uint32_t>(high));
  } else {
    const auto leading = static_cast<std::uint32_t>(high / kBlock);
    out = leading_decimal4(out, leading);
    decimal_block8(out, static_cast<std::uint32_t>(high - leading * kBlock));
    out += 8;
  }
  decimal_block8(out, tail);
  return out + 8;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::append_toml_escaped(std::string_view value, std::size_t plain)
    -> bool {
  constexpr std::size_t kMaxStagedInput = 512;
  if (value.size() > kMaxStagedInput) return Base::append_quoted_string(value);
  // The caller has validated UTF-8 and ruled out aliasing. Stage the whole
  // fragment so an output-limit error leaves the same partial output.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<char, kMaxStagedInput * 6 + 2> scratch{};
  scratch[0] = '"';
  if (plain != 0) std::memcpy(scratch.data() + 1, value.data(), plain);
  auto* last = (options.check_utf8 ? ::hosq::detail::string_codec::copy_escaped_tail
                                   : ::hosq::detail::string_codec::copy_trusted_tail)(
      scratch.data() + 1 + plain, value.substr(plain), scratch.size() - plain - 2);
  if (!last) return Base::append_quoted_string(value);
  *last++ = '"';
  return this->append({scratch.data(), static_cast<std::size_t>(last - scratch.data())});
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::append_toml_quoted(std::string_view value) -> bool {
  for (std::size_t i = 0; i < value.size(); ++i) {
    const auto c = static_cast<unsigned char>(value[i]);
    if (c < 0x20 || c == '"' || c == '\\' || c == 0x7f) return append_toml_escaped(value, i);
  }
  if (!this->room(value.size() + 2)) return false;
  this->output_.push_back('"');
  this->output_.append(value);
  this->output_.push_back('"');
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string_unaliased(std::string_view value) -> bool {
  if (depth_ != 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key) {
    auto& f = frames_[depth_ - 1];
    if (!f.insert_key(value))
      return this->fail(ErrorCode::duplicate_member, "duplicate TOML output key");
    if constexpr (options.pretty) {
      const bool bare = !value.empty() &&
                        value.find_first_not_of(
                            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
                            std::string_view::npos;
      if (!(bare ? this->append(value) : this->append_toml_quoted(value))) return false;
    } else {
      if (!f.root && f.count && !this->append(", ")) return false;
      if (!this->append_toml_quoted(value) || !this->append(" = ")) return false;
    }
    f.key = false;
    return true;
  }
  return before_value() && this->append_toml_quoted(value) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::invalid_temporal() -> bool {
  return this->fail(ErrorCode::out_of_range, "invalid or unrepresentable TOML date/time");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_temporal(std::string_view text) -> bool {
  return before_value() && this->append(text) && after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) [[unlikely]] {
      this->fail(ErrorCode::depth_limit_exceeded, "TOML writer depth");
      return;
    }
    const bool array = type == TokenType::ArrayBegin;
    const bool root = depth_ == 0;
    if (root) {
      if (root_ || array) {
        this->fail(ErrorCode::unsupported_type, "TOML root must be one table");
        return;
      }
      if constexpr (options.pretty) layout_.begin(type, this->output_.size());
    } else if (!before_value(type) || (!options.pretty && !this->byte(array ? '[' : '{')))
      return;
    if (depth_ == frames_.size()) frames_.emplace_back();
    frames_[depth_++].reset(array, root);
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool array = type == TokenType::ArrayEnd;
    if (depth_ == 0 || frames_[depth_ - 1].array != array || (!array && !frames_[depth_ - 1].key))
        [[unlikely]] {
      this->fail(ErrorCode::invalid_state, "mismatched or incomplete TOML container");
      return;
    }
    const bool root = frames_[depth_ - 1].root;
    if (!options.pretty && !root && !this->byte(array ? ']' : '}')) return;
    --depth_;
    (void)after_value();
    return;
  }
  if (type == TokenType::End) {
    if (!root_ || depth_ != 0) [[unlikely]] {
      this->fail(ErrorCode::invalid_state, "unfinished TOML document");
      return;
    }
    this->finished_ = true;
    return;
  }
  this->fail(ErrorCode::invalid_token, "unexpected TOML writer token");
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::before_value(TokenType type) -> bool {
  if (depth_ == 0) [[unlikely]]
    return this->fail(ErrorCode::unsupported_type, "TOML root must be a table");
  const auto& f = frames_[depth_ - 1];
  if (!f.array && f.key) [[unlikely]]
    return this->fail(ErrorCode::type_mismatch, "TOML object key must be a string");
  if constexpr (options.pretty)
    layout_.begin(type, this->output_.size());
  else if (f.array && f.count)
    return this->append(", ");
  return true;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::after_value() -> bool {
  if constexpr (options.pretty) layout_.end(this->output_.size());
  if (depth_ == 0) {
    if constexpr (options.pretty) {
      if (!layout_.render(this->output_,
                          [this](std::string_view part) -> bool { return this->append(part); }))
        return false;
    }
    root_ = true;
    return true;
  }
  auto& f = frames_[depth_ - 1];
  f.key = true;
  ++f.count;
  if (!options.pretty && f.root) return this->byte('\n');
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_dom(DomView dom) -> bool {
  if constexpr (options.pretty || MaxOutput != std::numeric_limits<std::size_t>::max()) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  if (dom.empty() || !this->ready()) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  if (depth_ == 0 && (root_ || dom.kind() != DomKind::Object)) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  if (depth_ > 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const auto nodes = ::hosq::detail::DomInternalAccess::nodes(dom);
  const auto arena = ::hosq::detail::DomInternalAccess::arena(dom);
  if (this->aliases_output(arena)) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const std::size_t start = this->output_.size();

  // DOM strings are already decoded. Only escaping remains here.
  ::hosq::detail::QuotedOutput<false> buf{
      this->output_, start + arena.size() + (arena.size() >> 2) + nodes.size() * 8 + 64};

  if (depth_ > 0 && frames_[depth_ - 1].array && frames_[depth_ - 1].count > 0) {
    buf.ensure(2);
    buf.cur[0] = ',';
    buf.cur[1] = ' ';
    buf.cur += 2;
  }

  auto emit = [&](auto&& self, std::size_t idx, std::size_t cur_depth) -> bool {
    const auto& n = nodes[idx];
    switch (n.kind) {
      case DomKind::Bool:
        buf.ensure(8);
        if (n.aux != 0) {
          std::memcpy(buf.cur, "true", 4);
          buf.cur += 4;
        } else {
          std::memcpy(buf.cur, "false", 5);
          buf.cur += 5;
        }
        return true;
      case DomKind::Int64:
        buf.ensure(24);
        buf.cur = write_integer_digits(buf.cur, buf.cur + 24, std::bit_cast<std::int64_t>(n.bits()));
        return true;
      case DomKind::Uint64:
        if (n.bits() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
          return false;
        buf.ensure(24);
        buf.cur = write_integer_digits(buf.cur, buf.cur + 24, static_cast<std::int64_t>(n.bits()));
        return true;
      case DomKind::Double:
        buf.ensure(32);
        buf.cur = format_real(buf.cur, std::bit_cast<double>(n.bits()));
        return true;
      case DomKind::String:
        buf.write_string(::hosq::detail::DomInternalAccess::string_at(dom, n));
        return true;
      case DomKind::Array: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        buf.ensure(2);
        *buf.cur++ = '[';
        auto pos = ::hosq::detail::dom_first_child(n);
        std::uint32_t i = 0;
        // Avoid a recursive call per integer. Other elements still go through
        // the general writer, in sibling order, at the same depth.
        for (; pos != ::hosq::detail::kDomNullIdx && nodes[pos].kind == DomKind::Int64;
             pos = nodes[pos].next_sibling, ++i) {
          buf.ensure(22);
          if (i != 0) {
            buf.cur[0] = ',';
            buf.cur[1] = ' ';
            buf.cur += 2;
          }
          buf.cur =
              write_integer_digits(buf.cur, nullptr, std::bit_cast<std::int64_t>(nodes[pos].bits()));
        }
        for (; pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling, ++i) {
          if (i != 0) {
            buf.ensure(2);
            buf.cur[0] = ',';
            buf.cur[1] = ' ';
            buf.cur += 2;
          }
          if (!self(self, pos, cur_depth + 1)) return false;
        }
        buf.ensure(1);
        *buf.cur++ = ']';
        return true;
      }
      case DomKind::Object: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        const bool is_root = cur_depth == 0;
        if (!is_root) {
          buf.ensure(1);
          *buf.cur++ = '{';
        }
        // Store node indices, never borrowed views into restored strings.
        // Tiny maps use the populated prefix. Larger maps probe at most a
        // half-full table and always verify the complete key on a collision.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
        std::array<std::uint32_t, 128> slots;
        if (n.count > 16 && n.count <= 64) slots.fill(::hosq::detail::kDomNullIdx);
        std::uint64_t occupied = 0;
        std::unordered_set<std::string_view> large_keys;
        if (n.count > 64) large_keys.reserve(n.count);

        for (std::uint32_t k = ::hosq::detail::dom_first_child(n), i = 0;
             k != ::hosq::detail::kDomNullIdx; ++i) {
          const std::uint32_t v = nodes[k].next_sibling;
          if (nodes[k].kind != DomKind::String) [[unlikely]]
            return false;
          const auto key = ::hosq::detail::DomInternalAccess::string_at(dom, nodes[k]);
          if (n.count <= 16) {
            const auto bit = std::uint64_t{1}
                             << ((key.size() * 13 +
                                  (key.empty() ? 0u : static_cast<unsigned char>(key.front()))) &
                                 63);
            if (occupied & bit) {
              for (std::uint32_t j = 0; j < i; ++j)
                if (::hosq::detail::DomInternalAccess::string_at(dom, nodes[slots[j]]) == key)
                  return false;
            }
            occupied |= bit;
            slots[i] = k;
          } else if (n.count <= 64) {
            auto h = std::hash<std::string_view>{}(key) % slots.size();
            while (slots[h] != ::hosq::detail::kDomNullIdx) {
              if (::hosq::detail::DomInternalAccess::string_at(dom, nodes[slots[h]]) == key)
                return false;
              h = (h + 1) % slots.size();
            }
            slots[h] = k;
          } else {
            if (!large_keys.insert(key).second) [[unlikely]]
              return false;
          }
          if (!is_root && i != 0) {
            buf.ensure(2);
            buf.cur[0] = ',';
            buf.cur[1] = ' ';
            buf.cur += 2;
          }
          buf.write_string(key);
          buf.ensure(3);
          buf.cur[0] = ' ';
          buf.cur[1] = '=';
          buf.cur[2] = ' ';
          buf.cur += 3;
          if (!self(self, v, cur_depth + 1)) return false;
          if (is_root) {
            buf.ensure(1);
            *buf.cur++ = '\n';
          }
          k = nodes[v].next_sibling;
        }
        if (!is_root) {
          buf.ensure(1);
          *buf.cur++ = '}';
        }
        return true;
      }
      default:
        return false;
    }
  };

  if (!buf.finish(emit(emit, ::hosq::detail::DomInternalAccess::root(dom), depth_)))
    return ::hosq::detail::encode_dom_node(dom, *this);
  return after_value();
}

namespace fast_doc_detail {

constexpr auto accepts_key(std::string_view key) -> bool {
  return ::hosq::detail::string_codec::copyable_prefix<false>(key) == key.size();
}

template <class W>
using DirectObject = ::hosq::detail::DirectObject<W, accepts_key, /*AllowNull=*/false>;

template <auto Config, std::size_t MaxOutput>
struct FastEmitter {
  static constexpr auto options = Writer<Config, MaxOutput>::options;
  static constexpr std::size_t MaxDepth = options.max_depth;
  ::hosq::detail::QuotedOutput<options.check_utf8> buf;

  template <class T>
  static auto estimate_storage_size(const T& v) noexcept -> std::size_t {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::same_as<U, bool>) {
      return 6;
    } else if constexpr (std::integral<U>) {
      return 12;
    } else if constexpr (std::floating_point<U>) {
      return 20;
    } else if constexpr (std::same_as<U, std::string> || std::same_as<U, std::string_view>) {
      return v.size() + 4;
    } else if constexpr (::hosq::detail::is_specialization_v<U, std::optional>) {
      return v.has_value() ? estimate_storage_size(*v) : 0;
    } else if constexpr (::hosq::detail::is_writer_sequence_v<U>) {
      using Item = typename U::value_type;
      if constexpr (std::integral<Item>) {
        return v.size() * 14 + 2;
      } else if constexpr (std::floating_point<Item>) {
        return v.size() * 22 + 2;
      } else {
        std::size_t sum = 2;
        for (const auto& item : v) sum += estimate_storage_size(item) + 2;
        return sum;
      }
    } else if constexpr (::hosq::detail::ObjectSchemaT<U>) {
      return estimate_object_size(v);
    } else {
      return 8;
    }
  }

  template <class E>
  static auto estimate_elem_size(const typename E::storage_type& v) noexcept -> std::size_t {
    using Val = typename E::storage_type;
    if constexpr (::hosq::detail::IsMappingValue<Val>::value) {
      std::size_t sum = 2;
      for (const auto& [k, val] : v.entries()) sum += k.size() + val.size() + 9;
      return sum;
    } else {
      return estimate_storage_size(v);
    }
  }

  template <class T>
  static auto estimate_object_size(const T& obj) noexcept -> std::size_t {
    std::size_t sum = 2;
    std::apply(
        [&](const auto&... entry) -> void {
          ((sum += [&]() -> std::size_t {
             using Raw = std::remove_cvref_t<decltype(entry)>;
             if constexpr (::hosq::detail::IsOmitAbsentField<Raw>::value) {
               if (!(*entry).has_value()) return 0;
             }
             return Raw::key_literal.size() + 7 +
                    estimate_elem_size<typename Raw::value_type>(*entry);
           }()),
           ...);
        },
        ::hosq::detail::as_tuple(obj));
    return sum;
  }

  template <class T>
  HOSQ_ALWAYS_INLINE auto emit_storage(const T& v, std::size_t depth) -> bool {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::same_as<U, bool>) {
      buf.ensure(5);
      if (v) {
        std::memcpy(buf.cur, "true", 4);
        buf.cur += 4;
      } else {
        std::memcpy(buf.cur, "false", 5);
        buf.cur += 5;
      }
      return true;
    } else if constexpr (std::integral<U>) {
      if constexpr (!std::is_signed_v<U>) {
        if (static_cast<std::uint64_t>(v) >
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) [[unlikely]]
          return false;
      }
      buf.ensure(24);
      buf.cur = Writer<Config, MaxOutput>::write_integer_digits(buf.cur, buf.cur + 24, v);
      return true;
    } else if constexpr (std::floating_point<U>) {
      buf.ensure(36);
      buf.cur = Writer<Config, MaxOutput>::format_real(buf.cur, static_cast<double>(v));
      return true;
    } else if constexpr (std::same_as<U, std::string> || std::same_as<U, std::string_view>) {
      return buf.write_string(v);
    } else if constexpr (::hosq::detail::is_specialization_v<U, std::optional>) {
      if (!v.has_value()) return false;
      return emit_storage(*v, depth);
    } else if constexpr (::hosq::detail::is_writer_sequence_v<U>) {
      if (depth >= MaxDepth) [[unlikely]]
        return false;
      buf.ensure(2);
      *buf.cur++ = '[';
      for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) {
          buf.ensure(2);
          buf.cur[0] = ',';
          buf.cur[1] = ' ';
          buf.cur += 2;
        }
        if (!emit_storage(v[i], depth + 1)) return false;
      }
      buf.ensure(1);
      *buf.cur++ = ']';
      return true;
    } else if constexpr (::hosq::detail::IsMappingValue<U>::value) {
      if (depth >= MaxDepth) [[unlikely]]
        return false;
      if (!::hosq::toml::fast_doc_detail::distinct_inline_keys(v)) return false;
      buf.ensure(2);
      *buf.cur++ = '{';
      const auto& entries = v.entries();
      for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i != 0) {
          buf.ensure(2);
          buf.cur[0] = ',';
          buf.cur[1] = ' ';
          buf.cur += 2;
        }
        if (!buf.write_string(entries[i].first)) return false;
        buf.ensure(3);
        buf.cur[0] = ' ';
        buf.cur[1] = '=';
        buf.cur[2] = ' ';
        buf.cur += 3;
        if (!buf.write_string(entries[i].second)) return false;
      }
      buf.ensure(1);
      *buf.cur++ = '}';
      return true;
    } else if constexpr (::hosq::detail::ObjectSchemaT<U>) {
      return emit_object<false>(v, depth);
    } else {
      return false;
    }
  }

  template <bool Root, class T>
  HOSQ_ALWAYS_INLINE auto emit_object(const T& obj, std::size_t depth) -> bool {
    if (depth >= MaxDepth) [[unlikely]]
      return false;
    if constexpr (!Root) {
      buf.ensure(2);
      *buf.cur++ = '{';
    }
    bool has_field = false;
    auto emit_member = [&]<class Entry>(const Entry& entry) -> bool {
      using Raw = std::remove_cvref_t<Entry>;
      if constexpr (::hosq::detail::IsOmitAbsentField<Raw>::value) {
        if (!(*entry).has_value()) return true;
      }
      static constexpr auto key = Raw::key_literal;
      if constexpr (Root) {
        static constexpr auto prefix = []() -> auto {
          std::array<char, key.size() + 5> b{};
          b[0] = '"';
          std::copy_n(key.data(), key.size(), b.data() + 1);
          b[key.size() + 1] = '"';
          b[key.size() + 2] = ' ';
          b[key.size() + 3] = '=';
          b[key.size() + 4] = ' ';
          return b;
        }();
        buf.ensure(prefix.size());
        std::memcpy(buf.cur, prefix.data(), prefix.size());
        buf.cur += prefix.size();
        if (!emit_storage(*entry, depth + 1)) return false;
        buf.ensure(1);
        *buf.cur++ = '\n';
        return true;
      } else {
        static constexpr auto prefix = []() -> auto {
          std::array<char, key.size() + 7> b{};
          b[0] = ',';
          b[1] = ' ';
          b[2] = '"';
          std::copy_n(key.data(), key.size(), b.data() + 3);
          b[key.size() + 3] = '"';
          b[key.size() + 4] = ' ';
          b[key.size() + 5] = '=';
          b[key.size() + 6] = ' ';
          return b;
        }();
        buf.ensure(prefix.size());
        const std::size_t skip = has_field ? 0 : 2;
        std::memcpy(buf.cur, prefix.data() + skip, prefix.size() - skip);
        buf.cur += prefix.size() - skip;
        has_field = true;
        return emit_storage(*entry, depth + 1);
      }
    };
    const bool ok =
        std::apply([&](const auto&... entry) -> bool { return (emit_member(entry) && ...); },
                   ::hosq::detail::as_tuple(obj));
    if (!ok) return false;
    if constexpr (!Root) {
      buf.ensure(1);
      *buf.cur++ = '}';
    }
    return true;
  }
};

}  // namespace fast_doc_detail

template <auto Config, std::size_t MaxOutput>
template <class T>
inline auto Writer<Config, MaxOutput>::try_encode_document(const T& value) -> bool {
  constexpr bool is_single_record_array =
      ::hosq::detail::record_encode::is_single_record_array<Writer, T, true>();
  if constexpr (options.pretty || MaxOutput != std::numeric_limits<std::size_t>::max() ||
                is_single_record_array ||
                !fast_doc_detail::DirectObject<Writer>::template accepts<T>()) {
    return false;
  } else {
    if (!this->output_.empty() || !this->ready() || depth_ != 0 || root_) [[unlikely]]
      return false;
    using Emitter = fast_doc_detail::FastEmitter<Config, MaxOutput>;
    // Keep the hot cursor and end pointer together. A paired load
    // straddling a page boundary stalls every field of a large array.
    alignas(2 * sizeof(char*))
        Emitter emitter{.buf = {this->output_, value, Emitter::template estimate_object_size<T>}};
    if (!emitter.buf.finish(emitter.template emit_object<true>(value, 0))) [[unlikely]]
      return false;
    root_ = true;
    return true;
  }
}

}  // namespace hosq::toml

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto WriterTraits<toml::Writer<D, O>>::write_key(toml::Writer<D, O>& writer)
    -> bool {
  return writer.template write_const_key<Name>();
}

template <auto D, std::size_t O>
template <class T>
auto WriterTraits<toml::Writer<D, O>>::try_encode_document(toml::Writer<D, O>& writer,
                                                           const T& value) -> bool {
  return writer.try_encode_document(value);
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<toml::Writer<D, O>>::operator()(DomView dom, toml::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
