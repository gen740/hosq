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
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "hosq/bytes_view.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/conversion/decimal/integer.hh"
#include "hosq/detail/conversion/decimal/short_real.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/detail/direct_output.hh"
#include "hosq/detail/record_reserve.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/semantic_writer.hh"
#include "hosq/dom.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/mapping_value.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::yaml {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
  std::size_t indent_width = 2;
};

// YAML 1.2 block writer. Emits clean block mappings/sequences with space
// indentation and flow {} / [] for empty containers.
/// Not thread-safe. Use a separate writer and output buffer per thread.
template <auto Config = 64, std::size_t MaxOutput = std::numeric_limits<std::size_t>::max()>
class Writer : public ::hosq::detail::SemanticWriter<Writer<Config, MaxOutput>, MaxOutput> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<WriterOptions, Config>();

 private:
  static constexpr std::size_t MaxDepth = options.max_depth;
  static_assert(options.indent_width > 0 &&
                    (!MaxDepth ||
                     options.indent_width <= std::numeric_limits<std::size_t>::max() / MaxDepth),
                "YAML indent_width must be positive and fit at maximum depth");
  using Base = ::hosq::detail::SemanticWriter<Writer, MaxOutput>;

  struct Frame {
    bool array;
    bool key;
    std::size_t count;
    std::size_t indent;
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

  auto try_write_string_mapping(const MappingValue<std::string_view, std::string_view>& value)
      -> bool;
  auto write_string(std::string_view value) -> bool;

  template <StringLiteral Name>
  HOSQ_ALWAYS_INLINE auto write_const_key() -> bool;

  template <std::integral T>
    requires(!std::same_as<T, bool>)
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  template <class T>
    requires((std::integral<T> || std::same_as<T, float> || std::same_as<T, double>) &&
             !std::same_as<T, bool> && sizeof(T) <= 8 &&
             MaxOutput == std::numeric_limits<std::size_t>::max())
  auto write_number_array(std::span<const T> values) -> bool;

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_binary(BytesView) -> bool;

  auto write_dom(DomView dom) -> bool;

 private:
  friend struct ::hosq::WriterTraits<Writer>;

  template <class T>
  auto try_stage_document(const T& value) -> bool;

  template <class T>
  static auto stage_object(char* cur, const char* end, std::size_t indent, const T& value) -> char*;

  friend Base;

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  // Speculatively write within the reserved suffix. Return the number of
  // complete rows so the caller can continue at the first uncommitted row.
  template <class Row, std::size_t... I>
  HOSQ_ALWAYS_INLINE auto append_record_batch(std::span<const Row> rows,
                                              std::index_sequence<I...> fields) -> std::size_t;
#endif

  template <class T>
  static consteval auto supports_native_record_value() -> bool;

  template <class F>
  static consteval auto supports_native_record_field() -> bool;

  // Includes the newline and up to 31 spaces. Reserve at least 32 bytes.
  // A fixed-width store avoids a
  // variable-length memcpy for each member and sequence item; surplus spaces
  // are immediately overwritten or lie beyond the committed suffix.
  static HOSQ_ALWAYS_INLINE auto write_line_prefix(char* cur, std::size_t indent) -> char*;

  template <class T>
  static HOSQ_ALWAYS_INLINE auto append_record_value(char* cur, const char* end, std::size_t indent,
                                                     const T& v) -> char*;

  template <class F>
  static HOSQ_ALWAYS_INLINE auto append_record_member(char* cur, const char* end, std::size_t indent,
                                                      const F& f) -> char*;

  template <class Row, std::size_t... I>
  static HOSQ_ALWAYS_INLINE auto append_record_fields(char* cur, const char* end, std::size_t indent,
                                                      const Row& row, std::index_sequence<I...>)
      -> char*;

  // The shortest binary64 spelling fits in 24 bytes, plus our real suffix.
  static auto format_real(char* out, double value) -> char*;

  static auto ascii_without_escapes(std::string_view text) noexcept -> bool;

  static constexpr auto is_safe_plain_key(std::string_view s) noexcept -> bool;

  auto append_indent(std::size_t spaces) -> bool;

  auto prepare_member_prefix(Frame& f) -> bool;

  auto append_yaml_quoted(std::string_view value) -> bool;

  auto write_string_unaliased(std::string_view value, bool plain_key) -> bool;

  auto before_scalar() -> bool;

  auto after_scalar() -> bool;

  void write_structure(TokenType type);

  // Each push initializes all four members.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<Frame, MaxDepth> frames_;
  std::size_t depth_ = 0;
  bool root_ = false;
};

}  // namespace hosq::yaml

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<yaml::Writer<D, O>> {
  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T& value) noexcept -> std::size_t {
    if constexpr (O != std::numeric_limits<std::size_t>::max()) return 0;
    if constexpr (std::same_as<T, Dom>) {
      // Long text needs little additional indentation per source byte.
      const auto count = ::hosq::detail::DomInternalAccess::nodes(value.view()).size();
      return n + std::min(count, n / 16) * 4 + 256;
    }
    // A block-style writer expands nested sequences and compact keys.
    if constexpr (::hosq::detail::ObjectSchemaT<T>) {
      using Fields = decltype(::hosq::detail::as_tuple(std::declval<const T&>()));
      if constexpr (std::tuple_size_v<Fields> == 1) return n + n / 32 + 256;
    }
    return n + n / 4 + 256;
  }

  template <class T>
  static auto try_encode_document(yaml::Writer<D, O>& w, const T& value) -> bool {
    return w.try_stage_document(value);
  }

  using native_record_traits = WriterTraits;
  using native_record_views = WriterTraits;

  static auto try_write_string_mapping(yaml::Writer<D, O>& w,
                                       const MappingValue<std::string_view, std::string_view>& value)
      -> bool {
    return w.try_write_string_mapping(value);
  }

  static constexpr Format format = Format::yaml;
  static constexpr bool is_binary_format = false;

  template <StringLiteral Name>
  static auto write_key(yaml::Writer<D, O>& writer) -> bool;
};

static_assert(WriterConcept<yaml::Writer<>>);

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<yaml::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<yaml::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

template <auto D, std::size_t O>
struct EncodeDom<yaml::Writer<D, O>> {
  auto operator()(DomView dom, yaml::Writer<D, O>& writer) const -> bool;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::yaml {

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::try_stage_document(const T& value) -> bool {
  // A miss publishes no bytes. Replay through the ordinary encoder for
  // error offsets, field paths, and the exact partial output.
  constexpr auto levels = std::min<std::size_t>(4, MaxDepth);
  if constexpr (options.indent_width != 2 ||
                !::hosq::detail::semantic_record::can_stage_object<Writer, T, levels>()) {
    return false;
  } else {
    if (depth_ || root_ || !this->output_.empty() || !this->ready()) return false;
    // Stage into the written prefix only.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<char, 1024> storage;
    // Each key starts with a newline. Drop the first and add a final one.
    char* start = storage.data();
    auto* cur = stage_object(start, start + storage.size() - 1, 0, value);
    if (!cur || static_cast<std::size_t>(cur - start) > MaxOutput) return false;
    *cur++ = '\n';
    this->output_.append(start + 1, static_cast<std::size_t>(cur - start - 1));
    root_ = true;
    this->finished_ = true;
    return true;
  }
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::stage_object(char* cur, const char* end, std::size_t indent,
                                             const T& value) -> char* {
  auto append = [&](const auto& field) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    using F = std::remove_cvref_t<decltype(field)>;
    using V = typename F::value_type::storage_type;
    constexpr auto key = F::key_literal.view();
    if constexpr (!is_safe_plain_key(key)) return false;
    if (static_cast<std::size_t>(end - cur) < 64 + key.size()) return false;
    cur = write_line_prefix(cur, indent);
    cur = std::copy_n(key.data(), key.size(), cur);
    *cur++ = ':';
    if constexpr (::hosq::detail::ObjectSchemaT<V>) {
      cur = stage_object(cur, end, indent + 2, *field);
    } else if constexpr (std::same_as<V, std::span<const std::string_view>>) {
      if ((*field).empty()) cur = std::copy_n(" []", 3, cur);
      for (auto text : *field) {
        if (end - cur < 64) return false;
        cur = write_line_prefix(cur, indent + 2);
        *cur++ = '-';
        cur = append_record_value(cur, end, indent + 2, text);
        if (!cur) return false;
      }
    } else {
      cur = append_record_value(cur, end, indent, *field);
    }
    return cur != nullptr;
  };
  auto fields = ::hosq::detail::as_tuple(value);
  if (!std::apply([&](const auto&... f) -> bool { return (append(f) && ...); }, fields))
    return nullptr;
  return cur;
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
  constexpr auto valid = []<class... F>(std::type_identity<std::tuple<F...>>) -> auto {
    return (supports_native_record_field<F>() && ...);
  }(std::type_identity<Fields>{});
  if (!::hosq::detail::encode_token(*this, TokenType::ArrayBegin)) return;
  if constexpr (options.indent_width == 2 && valid &&
                MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (rows.size() >= 128 || ::hosq::detail::record_encode::starts_with_long_text(rows))
      ::hosq::detail::record_encode::reserve_record_hint(this->output_, rows,
                                                         6 + frames_[depth_ - 1].indent);
  }
  constexpr auto field_indices = std::make_index_sequence<std::tuple_size_v<Fields>>{};
  std::size_t index = 0;
  while (!rows.empty()) {
    if constexpr (options.indent_width == 2 && valid &&
                  MaxOutput == std::numeric_limits<std::size_t>::max()) {
      if (MaxDepth - depth_ >= 2 && frames_[depth_ - 1].indent <= 24) {
        const auto count = append_record_batch(rows, field_indices);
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
    return this->fail(ErrorCode::output_too_large, "YAML string exceeds output limit");
  return true;
}

template <auto Config, std::size_t MaxOutput>
[[gnu::noinline]] auto Writer<Config, MaxOutput>::try_write_string_mapping(
    const MappingValue<std::string_view, std::string_view>& value) -> bool {
  if constexpr (options.indent_width != 2) return false;
  // Stage a small block mapping. Unsupported keys, invalid text and tight
  // limits replay through the normal writer with the original path.
  if (!depth_ || depth_ >= MaxDepth || value.empty() || !this->ready()) return false;
  const auto& frame = frames_[depth_ - 1];
  if (frame.array || frame.key || frame.indent > 24) return false;
  const auto indent = frame.indent + 2;
  // Stage into the written prefix only.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<char, 4096> scratch;
  auto* cur = scratch.data();
  const auto* end = cur + scratch.size();
  for (const auto& [k, v] : value.entries()) {
    const auto room = static_cast<std::size_t>(end - cur);
    if (room < 64 || k.size() > room - 64 || !is_safe_plain_key(k)) return false;
    cur = write_line_prefix(cur, indent);
    cur = std::copy_n(k.data(), k.size(), cur);
    *cur++ = ':';
    cur = append_record_value(cur, end, indent, v);
    if (!cur) return false;
  }
  const auto n = static_cast<std::size_t>(cur - scratch.data());
  auto& out = this->output_;
  if (n > std::min(MaxOutput, out.max_size()) - out.size()) return false;
  out.append(scratch.data(), n);
  return after_scalar();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready() || !check_string_size(value.size())) return false;
  const bool key = depth_ != 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key;
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    // A bounded printable-ASCII check covers both UTF-8 and escaping.
    constexpr std::size_t kQuotedSize = 64;
    if (!key && value.size() <= kQuotedSize - 2 && !this->aliases_output(value) &&
        ascii_without_escapes(value)) {
      std::array<char, kQuotedSize> line{};
      line[0] = '"';
      if (!value.empty()) std::memcpy(line.data() + 1, value.data(), value.size());
      line[value.size() + 1] = '"';
      return before_scalar() && this->append({line.data(), value.size() + 2}) && after_scalar();
    }
  }
  // The plain-key grammar accepts only ASCII.
  const bool plain_key = key && is_safe_plain_key(value);
  if (!plain_key && !this->valid_string(value)) return false;
  if (this->aliases_output(value)) [[unlikely]] {
    const std::string copy(value);
    return write_string_unaliased(copy, plain_key);
  }
  return write_string_unaliased(value, plain_key);
}

template <auto Config, std::size_t MaxOutput>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_const_key() -> bool {
  constexpr auto view = Name.view();
  if (!this->ready() || !check_string_size(view.size())) [[unlikely]]
    return false;
  if constexpr ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(view) != view.size())) {
    return this->fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if (depth_ != 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key) [[likely]] {
    auto& f = frames_[depth_ - 1];
    if constexpr (is_safe_plain_key(view) && view.size() <= 32 &&
                  MaxOutput == std::numeric_limits<std::size_t>::max()) {
      constexpr std::string_view kIndent = "\n                ";
      if (f.indent <= kIndent.size() - 1 && (f.count > 0 || depth_ > 1) &&
          this->output_.max_size() - this->output_.size() >= f.indent + view.size() + 2) [[likely]] {
        std::array<char, kIndent.size() + view.size() + 1> line{};
        std::memcpy(line.data(), kIndent.data(), kIndent.size());
        const auto offset = f.indent + 1;
        std::memcpy(line.data() + offset, view.data(), view.size());
        line[offset + view.size()] = ':';
        // On the first growth leave room for following fields. Documents
        // fitting the small-string buffer still need no allocation.
        auto& out = this->output_;
        const auto width = offset + view.size() + 1;
        if (out.capacity() < 64 && width > out.capacity() - out.size()) out.reserve(256);
        out.append(line.data(), width);
        f.key = false;
        return true;
      }
    }
    if (!prepare_member_prefix(f)) return false;
    if constexpr (is_safe_plain_key(view)) {
      static constexpr auto kKeyColon = []() -> auto {
        constexpr auto v = Name.view();
        std::array<char, v.size() + 1> buf{};
        for (std::size_t i = 0; i < v.size(); ++i) buf[i] = v[i];
        buf[v.size()] = ':';
        return buf;
      }();
      if (!this->append({kKeyColon.data(), kKeyColon.size()})) return false;
    } else {
      if (!this->append_quoted_string(view) || !this->byte(':')) return false;
    }
    f.key = false;
    return true;
  }
  return write_string_unaliased(view, false);
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready()) [[unlikely]]
    return false;
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max() && sizeof(T) <= 8) {
    if (depth_ != 0 && frames_[depth_ - 1].array) {
      auto& f = frames_[depth_ - 1];
      constexpr std::size_t kMaxIndent = 32;
      std::array<char, kMaxIndent + 35> line{};
      if (f.indent <= kMaxIndent && this->output_.max_size() - this->output_.size() >= line.size()) {
        char* next = line.data();
        if (f.count > 0 || depth_ > 1) {
          *next++ = '\n';
          std::memset(next, ' ', f.indent);
          next += f.indent;
        }
        *next++ = '-';
        *next++ = ' ';
        const auto res = std::to_chars(next, line.data() + line.size(), value);
        this->output_.append(line.data(), static_cast<std::size_t>(res.ptr - line.data()));
        ++f.count;
        return true;
      }
    }
  }
  if (!before_scalar()) [[unlikely]]
    return false;
  if constexpr (sizeof(T) > 8)
    return this->fail(ErrorCode::unsupported_type,
                      "YAML integers wider than 64 bits are unsupported");
  std::array<char, 32> buf{};
  const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
  return this->append({buf.data(), static_cast<std::size_t>(res.ptr - buf.data())}) &&
         after_scalar();
}

template <auto Config, std::size_t MaxOutput>
template <class T>
  requires((std::integral<T> || std::same_as<T, float> || std::same_as<T, double>) &&
           !std::same_as<T, bool> && sizeof(T) <= 8 &&
           MaxOutput == std::numeric_limits<std::size_t>::max())
auto Writer<Config, MaxOutput>::write_number_array(std::span<const T> values) -> bool {
  if (!this->ready()) return false;
  write_structure(TokenType::ArrayBegin);
  if (!this->ready()) return false;
  auto& frame = frames_[depth_ - 1];
  constexpr std::size_t kMaxIndent = 32;
  constexpr std::size_t kMaxDigits = std::floating_point<T> ? 32 : 20;
  constexpr std::size_t kMaxLine = kMaxIndent + 3 + kMaxDigits;
  const std::size_t available = this->output_.max_size() - this->output_.size();
  if (frame.indent > kMaxIndent || values.size() > available / kMaxLine) {
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!write_number(values[i])) {
        this->append_error_parent(PathSegment::element(i));
        return false;
      }
    }
  } else if (!values.empty()) {
    // Format the first root item separately. Every subsequent line uses
    // the same prefix, so its dispatch and width are invariant.
    std::array<char, kMaxIndent + 3> prefix{};
    prefix[0] = '\n';
    std::memset(prefix.data() + 1, ' ', frame.indent);
    const std::size_t prefix_size = frame.indent + 3;
    prefix[prefix_size - 2] = '-';
    prefix[prefix_size - 1] = ' ';
    const bool root = depth_ == 1;
    constexpr std::size_t kShortCopy = 16;
    constexpr std::size_t kDigits = std::floating_point<T> ? 32
                                                           : std::numeric_limits<T>::digits10 +
                                                                 (std::signed_integral<T> ? 2 : 1);
    const auto write_digits = [](char* at, T value) -> auto {
      if constexpr (std::floating_point<T>) {
        return format_real(at, static_cast<double>(value));
      } else if constexpr (std::signed_integral<T>) {
        using U = std::make_unsigned_t<T>;
        // Reserve the sign column, reusing it for the leading digit of a
        // nonnegative number. The magnitude always fits without that column.
        const bool negative = value < 0;
        const auto bits = static_cast<U>(value);
        const auto magnitude = negative ? static_cast<U>(0 - bits) : bits;
        *at = '-';
        at += negative;
        if constexpr (sizeof(T) >= 4) return ::hosq::detail::decimal_integer::write(at, magnitude);
        return std::to_chars(at, at + (kDigits - 1), magnitude).ptr;
      } else {
        if constexpr (sizeof(T) >= 4) return ::hosq::detail::decimal_integer::write(at, value);
        return std::to_chars(at, at + kDigits, value).ptr;
      }
    };
    const auto write_lines = [&]<bool Short, bool Buffered>(char* at, char* end) -> auto {
      const std::size_t line_size = prefix_size + kDigits;
      const std::size_t stride_bound = Short && line_size < kShortCopy ? kShortCopy : line_size;
      auto rest = values;
      char* const chunk = at;
      if (root) {
        std::memcpy(at, prefix.data() + 1, prefix_size - 1);
        at += prefix_size - 1;
        at = write_digits(at, rest.front());
        rest = rest.subspan(1);
      }
      for (T value : rest) {
        if constexpr (Buffered) {
          if (std::cmp_less(end - at, stride_bound)) {
            this->output_.append(chunk, static_cast<std::size_t>(at - chunk));
            at = chunk;
          }
        }
        if constexpr (Short)
          std::memcpy(at, prefix.data(), kShortCopy);
        else
          std::memcpy(at, prefix.data(), prefix_size);
        at += prefix_size;
        at = write_digits(at, value);
      }
      return at;
    };
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    const auto ahead = this->output_.capacity() - this->output_.size();
    // Reuse existing spare capacity. Do not allocate for a pessimistic
    // maximum when the numbers might be much shorter.
    const auto direct_line_bound = std::max(kShortCopy, prefix_size + kDigits);
    // resize_and_overwrite invalidates views into the string. An aliased
    // view stays on the existing buffered path.
    if (values.size() <= ahead / direct_line_bound &&
        !this->aliases_output({::hosq::detail::char_data(values.data()), 1})) {
      const auto offset = this->output_.size();
      this->output_.resize_and_overwrite(
          offset + values.size() * direct_line_bound,
          [&](char* out, std::size_t size) noexcept -> auto {
            char* const at =
                prefix_size <= kShortCopy
                    ? write_lines.template operator()<true, false>(out + offset, out + size)
                    : write_lines.template operator()<false, false>(out + offset, out + size);
            return static_cast<std::size_t>(at - out);
          });
    } else
#endif
    {
      std::array<char, 512> chunk{};
      char* const at = prefix_size <= kShortCopy ? write_lines.template operator()<true, true>(
                                                       chunk.data(), chunk.data() + chunk.size())
                                                 : write_lines.template operator()<false, true>(
                                                       chunk.data(), chunk.data() + chunk.size());
      this->output_.append(chunk.data(), static_cast<std::size_t>(at - chunk.data()));
    }
    frame.count = values.size();
  }
  write_structure(TokenType::ArrayEnd);
  return this->ready();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_scalar()) [[unlikely]]
    return false;
  double converted = 0.0;
  if (!this->binary_double(value, converted)) return false;
  std::array<char, 32> buf{};
  const char* end = format_real(buf.data(), converted);
  return this->append({buf.data(), static_cast<std::size_t>(end - buf.data())}) && after_scalar();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  return this->ready() && before_scalar() && this->append(value ? "true" : "false") &&
         after_scalar();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  return this->ready() && before_scalar() && this->append("null") && after_scalar();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView) -> bool {
  if (!this->ready()) return false;
  return this->fail(ErrorCode::unsupported_type, "YAML writer does not encode raw binary values");
}

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
template <auto Config, std::size_t MaxOutput>
template <class Row, std::size_t... I>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_batch(
    std::span<const Row> rows, std::index_sequence<I...> fields) -> std::size_t {
  const auto start = this->output_.size();
  const auto target_bytes = std::min(rows.size(), std::size_t{64}) * std::size_t{256};
  const auto room = ::hosq::detail::record_encode::record_batch_room(this->output_, target_bytes);
  std::size_t count = 0;
  const auto& frame = frames_[depth_ - 1];
  const bool newline = frame.count != 0 || depth_ > 1;
  if (room >= 64) {
    this->output_.resize_and_overwrite(start + room, [&](char* data, std::size_t) noexcept -> auto {
      char* committed = data + start;
      const char* const end = committed + room;
      for (const Row& row : rows) {
        if (end - committed < 64) break;
        auto* cur = committed;
        if (newline || count) cur = write_line_prefix(cur, frame.indent);
        *cur++ = '-';
        const auto* start_fields = cur;
        cur = append_record_fields(cur, end, frame.indent + 2, row, fields);
        if (!cur) break;
        if (cur == start_fields) cur = std::copy_n(" {}", 3, cur);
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
consteval auto Writer<Config, MaxOutput>::supports_native_record_value() -> bool {
  if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view> ||
                std::same_as<T, bool>)
    return true;
  else if constexpr (std::integral<T>)
    return sizeof(T) <= 8;
  else if constexpr (std::floating_point<T>)
    return std::same_as<T, float> || std::same_as<T, double>;
  else if constexpr (requires { typename T::value_type; })
    return supports_native_record_value<typename T::value_type>();
  else
    return false;
}

template <auto Config, std::size_t MaxOutput>
template <class F>
consteval auto Writer<Config, MaxOutput>::supports_native_record_field() -> bool {
  using Field = std::remove_cvref_t<F>;
  return is_safe_plain_key(Field::key_literal.view()) &&
         supports_native_record_value<typename Field::value_type::storage_type>();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_line_prefix(char* cur, std::size_t indent)
    -> char* {
  static constexpr std::string_view prefix = "\n                                ";
  std::memcpy(cur, prefix.data(), 32);
  return cur + 1 + indent;
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_value(char* cur, const char* end,
                                                                       std::size_t indent,
                                                                       const T& v) -> char* {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>)
    return v ? append_record_value(cur, end, indent, *v) : nullptr;
  else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>) {
    *cur++ = ' ';
    *cur++ = '"';
    auto room = static_cast<std::size_t>(end - cur - 1);
    if (v.size() > room) return nullptr;
    using namespace ::hosq::detail::string_codec;
    auto n = !options.check_utf8 && v.size() >= 256 ? 0 : copy_record_prefix(cur, v);
    cur += n;
    if (n != v.size()) {
      cur = (options.check_utf8 ? ::hosq::detail::string_codec::copy_record_escaped_tail
                                : ::hosq::detail::string_codec::copy_trusted_tail)(
          cur, std::string_view(v.data() + n, v.size() - n), room - n);
      if (!cur) return nullptr;
    }
    *cur++ = '"';
    return cur;
  } else if constexpr (std::same_as<T, bool>) {
    return v ? std::copy_n(" true", 5, cur) : std::copy_n(" false", 6, cur);
  } else if constexpr (std::integral<T> || std::floating_point<T>) {
    *cur++ = ' ';
    if constexpr (std::integral<T>)
      return ::hosq::detail::decimal_integer::write(cur, v);
    else
      return format_real(cur, static_cast<double>(v));
  } else {
    if (v.empty()) return std::copy_n(" []", 3, cur);
    const auto bound = indent + 2 + 4 + 32;
    if (v.size() > static_cast<std::size_t>(end - cur) / bound) return nullptr;
    for (const auto x : v) {
      cur = write_line_prefix(cur, indent + 2);
      *cur++ = '-';
      *cur++ = ' ';
      if constexpr (std::integral<typename T::value_type>)
        cur = ::hosq::detail::decimal_integer::write(cur, x);
      else
        cur = format_real(cur, static_cast<double>(x));
    }
    return cur;
  }
}

template <auto Config, std::size_t MaxOutput>
template <class F>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_member(char* cur, const char* end,
                                                                        std::size_t indent,
                                                                        const F& f) -> char* {
  using Field = std::remove_cvref_t<F>;
  if constexpr (::hosq::detail::IsOmitAbsentField<Field>::value)
    if (!(*f).has_value()) return cur;
  constexpr auto key = Field::key_literal.view();
  if (static_cast<std::size_t>(end - cur) < 64 + key.size()) return nullptr;
  cur = write_line_prefix(cur, indent);
  cur = std::copy_n(key.data(), key.size(), cur);
  *cur++ = ':';
  return append_record_value(cur, end, indent, *f);
}

template <auto Config, std::size_t MaxOutput>
template <class Row, std::size_t... I>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_fields(char* cur, const char* end,
                                                                        std::size_t indent,
                                                                        const Row& row,
                                                                        std::index_sequence<I...>)
    -> char* {
  auto fields = ::hosq::detail::as_tuple(row);
  auto append = [&](const auto& field) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    cur = append_record_member(cur, end, indent, field);
    return cur != nullptr;
  };
  (void)(append(std::get<I>(fields)) && ...);
  return cur;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::format_real(char* out, double value) -> char* {
  if (auto* end = ::hosq::detail::write_short_real(out, value)) return end;
  if (!std::isfinite(value)) [[unlikely]] {
    if (std::isnan(value)) return std::copy_n(".nan", 4, out);
    if (std::signbit(value)) *out++ = '-';
    return std::copy_n(".inf", 4, out);
  }
  char* const end = std::to_chars(out, out + 30, value).ptr;
  const char* first = out + (*out == '-');
  // Scientific notation places either the decimal point or the exponent
  // immediately after the first digit. Fixed fractional spellings already
  // have a decimal point, so neither case needs scanning for punctuation.
  if (end - first >= 2) {
    if (first[1] == '.') return end;
    if (first[1] == 'e' || first[1] == 'E') {
      char* exponent = out + (first - out) + 1;
      std::memmove(exponent + 2, exponent, static_cast<std::size_t>(end - exponent));
      exponent[0] = '.';
      exponent[1] = '0';
      return end + 2;
    }
  }
  if (std::trunc(value) != value) return end;
  *end = '.';
  end[1] = '0';
  return end + 2;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::ascii_without_escapes(std::string_view text) noexcept
    -> bool {
  constexpr auto kHigh = 0x8080808080808080ULL;
  constexpr auto kOnes = 0x0101010101010101ULL;
  const auto has_zero = [](std::uint64_t word) -> auto {
    return ((word - kOnes) & ~word & kHigh) != 0;
  };
  while (text.size() >= 8) {
    std::uint64_t word{};
    std::memcpy(&word, text.data(), 8);
    if ((word & kHigh) || ((word - 0x2020202020202020ULL) & kHigh) || ((word + kOnes) & kHigh) ||
        has_zero(word ^ 0x2222222222222222ULL) || has_zero(word ^ 0x5c5c5c5c5c5c5c5cULL))
      return false;
    text.remove_prefix(8);
  }
  for (const unsigned char c : text)
    if (c < 0x20 || c >= 0x7f || c == '"' || c == '\\') return false;
  return true;
}

template <auto Config, std::size_t MaxOutput>
constexpr auto Writer<Config, MaxOutput>::is_safe_plain_key(std::string_view s) noexcept -> bool {
  if (s.empty()) return false;
  if (s.size() <= std::string_view("false").size() &&
      (s == "true" || s == "false" || s == "null" || s == "True" || s == "False" || s == "Null" ||
       s == "TRUE" || s == "FALSE" || s == "NULL" || s == "~" || s == "yes" || s == "no" ||
       s == "Yes" || s == "No" || s == "YES" || s == "NO" || s == "on" || s == "off" || s == "On" ||
       s == "Off" || s == "ON" || s == "OFF" || s == "y" || s == "n" || s == "Y" || s == "N"))
    return false;
  const auto first = static_cast<unsigned char>(s.front());
  if (!((first >= 'a' && first <= 'z') || (first >= 'A' && first <= 'Z') || first == '_'))
    return false;
  s.remove_prefix(1);
  for (unsigned char c : s) {
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
          c == '-' || c == '.'))
      return false;
  }
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::append_indent(std::size_t spaces) -> bool {
  if (spaces == 0) return true;
  if (!this->room(spaces)) return false;
  this->output_.append(spaces, ' ');
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::prepare_member_prefix(Frame& f) -> bool {
  return (f.count == 0 && depth_ <= 1) || (this->byte('\n') && append_indent(f.indent));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::append_yaml_quoted(std::string_view value) -> bool {
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    // Validation and alias handling are complete. Use the shared SIMD
    // escape scanner rather than staging each byte separately.
    auto& out = this->output_;
    const auto room = out.max_size() - out.size();
    if (room >= 2 && value.size() <= (room - 2) / 6) {
      out.push_back('"');
      ::hosq::detail::string_codec::append_escaped_body(out, value);
      out.push_back('"');
      return true;
    }
  }
  return this->append_quoted_string(value);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string_unaliased(std::string_view value, bool plain_key)
    -> bool {
  if (depth_ != 0 && !frames_[depth_ - 1].array && frames_[depth_ - 1].key) {
    auto& f = frames_[depth_ - 1];
    if (!prepare_member_prefix(f)) return false;
    if (plain_key) {
      if (!this->append(value)) return false;
    } else {
      if (!append_yaml_quoted(value)) return false;
    }
    if (!this->byte(':')) return false;
    f.key = false;
    return true;
  }
  return before_scalar() && append_yaml_quoted(value) && after_scalar();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::before_scalar() -> bool {
  if (depth_ == 0) {
    if (root_) return this->fail(ErrorCode::invalid_state, "YAML root already written");
    return true;
  }
  auto& f = frames_[depth_ - 1];
  if (!f.array) {
    if (f.key) return prepare_member_prefix(f);
    return this->byte(' ');
  }
  if (f.count > 0 || depth_ > 1) {
    if (!this->byte('\n') || !append_indent(f.indent)) return false;
  }
  return this->append("- ");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::after_scalar() -> bool {
  if (depth_ == 0) {
    root_ = true;
    return true;
  }
  auto& f = frames_[depth_ - 1];
  if (!f.array) {
    if (f.key) {
      if (!this->byte(':')) return false;
      f.key = false;
      return true;
    }
    f.key = true;
  }
  ++f.count;
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) {
      this->fail(ErrorCode::depth_limit_exceeded, "YAML writer depth");
      return;
    }
    const bool array = type == TokenType::ArrayBegin;
    std::size_t indent = 0;
    if (depth_ == 0) {
      if (root_) {
        this->fail(ErrorCode::invalid_state, "YAML root already written");
        return;
      }
    } else {
      auto& parent = frames_[depth_ - 1];
      if (!parent.array) {
        if (parent.key) {
          this->fail(ErrorCode::type_mismatch, "YAML mapping key must be a string");
          return;
        }
        indent = parent.indent + options.indent_width;
      } else {
        if (parent.count > 0 || depth_ > 1) {
          if (!this->byte('\n') || !append_indent(parent.indent)) return;
        }
        if (!this->byte('-')) return;
        indent = parent.indent + options.indent_width;
      }
    }
    frames_[depth_++] = Frame{array, true, 0, indent};
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool array = type == TokenType::ArrayEnd;
    if (depth_ == 0 || frames_[depth_ - 1].array != array || (!array && !frames_[depth_ - 1].key)) {
      this->fail(ErrorCode::invalid_state, "mismatched or incomplete YAML container");
      return;
    }
    const auto frame = frames_[--depth_];
    if (frame.count == 0) {
      if (depth_ > 0 && !this->byte(' ')) return;
      if (!this->append(array ? "[]" : "{}")) return;
    }
    (void)after_scalar();
    return;
  }
  if (type == TokenType::End) {
    if (depth_ != 0 || !root_) {
      this->fail(ErrorCode::invalid_state, "unfinished YAML document");
      return;
    }
    if (!this->output_.empty() && this->output_.back() != '\n') {
      if (!this->byte('\n')) return;
    }
    this->finished_ = true;
    return;
  }
  this->fail(ErrorCode::invalid_token, "unexpected YAML writer token");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_dom(DomView dom) -> bool {
  if constexpr (options.indent_width != 2 || MaxOutput != std::numeric_limits<std::size_t>::max()) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  if (dom.empty() || !this->ready() || depth_ != 0 || root_) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const auto nodes = ::hosq::detail::DomInternalAccess::nodes(dom);
  const auto arena = ::hosq::detail::DomInternalAccess::arena(dom);
  if (this->aliases_output(arena)) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const std::size_t start = this->output_.size();

  struct DomBuf : ::hosq::detail::DirectOutput {
    using DirectOutput::DirectOutput;

    void begin_line(std::size_t spaces, std::size_t extra = 0) {
      ensure(std::max<std::size_t>(32, 1 + spaces + extra));
      if (spaces < 32) {
        cur = Writer::write_line_prefix(cur, spaces);
      } else {
        *cur++ = '\n';
        std::memset(cur, ' ', spaces);
        cur += spaces;
      }
    }

    void write_string(std::string_view s) {
      const char* p = s.data();
      const char* const s_end = p + s.size();
      ensure(s.size() + 68);
      *cur++ = '"';
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
      const auto check16 = [](uint8x16_t v) noexcept -> uint8x16_t {
        return vorrq_u8(vorrq_u8(vcltq_u8(v, vdupq_n_u8(0x20)), vceqq_u8(v, vdupq_n_u8('"'))),
                        vorrq_u8(vceqq_u8(v, vdupq_n_u8('\\')), vceqq_u8(v, vdupq_n_u8(0x7f))));
      };
#endif
      static constexpr auto kEscTable = []() -> std::array<char, 256> {
        std::array<char, 256> t{};
        for (int i = 0; i < 0x20; ++i) t[static_cast<std::size_t>(i)] = 1;
        t[0x7f] = 1;
        t['"'] = '"';
        t['\\'] = '\\';
        t['\b'] = 'b';
        t['\t'] = 't';
        t['\n'] = 'n';
        t['\f'] = 'f';
        t['\r'] = 'r';
        return t;
      }();
      const auto copy_unescaped = [&]() -> void {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
        while (s_end - p >= 64) {
          const auto* sp = ::hosq::detail::byte_data(p);
          auto* dp = ::hosq::detail::byte_data(cur);
          const uint8x16_t v0 = vld1q_u8(sp);
          const uint8x16_t v1 = vld1q_u8(sp + 16);
          const uint8x16_t v2 = vld1q_u8(sp + 32);
          const uint8x16_t v3 = vld1q_u8(sp + 48);
          vst1q_u8(dp, v0);
          vst1q_u8(dp + 16, v1);
          vst1q_u8(dp + 32, v2);
          vst1q_u8(dp + 48, v3);
          const uint8x16_t s0 = check16(v0);
          const uint8x16_t s1 = check16(v1);
          const uint8x16_t s2 = check16(v2);
          const uint8x16_t s3 = check16(v3);
          const uint8x16_t any = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
          if (vmaxvq_u8(any) != 0) [[unlikely]] {
            std::size_t pos = 0;
            if (vmaxvq_u8(s0) != 0)
              pos = ::hosq::detail::string_codec::first_special_byte(s0);
            else if (vmaxvq_u8(s1) != 0)
              pos = 16 + ::hosq::detail::string_codec::first_special_byte(s1);
            else if (vmaxvq_u8(s2) != 0)
              pos = 32 + ::hosq::detail::string_codec::first_special_byte(s2);
            else
              pos = 48 + ::hosq::detail::string_codec::first_special_byte(s3);
            p += pos;
            cur += pos;
            return;
          }
          p += 64;
          cur += 64;
        }
        while (s_end - p >= 16) {
          const uint8x16_t v = vld1q_u8(::hosq::detail::byte_data(p));
          vst1q_u8(::hosq::detail::byte_data(cur), v);
          const uint8x16_t special = check16(v);
          if (vmaxvq_u8(special) != 0) [[unlikely]] {
            const auto pos = ::hosq::detail::string_codec::first_special_byte(special);
            p += pos;
            cur += pos;
            return;
          }
          p += 16;
          cur += 16;
        }
#elif defined(__SSE2__)
        while (s_end - p >= 16) {
          std::memcpy(cur, p, 16);
          const auto flags = ::hosq::detail::string_codec::scan_plain_utf8_block(p);
          if (flags != 0) [[unlikely]] {
            const auto pos = ::hosq::detail::string_codec::first_special_byte(flags);
            p += pos;
            cur += pos;
            return;
          }
          p += 16;
          cur += 16;
        }
#endif
        while (p < s_end) {
          const auto c = static_cast<unsigned char>(*p);
          if (kEscTable[c] != 0) [[unlikely]]
            return;
          *cur++ = static_cast<char>(c);
          ++p;
        }
      };
      copy_unescaped();
      if (p == s_end) {
        *cur++ = '"';
        return;
      }
      ensure(static_cast<std::size_t>(s_end - p) * 6 + 68);
      while (p < s_end) {
        const auto c = static_cast<unsigned char>(*p);
        const char esc = kEscTable[c];
        if (esc != 0) {
          ++p;
          if (esc != 1) [[likely]] {
            cur[0] = '\\';
            cur[1] = esc;
            cur += 2;
          } else {
            cur += ::hosq::detail::string_codec::write_escape(cur, c);
          }
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
          while (s_end - p >= 16) {
            const uint8x16_t v = vld1q_u8(::hosq::detail::byte_data(p));
            vst1q_u8(::hosq::detail::byte_data(cur), v);
            const uint8x16_t special = check16(v);
            if (vmaxvq_u8(special) != 0) {
              const auto pos = ::hosq::detail::string_codec::first_special_byte(special);
              p += pos;
              cur += pos;
              break;
            }
            p += 16;
            cur += 16;
          }
#endif
        } else {
          *cur++ = static_cast<char>(c);
          ++p;
        }
      }
      *cur++ = '"';
    }
  };

  DomBuf buf{this->output_, start + arena.size() + nodes.size() * 8 + 64};

  auto emit_scalar = [&](const ::hosq::detail::DomNode& n) -> bool {
    switch (n.kind) {
      case DomKind::Null:
        buf.ensure(4);
        std::memcpy(buf.cur, "null", 4);
        buf.cur += 4;
        return true;
      case DomKind::Bool:
        buf.ensure(5);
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
        buf.cur =
            ::hosq::detail::decimal_integer::write(buf.cur, std::bit_cast<std::int64_t>(n.bits()));
        return true;
      case DomKind::Uint64:
        buf.ensure(24);
        buf.cur =
            ::hosq::detail::decimal_integer::write(buf.cur, static_cast<std::uint64_t>(n.bits()));
        return true;
      case DomKind::Double:
        buf.ensure(32);
        buf.cur = format_real(buf.cur, std::bit_cast<double>(n.bits()));
        return true;
      case DomKind::String:
        buf.write_string(::hosq::detail::DomInternalAccess::string_at(dom, n));
        return true;
      default:
        return false;
    }
  };

  auto emit = [&](auto&& self, std::size_t idx, std::size_t cur_depth, std::size_t indent) -> bool {
    const auto& n = nodes[idx];
    if (n.kind == DomKind::Array) {
      if (cur_depth >= MaxDepth) [[unlikely]]
        return false;
      if (n.count == 0) {
        buf.ensure(3);
        if (cur_depth > 0) *buf.cur++ = ' ';
        buf.cur[0] = '[';
        buf.cur[1] = ']';
        buf.cur += 2;
        return true;
      }
      for (std::uint32_t pos = ::hosq::detail::dom_first_child(n), i = 0;
           pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling, ++i) {
        // Reserve the existing line prefix, dash and numeric bound together.
        const auto& value = nodes[pos];
        if (indent <= 30 && (i > 0 || cur_depth > 0) &&
            (value.kind == DomKind::Int64 || value.kind == DomKind::Double)) {
          buf.begin_line(indent, 35);
          *buf.cur++ = '-';
          *buf.cur++ = ' ';
          if (value.kind == DomKind::Int64)
            buf.cur = ::hosq::detail::decimal_integer::write(
                buf.cur, std::bit_cast<std::int64_t>(value.bits()));
          else
            buf.cur = format_real(buf.cur, std::bit_cast<double>(value.bits()));
          continue;
        }
        if (i > 0 || cur_depth > 0) buf.begin_line(indent);
        const auto& elem = nodes[pos];
        if (elem.kind == DomKind::Array || elem.kind == DomKind::Object) {
          buf.ensure(1);
          *buf.cur++ = '-';
          if (!self(self, pos, cur_depth + 1, indent + 2)) return false;
        } else {
          buf.ensure(2);
          buf.cur[0] = '-';
          buf.cur[1] = ' ';
          buf.cur += 2;
          if (!emit_scalar(elem)) return false;
        }
      }
      return true;
    }
    if (n.kind == DomKind::Object) {
      if (cur_depth >= MaxDepth) [[unlikely]]
        return false;
      if (n.count == 0) {
        buf.ensure(3);
        if (cur_depth > 0) *buf.cur++ = ' ';
        buf.cur[0] = '{';
        buf.cur[1] = '}';
        buf.cur += 2;
        return true;
      }
      for (std::uint32_t k = ::hosq::detail::dom_first_child(n), i = 0;
           k != ::hosq::detail::kDomNullIdx; ++i) {
        if (i > 0 || cur_depth > 0) buf.begin_line(indent);
        const std::uint32_t v = nodes[k].next_sibling;
        if (nodes[k].kind != DomKind::String) [[unlikely]]
          return false;
        const auto key = ::hosq::detail::DomInternalAccess::string_at(dom, nodes[k]);
        if (is_safe_plain_key(key)) {
          buf.ensure(key.size() + 2);
          std::memcpy(buf.cur, key.data(), key.size());
          buf.cur += key.size();
        } else {
          buf.write_string(key);
        }
        buf.ensure(2);
        *buf.cur++ = ':';
        const auto& val = nodes[v];
        if (val.kind == DomKind::Array || val.kind == DomKind::Object) {
          if (!self(self, v, cur_depth + 1, indent + 2)) return false;
        } else {
          *buf.cur++ = ' ';
          if (!emit_scalar(val)) return false;
        }
        k = nodes[v].next_sibling;
      }
      return true;
    }
    return emit_scalar(n);
  };

  if (!buf.finish(emit(emit, ::hosq::detail::DomInternalAccess::root(dom), 0, 0)))
    return ::hosq::detail::encode_dom_node(dom, *this);
  root_ = true;
  return true;
}

}  // namespace hosq::yaml

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
auto WriterTraits<yaml::Writer<D, O>>::write_key(yaml::Writer<D, O>& writer) -> bool {
  return writer.template write_const_key<Name>();
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<yaml::Writer<D, O>>::operator()(DomView dom, yaml::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
