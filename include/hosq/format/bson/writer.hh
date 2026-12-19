#pragma once

#include <array>
#include <charconv>
#include <cstring>
#include <new>
#include <string_view>
#include <utility>

#include "hosq/bytes_view.hh"
#include "hosq/detail/binary_map_text.hh"
#include "hosq/detail/buffered_binary_writer.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/conversion/temporal.hh"
#include "hosq/detail/direct_output.hh"
#include "hosq/detail/record_reserve.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/semantic_writer.hh"
#include "hosq/dom.hh"
#include "hosq/format/bson/detail/array_index.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/mapping_value.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::bson {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
  bool shortest_numbers = false;
};

/// Not thread-safe. Use a separate writer and output buffer per thread.
template <auto Config = 64, std::size_t MaxOutput = 0x7fffffffULL>
class Writer
    : public ::hosq::detail::BufferedBinaryWriter<Writer<Config, MaxOutput>, MaxOutput, true> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<WriterOptions, Config>();

 private:
  static constexpr std::size_t MaxDepth = options.max_depth;
  using Base = ::hosq::detail::BufferedBinaryWriter<Writer, MaxOutput, true>;
  using SemanticBase = ::hosq::detail::SemanticWriter<Writer, MaxOutput>;
  using Base::buf_;
  using Base::buf_len_;
  using Base::fail_flushed;
  using Base::flush;
  using Base::has_room;
  using Base::logical_size;
  using Base::put_byte;
  using Base::put_bytes;
  using Base::put_bytes_slow;

  enum class FrameState : std::uint8_t { array, key, dynamic_value, static_value };

  struct Frame {
    std::size_t start;
    FrameState state;
    const char* key_data;
    // Static values store a key length. Array frames store the next index.
    std::size_t index_or_length;
  };

 public:
  explicit Writer(std::string& output);

  template <class Row>
  [[nodiscard]] auto contains_record_output(std::span<const Row> rows) const noexcept -> bool;

  template <class Row>
    requires(!Writer::options.shortest_numbers &&
             ::hosq::detail::record_encode::is_record<Writer, Row, true>())
  void write_records(std::span<const Row> rows);

  auto check_string_size(std::size_t n) -> bool;

  template <class Text>
    requires(std::same_as<Text, std::string> || std::same_as<Text, std::string_view>)
  auto try_write_string_mapping(const MappingValue<Text, Text>& value) -> bool;
  auto write_string(std::string_view value) -> bool;

  template <StringLiteral Name>
  HOSQ_ALWAYS_INLINE auto write_const_key() -> bool;

  template <std::integral T>
    requires(!std::same_as<T, bool>)
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  // Fuse signed integer and real arrays into staging without changing
  // error/partial output behavior: before any mutation, prove that the whole
  // array and its parent prefix fit. Boundary cases use the normal writer.
  template <class T>
    requires(std::same_as<T, double> || std::same_as<T, float>)
  auto try_write_real_array(std::span<const T> values) -> bool {
    return try_write_fixed_array(values);
  }

  template <std::signed_integral T>
    requires(sizeof(T) <= 8)
  auto try_write_signed_array(std::span<const T> values) -> bool {
    if constexpr (options.shortest_numbers && sizeof(T) > 4) return false;
    return try_write_fixed_array(values);
  }

  template <std::integral T>
    requires(!std::same_as<T, bool> && sizeof(T) <= 8)
  HOSQ_ALWAYS_INLINE auto write_number_array(std::span<const T> values) -> bool;

  HOSQ_ALWAYS_INLINE auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_semantic(const InstantValue& value) -> bool;

  auto write_semantic(const Decimal128Value& value) -> bool;

  auto write_semantic(const ObjectIdValue& value) -> bool;

  auto write_semantic(const BsonTimestampValue& value) -> bool;

  auto write_binary(BytesView value) -> bool;

  auto write_binary(BytesView value, std::uint8_t subtype) -> bool;

  auto write_dom(DomView dom) -> bool;

 private:
  friend struct ::hosq::WriterTraits<Writer>;

  template <class T>
  auto try_stage_document(const T& value) -> bool;

  template <class T>
  static auto stage_object(char* cur, const char* end, const T& value) -> char*;

  friend SemanticBase;

  void write_structure(TokenType type);

  // Each BSON array element stores a marker, a NUL, and its decimal index.
  // Account for whole digit bands rather than visiting array elements.
  static auto add_indices(std::size_t& bytes, std::size_t n, std::size_t payload) noexcept -> bool;

  static auto add_size(std::size_t& bytes, std::size_t amount) noexcept -> bool;

  template <class T>
  static auto add_record_value_size(std::size_t& bytes, const T& v) noexcept -> bool;

  template <class F>
  static auto add_record_field_size(std::size_t& bytes, const F& f) noexcept -> bool;

  template <class Row>
  [[gnu::noinline]] void reserve_for_record_array(std::span<const Row> rows);

  template <class T>
  static HOSQ_ALWAYS_INLINE auto append_record_value(char* marker, char* cur, const char* end,
                                                     const T& v) -> char*;

  template <class F>
  static HOSQ_ALWAYS_INLINE auto append_record_member(char* cur, const char* end, const F& f)
      -> char*;

  template <class Row>
  static auto append_record(char* cur, const char* end, std::size_t index, const Row& row) -> char*;

  // Publish only complete records. The ordinary writer still owns the
  // output prefix and diagnostics when any field declines the fast path.
  template <class Row>
  auto try_stage_record(const Row& row) -> bool;

  template <class Row>
  [[gnu::noinline]] auto try_append_rows_in_reserved_output(std::span<const Row> rows) -> bool;

  static void store_le32(char* dst, std::uint32_t v) noexcept;

  static void store_le64(char* dst, std::uint64_t v) noexcept;

  auto put_le32(std::uint32_t v) -> bool;

  auto put_le64(std::uint64_t v) -> bool;

  HOSQ_ALWAYS_INLINE auto put_short_prefix(unsigned marker, const char* key, std::size_t size)
      -> bool;

  template <class T>
  static constexpr auto indexed_bytes(std::size_t n) -> std::size_t;

  template <class T>
  static HOSQ_ALWAYS_INLINE void write_fixed_payload(char* dst, std::span<const T> values);

  template <class T>
  auto try_write_fixed_array(std::span<const T> values) -> bool;

  template <class T>
  [[gnu::noinline]] auto try_write_large_array(std::span<const T> values) -> bool;

  template <std::signed_integral T>
  auto try_write_indexed_signed_array(std::span<const T> values) -> bool;

  HOSQ_ALWAYS_INLINE auto prefix(unsigned marker) -> bool;

  auto prefix_unstaged(unsigned marker) -> bool;

  auto after_value() -> bool;

  std::array<Frame, MaxDepth> frames_;
  std::size_t depth_ = 0;
  std::string dynamic_key_;
  bool root_ = false;
};

}  // namespace hosq::bson

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<bson::Writer<D, O>> {
  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T&) noexcept -> std::size_t {
    if constexpr (O != 0x7fffffffULL) return 0;
    return n + 256;
  }

  template <class T>
  static auto try_encode_document(bson::Writer<D, O>& w, const T& value) -> bool {
    if constexpr (bson::Writer<D, O>::options.shortest_numbers) return false;
    return w.try_stage_document(value);
  }

  using native_record_traits = WriterTraits;
  using native_record_views = WriterTraits;
  static constexpr Format format = Format::bson;
  static constexpr bool is_binary_format = true;

  template <class Text>
    requires(std::same_as<Text, std::string> || std::same_as<Text, std::string_view>)
  static auto try_write_string_mapping(bson::Writer<D, O>& w, const MappingValue<Text, Text>& value)
      -> bool {
    return w.try_write_string_mapping(value);
  }

  template <StringLiteral Name>
  static HOSQ_ALWAYS_INLINE auto write_key(bson::Writer<D, O>& writer) -> bool;
};

static_assert(WriterConcept<bson::Writer<>>);

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<bson::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<bson::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

template <auto D, std::size_t O>
struct EncodeDom<bson::Writer<D, O>> {
  auto operator()(DomView dom, bson::Writer<D, O>& writer) const -> bool;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::bson {

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::try_stage_document(const T& value) -> bool {
  // A miss publishes no bytes. Replay through the ordinary encoder for
  // error offsets, field paths, and the exact partial output.
  constexpr auto levels = std::min<std::size_t>(4, MaxDepth);
  if constexpr (!::hosq::detail::semantic_record::can_stage_object<Writer, T, levels>()) {
    return false;
  } else {
    if (depth_ || root_ || !this->output_.empty() || !this->ready() || buf_len_) return false;
    char* start = buf_.data();
    auto* cur = stage_object(start, start + buf_.size(), value);
    if (!cur || static_cast<std::size_t>(cur - start) > MaxOutput) return false;
    this->output_.append(start, static_cast<std::size_t>(cur - start));
    root_ = true;
    this->finished_ = true;
    return true;
  }
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::stage_object(char* cur, const char* end, const T& value) -> char* {
  if (end - cur < 5) return nullptr;
  auto* start = cur;
  cur += 4;
  --end;
  auto append = [&](const auto& field) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    using F = std::remove_cvref_t<decltype(field)>;
    using V = typename F::value_type::storage_type;
    constexpr auto key = F::key_literal.view();
    if constexpr (key.find('\0') != key.npos ||
                  (options.check_utf8 && ::hosq::detail::invalid_utf8_offset(key) != key.size()))
      return false;
    if (static_cast<std::size_t>(end - cur) < 10 + key.size()) return false;
    auto* marker = cur++;
    cur = std::copy_n(key.data(), key.size(), cur);
    *cur++ = 0;
    if constexpr (::hosq::detail::ObjectSchemaT<V>) {
      *marker = 3;
      cur = stage_object(cur, end, *field);
    } else if constexpr (std::same_as<V, std::span<const std::string_view>>) {
      *marker = 4;
      auto* array = cur;
      cur += 4;
      std::size_t index = 0;
      for (auto text : *field) {
        if (index >= array_index::kTable.size()) return false;
        const auto& k = array_index::kTable[index++];
        if (end - cur < 8 + k.len) return false;
        auto* tag = cur++;
        cur = std::copy_n(k.text.data(), k.len + 1, cur);
        cur = append_record_value(tag, cur, end - 1, text);
        if (!cur) return false;
      }
      *cur++ = 0;
      store_le32(array, static_cast<std::uint32_t>(cur - array));
    } else {
      cur = append_record_value(marker, cur, end, *field);
    }
    return cur != nullptr;
  };
  auto fields = ::hosq::detail::as_tuple(value);
  if (!std::apply([&](const auto&... f) -> bool { return (append(f) && ...); }, fields))
    return nullptr;
  *cur++ = 0;
  store_le32(start, static_cast<std::uint32_t>(cur - start));
  return cur;
}

template <auto Config, std::size_t MaxOutput>
inline Writer<Config, MaxOutput>::Writer(std::string& output) : Base(output) {}

template <auto Config, std::size_t MaxOutput>
template <class Row>
auto Writer<Config, MaxOutput>::contains_record_output(std::span<const Row> rows) const noexcept
    -> bool {
  return ::hosq::detail::record_encode::rows_contain_output(this->output_, rows);
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
  requires(!Writer<Config, MaxOutput>::options.shortest_numbers &&
           ::hosq::detail::record_encode::is_record<Writer<Config, MaxOutput>, Row, true>())
void Writer<Config, MaxOutput>::write_records(std::span<const Row> rows) {
  if (!::hosq::detail::encode_token(*this, TokenType::ArrayBegin)) return;
  if constexpr (MaxOutput == 0x7fffffffULL) {
    if ((rows.size() >= 128 || ::hosq::detail::record_encode::starts_with_long_text(rows)) &&
        !contains_record_output(rows)) {
      reserve_for_record_array(rows);
      if (try_append_rows_in_reserved_output(rows)) {
        (void)::hosq::detail::encode_token(*this, TokenType::ArrayEnd);
        return;
      }
    }
  }
  std::size_t index = 0;
  for (const auto& row : rows) {
    if (!try_stage_record(row) &&
        !hosq::encode_at(
            *this, [&]() -> auto { return PathSegment::element(index); },
            [&]() -> auto { return ::hosq::detail::encode_native_value(row, *this); }))
      return;
    ++index;
  }
  (void)::hosq::detail::encode_token(*this, TokenType::ArrayEnd);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::check_string_size(std::size_t n) -> bool {
  if (n >= 0x7fffffffULL || n > MaxOutput)
    return fail_flushed(ErrorCode::output_too_large,
                        "BSON string length exceeds int32/output limit");
  if (depth_ == 0) return fail_flushed(ErrorCode::unsupported_type, "BSON root must be a document");
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready() || !this->valid_string(value)) return false;
  if (depth_ != 0 && frames_[depth_ - 1].state == FrameState::key) {
    if (value.find('\0') != std::string_view::npos)
      return fail_flushed(ErrorCode::invalid_token, "BSON key cannot contain NUL");
    dynamic_key_.assign(value.data(), value.size());
    frames_[depth_ - 1].state = FrameState::dynamic_value;
    return true;
  }
  if (this->aliases_output(value)) [[unlikely]] {
    const std::string copy(value);
    return prefix(2) && put_le32(static_cast<std::uint32_t>(copy.size() + 1)) &&
           put_bytes(copy.data(), copy.size()) && put_byte(0) && after_value();
  }
  return prefix(2) && put_le32(static_cast<std::uint32_t>(value.size() + 1)) &&
         put_bytes(value.data(), value.size()) && put_byte(0) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_const_key() -> bool {
  constexpr auto view = Name.view();
  if (!this->ready() || !check_string_size(view.size())) return false;
  if constexpr ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(view) != view.size())) {
    return fail_flushed(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if constexpr (view.find('\0') != std::string_view::npos) {
    return fail_flushed(ErrorCode::invalid_token, "BSON key cannot contain NUL");
  }
  if (depth_ != 0 && frames_[depth_ - 1].state == FrameState::key) {
    // The type marker is not known until the value arrives. Populate the
    // constant cstring in unused staging space now; do not publish the
    // prefix or change its logical output position until prefix() succeeds.
    if constexpr (view.size() <= 62) {
      if (view.size() + 2 <= buf_.size() - buf_len_) {
        auto* dst = buf_.data() + buf_len_;
        if constexpr (!view.empty()) std::memcpy(dst + 1, view.data(), view.size());
        dst[1 + view.size()] = 0;
      }
    }
    frames_[depth_ - 1].key_data = view.data();
    frames_[depth_ - 1].index_or_length = view.size();
    frames_[depth_ - 1].state = FrameState::static_value;
    return true;
  }
  return prefix(2) && put_le32(static_cast<std::uint32_t>(view.size() + 1)) &&
         put_bytes(view.data(), view.size()) && put_byte(0) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready()) return false;
  if constexpr (sizeof(T) > 8)
    return fail_flushed(ErrorCode::unsupported_type,
                        "BSON integers wider than 64 bits are unsupported");
  if constexpr (!std::is_signed_v<T>) {
    if (static_cast<std::uint64_t>(value) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      return fail_flushed(ErrorCode::out_of_range, "BSON has no uint64 number representation");
  }
  const auto v = static_cast<std::int64_t>(value);
  const bool wide = (!options.shortest_numbers && sizeof(T) > 4) || !std::in_range<std::int32_t>(v);
  // A bounded writer commits a numeric array element atomically, including
  // the decimal index and its terminator, just like write_number_array.
  if constexpr (MaxOutput < std::numeric_limits<std::size_t>::max()) {
    if (depth_ && frames_[depth_ - 1].state == FrameState::array) {
      auto index = frames_[depth_ - 1].index_or_length;
      std::size_t digits = 1;
      while (index >= 10) {
        index /= 10;
        ++digits;
      }
      if (!has_room(2 + digits + (wide ? 8 : 4))) return false;
    }
  }
  return prefix(wide ? 0x12 : 0x10) &&
         (wide ? put_le64(static_cast<std::uint64_t>(v))
               : put_le32(static_cast<std::uint32_t>(v))) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  double converted{};
  if (!this->ready()) return false;
  if (!this->binary_double(value, converted)) {
    flush();
    return false;
  }
  return prefix(1) && put_le64(std::bit_cast<std::uint64_t>(converted)) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <class Text>
  requires(std::same_as<Text, std::string> || std::same_as<Text, std::string_view>)
auto Writer<Config, MaxOutput>::try_write_string_mapping(const MappingValue<Text, Text>& value)
    -> bool {
  if (!depth_ || depth_ >= MaxDepth || !this->ready() || !this->output_.empty()) return false;
  const auto& frame = frames_[depth_ - 1];
  if (frame.state != FrameState::static_value || frame.index_or_length > 62) return false;
  // write_const_key staged the field name. Keep all speculative writes
  // beyond buf_len_ so a miss can use the normal writer and its diagnostics.
  auto* start = buf_.data() + buf_len_;
  auto* end = buf_.data() + buf_.size();
  if (std::cmp_less(end - start, frame.index_or_length + 7)) return false;
  auto* header = start + frame.index_or_length + 2;
  auto* p = header + 4;
  for (const auto& [k, v] : value.entries()) {
    const auto left = static_cast<std::size_t>(end - p);
    if (left < 8 || k.size() > left - 8 || v.size() > left - 8 - k.size() ||
        k.find(char{}) != std::string::npos ||
        (options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(k)) ||
        (options.check_utf8 && !::hosq::detail::valid_map_text(v)))
      return false;
    *p++ = 2;
    if (!k.empty()) std::memcpy(p, k.data(), k.size());
    p[k.size()] = 0;
    p += k.size() + 1;
    store_le32(p, static_cast<std::uint32_t>(v.size() + 1));
    p += 4;
    if (!v.empty()) std::memcpy(p, v.data(), v.size());
    p[v.size()] = 0;
    p += v.size() + 1;
  }
  *p++ = 0;
  const auto total = static_cast<std::size_t>(p - start);
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (logical_size() > limit || total > limit - logical_size()) return false;
  store_le32(header, static_cast<std::uint32_t>(p - header));
  *start = 3;
  buf_len_ += total;
  (void)after_value();
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::try_write_fixed_array(std::span<const T> values) -> bool {
  if (values.size() > 100) return try_write_large_array(values);
  if (depth_ == 0 || depth_ >= MaxDepth) return false;
  const auto& f = frames_[depth_ - 1];
  if (f.state != FrameState::static_value || f.index_or_length > 62) return false;
  const auto body = indexed_bytes<T>(values.size());
  const auto total = body + 2 + f.index_or_length;
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (total > buf_.size() - buf_len_ || logical_size() > limit || total > limit - logical_size())
    return false;
  if (!this->ready()) return true;
  auto* dst = buf_.data() + buf_len_;
  *dst++ = 4;
  dst += f.index_or_length + 1;  // write_const_key already staged the name.
  write_fixed_payload(dst, values);
  buf_len_ += total;
  (void)after_value();
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool> && sizeof(T) <= 8)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number_array(std::span<const T> values)
    -> bool {
  if (!this->ready()) [[unlikely]]
    return false;
  if (depth_ >= MaxDepth) [[unlikely]]
    return fail_flushed(ErrorCode::depth_limit_exceeded, "BSON writer depth");
  if (depth_ == 0) [[unlikely]]
    return fail_flushed(ErrorCode::unsupported_type, "BSON root must be one document");
  if constexpr (std::signed_integral<T>) {
    if (values.size() > array_index::kTable.size() && try_write_large_array(values)) return true;
  }
  if (!prefix(4)) return false;
  if constexpr (std::signed_integral<T>) {
    // Signed destinations choose one wire width at compile time. Short
    // arrays can be staged in place with a single checked span.
    if (try_write_indexed_signed_array(values)) return after_value();
  }
  const auto start = logical_size();
  if (!put_le32(0)) return false;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const T value = values[i];
    if constexpr (!std::is_signed_v<T>) {
      if (static_cast<std::uint64_t>(value) >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        return fail_flushed(ErrorCode::out_of_range, "BSON has no uint64 number representation");
    }
    const auto v = static_cast<std::int64_t>(value);
    const bool wide =
        (!options.shortest_numbers && sizeof(T) > 4) || !std::in_range<std::int32_t>(v);
    const unsigned marker = wide ? 0x12 : 0x10;
    std::array<char, 36> tmp{};
    std::size_t klen = 0;
    tmp[0] = static_cast<char>(marker);
    if (i < array_index::kTable.size()) [[likely]] {
      const auto& e = array_index::kTable[i];
      klen = static_cast<std::size_t>(e.len) + 1;
      std::memcpy(tmp.data() + 1, e.text.data(), klen);
    } else {
      const auto res = std::to_chars(tmp.data() + 1, tmp.data() + 24, i);
      *res.ptr = '\0';
      klen = static_cast<std::size_t>(res.ptr - (tmp.data() + 1)) + 1;
    }
    if (wide) {
      store_le64(tmp.data() + 1 + klen, static_cast<std::uint64_t>(v));
      if (!put_bytes(tmp.data(), 1 + klen + 8)) return false;
    } else {
      store_le32(tmp.data() + 1 + klen, static_cast<std::uint32_t>(v));
      if (!put_bytes(tmp.data(), 1 + klen + 4)) return false;
    }
  }
  if (!put_byte(0)) return false;
  const auto length = logical_size() - start;
  if (length > 0x7fffffffULL)
    return fail_flushed(ErrorCode::output_too_large, "BSON document length exceeds int32");
  std::array<char, 4> len_bytes{};
  store_le32(len_bytes.data(), static_cast<std::uint32_t>(length));
  if (start >= this->output_.size()) {
    std::memcpy(buf_.data() + (start - this->output_.size()), len_bytes.data(), 4);
  } else if (start + 4 <= this->output_.size()) {
    std::memcpy(this->output_.data() + start, len_bytes.data(), 4);
  } else {
    flush();
    std::memcpy(this->output_.data() + start, len_bytes.data(), 4);
  }
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  return this->ready() && prefix(8) && put_byte(value ? 1 : 0) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  return this->ready() && prefix(10) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const InstantValue& value) -> bool {
  if (!this->ready()) return false;
  std::int64_t milliseconds = 0;
  if (!::hosq::detail::instant_to_milliseconds(value, milliseconds))
    return fail_flushed(ErrorCode::out_of_range, "BSON datetime requires exact int64 milliseconds");
  return prefix(0x09) && put_le64(static_cast<std::uint64_t>(milliseconds)) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const Decimal128Value& value) -> bool {
  return this->ready() && prefix(0x13) &&
         put_bytes(::hosq::detail::char_data(value.bytes.data()), value.bytes.size()) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const ObjectIdValue& value) -> bool {
  return this->ready() && prefix(0x07) &&
         put_bytes(::hosq::detail::char_data(value.bytes.data()), value.bytes.size()) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const BsonTimestampValue& value) -> bool {
  return this->ready() && prefix(0x11) && put_le32(value.increment) && put_le32(value.seconds) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView value) -> bool {
  return write_binary(value, 0);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView value, std::uint8_t subtype) -> bool {
  if (!this->ready()) return false;
  if (subtype > 9 && subtype < 128)
    return fail_flushed(ErrorCode::invalid_type_marker, "reserved BSON binary subtype");
  const std::size_t extra = subtype == 2 ? 4 : 0;
  if (value.size() > 0x7fffffffULL - extra || value.size() > MaxOutput)
    return fail_flushed(ErrorCode::output_too_large,
                        "BSON binary length exceeds int32/output limit");
  const auto sv = value.as_string_view();
  if (this->aliases_output(sv)) [[unlikely]] {
    const std::string copy(sv);
    return prefix(5) && put_le32(static_cast<std::uint32_t>(copy.size() + extra)) &&
           put_byte(subtype) &&
           (subtype != 2 || put_le32(static_cast<std::uint32_t>(copy.size()))) &&
           put_bytes(copy.data(), copy.size()) && after_value();
  }
  return prefix(5) && put_le32(static_cast<std::uint32_t>(sv.size() + extra)) && put_byte(subtype) &&
         (subtype != 2 || put_le32(static_cast<std::uint32_t>(sv.size()))) &&
         put_bytes(sv.data(), sv.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) {
      (void)fail_flushed(ErrorCode::depth_limit_exceeded, "BSON writer depth");
      return;
    }
    const bool array = type == TokenType::ArrayBegin;
    if (depth_ == 0) {
      if (root_ || array) {
        (void)fail_flushed(ErrorCode::unsupported_type, "BSON root must be one document");
        return;
      }
    } else if (!prefix(array ? 4 : 3))
      return;
    const auto start = logical_size();
    if (!put_le32(0)) return;
    auto& f = frames_[depth_++];
    f.state = array ? FrameState::array : FrameState::key;
    f.start = start;
    f.index_or_length = 0;
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool array = type == TokenType::ArrayEnd;
    if (depth_ == 0 || frames_[depth_ - 1].state != (array ? FrameState::array : FrameState::key)) {
      (void)fail_flushed(ErrorCode::invalid_state, "mismatched or incomplete BSON container");
      return;
    }
    if (!put_byte(0)) return;
    const auto start = frames_[depth_ - 1].start;
    const auto length = logical_size() - start;
    if (length > 0x7fffffffULL) {
      (void)fail_flushed(ErrorCode::output_too_large, "BSON document length exceeds int32");
      return;
    }
    const auto len32 = static_cast<std::uint32_t>(length);
    std::array<char, 4> len_bytes{};
    store_le32(len_bytes.data(), len32);
    if (start >= this->output_.size()) {
      std::memcpy(buf_.data() + (start - this->output_.size()), len_bytes.data(), 4);
    } else if (start + 4 <= this->output_.size()) {
      std::memcpy(this->output_.data() + start, len_bytes.data(), 4);
    } else {
      flush();
      std::memcpy(this->output_.data() + start, len_bytes.data(), 4);
    }
    --depth_;
    (void)after_value();
    return;
  }
  if (type == TokenType::End) {
    if (!root_ || depth_ != 0) {
      (void)fail_flushed(ErrorCode::invalid_state, "unfinished BSON document");
      return;
    }
    flush();
    this->finished_ = true;
    return;
  }
  (void)fail_flushed(ErrorCode::invalid_token, "unexpected BSON writer token");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::add_indices(std::size_t& bytes, std::size_t n,
                                                   std::size_t payload) noexcept -> bool {
  constexpr std::size_t kLimit = 0x7fffffffULL;
  const auto add_repeated = [&](std::size_t count, std::size_t width) -> auto {
    if (count > (kLimit - bytes) / width) return false;
    bytes += count * width;
    return true;
  };
  if (!add_repeated(n, 3 + payload)) return false;
  for (std::size_t threshold = 10; threshold < n;) {
    if (!add_repeated(n - threshold, 1)) return false;
    if (threshold > kLimit / 10) break;
    threshold *= 10;
  }
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::add_size(std::size_t& bytes, std::size_t amount) noexcept
    -> bool {
  if (amount > 0x7fffffffULL - bytes) return false;
  bytes += amount;
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::add_record_value_size(std::size_t& bytes, const T& v) noexcept
    -> bool {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
    return v && add_record_value_size(bytes, *v);
  } else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>) {
    return add_size(bytes, 5) && add_size(bytes, v.size());
  } else if constexpr (std::same_as<T, bool>) {
    return add_size(bytes, 1);
  } else if constexpr (std::signed_integral<T> || (std::unsigned_integral<T> && sizeof(T) != 4)) {
    return sizeof(T) <= 8 && add_size(bytes, sizeof(T) > 4 ? 8 : 4);
  } else if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
    return add_size(bytes, 8);
  } else if constexpr (requires {
                         typename T::value_type;
                         v.size();
                       }) {
    using E = typename T::value_type;
    if constexpr (std::signed_integral<E> && sizeof(E) <= 8)
      return add_size(bytes, 5) && add_indices(bytes, v.size(), sizeof(E) > 4 ? 8 : 4);
    if constexpr (std::same_as<E, float> || std::same_as<E, double>)
      return add_size(bytes, 5) && add_indices(bytes, v.size(), 8);
    return false;
  } else {
    // E.g. uint32 changes its BSON width depending on its value.
    return false;
  }
}

template <auto Config, std::size_t MaxOutput>
template <class F>
auto Writer<Config, MaxOutput>::add_record_field_size(std::size_t& bytes, const F& f) noexcept
    -> bool {
  using Field = std::remove_cvref_t<F>;
  if constexpr (::hosq::detail::IsOmitAbsentField<Field>::value)
    if (!(*f).has_value()) return true;
  return add_size(bytes, 2 + Field::key_literal.view().size()) && add_record_value_size(bytes, *f);
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
[[gnu::noinline]] void Writer<Config, MaxOutput>::reserve_for_record_array(
    std::span<const Row> rows) {
  auto bytes = logical_size();
  // Include imminent terminators. Other members of enclosing documents
  // may still grow the output normally.
  if (!add_size(bytes, depth_) || !add_indices(bytes, rows.size(), 5)) return;
  for (const auto& row : rows) {
    const auto fields = ::hosq::detail::as_tuple(row);
    if (!std::apply(
            [&](const auto&... f) -> auto { return (add_record_field_size(bytes, f) && ...); },
            fields))
      return;
  }
  if (bytes <= this->output_.capacity() || bytes > this->output_.max_size()) return;
#if defined(__cpp_exceptions)
  try {
#endif
    this->output_.reserve(bytes);
#if defined(__cpp_exceptions)
  } catch (const std::bad_alloc&) {
    // Reservation is optional. Let the ordinary writer preserve error
    // ordering and succeed when a smaller incremental allocation suffices.
    return;
  }
#endif
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_value(char* marker, char* cur,
                                                                       const char* end, const T& v)
    -> char* {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
    return v ? append_record_value(marker, cur, end, *v) : nullptr;
  } else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>) {
    if (v.size() > static_cast<std::size_t>(end - cur) - 5) return nullptr;
    auto* const body = cur + 4;
#if (defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE
    if (options.check_utf8 && v.size() >= 1024 && v.size() <= 8192) {
      if (!::hosq::detail::copy_valid_long_binary_utf8(v, body)) return nullptr;
      body[v.size()] = 0;
    } else
#endif
    {
      if ((options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(v))) return nullptr;
      if (!v.empty()) std::memcpy(body, v.data(), v.size());
      body[v.size()] = 0;
    }
    *marker = 2;
    store_le32(cur, static_cast<std::uint32_t>(v.size() + 1));
    return body + v.size() + 1;
  } else if constexpr (std::same_as<T, bool>) {
    *marker = 8;
    *cur++ = v;
    return cur;
  } else if constexpr (std::integral<T> && sizeof(T) <= 8) {
    if constexpr (std::unsigned_integral<T> && sizeof(T) == 8)
      if (v > std::numeric_limits<std::int64_t>::max()) return nullptr;
    if (sizeof(T) > 4 ||
        (std::unsigned_integral<T> && v > std::numeric_limits<std::int32_t>::max())) {
      *marker = 18;
      store_le64(cur, static_cast<std::uint64_t>(v));
      return cur + 8;
    }
    *marker = 16;
    store_le32(cur, static_cast<std::uint32_t>(v));
    return cur + 4;
  } else if constexpr (std::same_as<T, double> || std::same_as<T, float>) {
    *marker = 1;
    store_le64(cur, std::bit_cast<std::uint64_t>(static_cast<double>(v)));
    return cur + 8;
  } else if constexpr (requires {
                         typename T::value_type;
                         v.data();
                         v.size();
                       }) {
    using E = typename T::value_type;
    if constexpr ((std::signed_integral<E> && sizeof(E) <= 8) || std::same_as<E, float> ||
                  std::same_as<E, double>) {
      if (v.size() > array_index::kTable.size()) return nullptr;
      const auto n = indexed_bytes<E>(v.size());
      if (n > static_cast<std::size_t>(end - cur)) return nullptr;
      *marker = 4;
      write_fixed_payload(cur, std::span<const E>(v));
      return cur + n;
    }
    return nullptr;
  } else
    return nullptr;
}

template <auto Config, std::size_t MaxOutput>
template <class F>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::append_record_member(char* cur, const char* end,
                                                                        const F& f) -> char* {
  using Field = std::remove_cvref_t<F>;
  constexpr auto key = Field::key_literal.view();
  if constexpr (::hosq::detail::IsOmitAbsentField<Field>::value)
    if (!(*f).has_value()) return cur;
  if constexpr (key.find('\0') != key.npos ||
                (options.check_utf8 && ::hosq::detail::invalid_utf8_offset(key) != key.size()))
    return nullptr;
  if (static_cast<std::size_t>(end - cur) < key.size() + 10) return nullptr;
  std::memcpy(cur + 1, key.data(), key.size());
  cur[key.size() + 1] = '\0';
  return append_record_value(cur, cur + 2 + key.size(), end, *f);
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
auto Writer<Config, MaxOutput>::append_record(char* cur, const char* end, std::size_t index,
                                              const Row& row) -> char* {
  if (index >= array_index::kTable.size() || end - cur < 16) return nullptr;
  const auto& key = array_index::kTable[index];
  *cur++ = 3;
  std::memcpy(cur, key.text.data(), key.len + 1);
  cur += key.len + 1;
  auto* size = cur;
  cur += 4;
  --end;  // BSON record terminator.
  const auto fields = ::hosq::detail::as_tuple(row);
  if (!std::apply(
          [&](const auto&... f) -> auto {
            auto append = [&](const auto& item) HOSQ_ALWAYS_INLINE_ATTR -> bool {
              cur = append_record_member(cur, end, item);
              return cur != nullptr;
            };
            return (append(f) && ...);
          },
          fields))
    return nullptr;
  *cur++ = 0;
  store_le32(size, static_cast<std::uint32_t>(cur - size));
  return cur;
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
auto Writer<Config, MaxOutput>::try_stage_record(const Row& row) -> bool {
  if (MaxDepth - depth_ < 2) return false;
  auto& index = frames_[depth_ - 1].index_or_length;
  auto* first = buf_.data() + buf_len_;
  const auto* next = append_record(first, buf_.data() + buf_.size(), index, row);
  if (!next) return false;
  const auto used = static_cast<std::size_t>(next - first);
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (logical_size() > limit || used > limit - logical_size()) return false;
  buf_len_ += used;
  ++index;
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
[[gnu::noinline]] auto Writer<Config, MaxOutput>::try_append_rows_in_reserved_output(
    std::span<const Row> rows) -> bool {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  if (MaxDepth - depth_ < 2) return false;
  auto& out = this->output_;
  const auto limit = std::min(MaxOutput, out.capacity());
  if (logical_size() >= limit || limit - logical_size() < 16) return false;
  const auto saved_size = out.size();
  const auto saved_buffered = buf_len_;
  flush();
  const auto start = out.size();
  auto& index = frames_[depth_ - 1].index_or_length;
  bool done = false;
  out.resize_and_overwrite(limit, [&](char* data, std::size_t) noexcept -> auto {
    auto* next = data + start;
    const auto* end = data + limit;
    auto row_index = index;
    for (const auto& row : rows) {
      next = append_record(next, end, row_index++, row);
      if (!next) return start;
    }
    done = true;
    return static_cast<std::size_t>(next - data);
  });
  if (!done) {
    // flush does not erase the staging buffer. Restore its original
    // boundary so ordinary replay produces exactly the same diagnostic.
    out.resize(saved_size);
    buf_len_ = saved_buffered;
    return false;
  }
  index += rows.size();
  return true;
#else
  (void)rows;
  return false;
#endif
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::store_le32(char* dst, std::uint32_t v) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, &v, 4);
  } else {
    for (unsigned i = 0; i < 4; ++i) dst[i] = static_cast<char>(v >> (8 * i));
  }
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::store_le64(char* dst, std::uint64_t v) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, &v, 8);
  } else {
    for (unsigned i = 0; i < 8; ++i) dst[i] = static_cast<char>(v >> (8 * i));
  }
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::put_le32(std::uint32_t v) -> bool {
  std::array<char, 4> tmp{};
  store_le32(tmp.data(), v);
  return put_bytes(tmp.data(), 4);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::put_le64(std::uint64_t v) -> bool {
  std::array<char, 8> tmp{};
  store_le64(tmp.data(), v);
  return put_bytes(tmp.data(), 8);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::put_short_prefix(unsigned marker, const char* key,
                                                                    std::size_t size) -> bool {
  const auto bytes = size + 2;
  if (!has_room(bytes)) [[unlikely]]
    return false;
  if (buf_len_ + bytes <= buf_.size()) [[likely]] {
    auto* dst = buf_.data() + buf_len_;
    *dst = static_cast<char>(marker);
    if (size != 0) std::memcpy(dst + 1, key, size);
    dst[1 + size] = '\0';
    buf_len_ += bytes;
    return true;
  }
  std::array<char, 64> tmp{};
  tmp[0] = static_cast<char>(marker);
  if (size != 0) std::memcpy(tmp.data() + 1, key, size);
  tmp[1 + size] = '\0';
  return put_bytes_slow(tmp.data(), bytes);
}

template <auto Config, std::size_t MaxOutput>
template <class T>
constexpr auto Writer<Config, MaxOutput>::indexed_bytes(std::size_t n) -> std::size_t {
  constexpr std::size_t width = std::floating_point<T> || sizeof(T) > 4 ? 8 : 4;
  return 5 + (width + 5) * n - std::min<std::size_t>(10, n) - std::min<std::size_t>(100, n);
}

template <auto Config, std::size_t MaxOutput>
template <class T>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::write_fixed_payload(char* dst,
                                                                       std::span<const T> values) {
  constexpr std::size_t width = std::floating_point<T> || sizeof(T) > 4 ? 8 : 4;
  constexpr unsigned marker = std::floating_point<T> ? 1 : width == 4 ? 16 : 18;
  auto bytes = indexed_bytes<T>(values.size());
  const auto one_digit = std::min<std::size_t>(values.size(), 10);
  const auto two_digits = std::min<std::size_t>(values.size(), 100);
  store_le32(dst, static_cast<std::uint32_t>(bytes));
  dst += 4;
  const auto store_value = [](char* p, T value) -> auto {
    if constexpr (std::floating_point<T>)
      store_le64(p, std::bit_cast<std::uint64_t>(static_cast<double>(value)));
    else if constexpr (width == 4)
      store_le32(p, static_cast<std::uint32_t>(value));
    else
      store_le64(p, static_cast<std::uint64_t>(value));
  };
  for (std::size_t i = 0; i < one_digit; ++i) {
    dst[0] = marker;
    dst[1] = static_cast<char>('0' + i);
    dst[2] = '\0';
    store_value(dst + 3, values[i]);
    dst += 3 + width;
  }
  for (std::size_t i = one_digit; i < two_digits; ++i) {
    dst[0] = marker;
    std::memcpy(dst + 1, array_index::kTable[i].text.data(), 3);
    store_value(dst + 4, values[i]);
    dst += 4 + width;
  }
  for (std::size_t i = two_digits; i < values.size(); ++i) {
    dst[0] = marker;
    std::memcpy(dst + 1, array_index::kTable[i].text.data(), 4);
    store_value(dst + 5, values[i]);
    dst += 5 + width;
  }
  *dst = '\0';
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::try_write_large_array(std::span<const T> values) -> bool {
  static_assert(array_index::kTable.size() == 1000);
  // One to four decimal index digits. Only handle staged field names so a
  // miss retains the scalar path's partial output and error location.
  if (values.size() > 10000 || !depth_ || depth_ >= MaxDepth) return false;
  const auto& f = frames_[depth_ - 1];
  if (f.state != FrameState::static_value || f.index_or_length > 62) return false;
  constexpr std::size_t width = std::floating_point<T> || sizeof(T) > 4 ? 8 : 4;
  constexpr unsigned marker = std::floating_point<T> ? 1 : width == 4 ? 16 : 18;
  const auto prefix_size = f.index_or_length + 2;
  if (prefix_size > buf_.size() - buf_len_) return false;
  const auto head = std::min(values.size(), array_index::kTable.size());
  const auto body = indexed_bytes<T>(head) + (values.size() - head) * (width + 6);
  const auto size = logical_size();
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (size > limit || body + prefix_size > limit - size) return false;
  if (this->aliases_output(
          std::string_view(::hosq::detail::char_data(values.data()), values.size_bytes())))
    return false;
  if (!this->ready()) return true;
  buf_[buf_len_] = 4;
  buf_len_ += prefix_size;
  flush();
  this->output_.resize(size + prefix_size + body);
  auto* dst = this->output_.data() + size + prefix_size;
  write_fixed_payload(dst, values.first(head));
  if (head < values.size()) {
    store_le32(dst, static_cast<std::uint32_t>(body));
    dst += indexed_bytes<T>(head) - 1;
    for (std::size_t i = head; i < values.size(); ++i) {
      dst[0] = marker;
      dst[1] = static_cast<char>('0' + i / 1000);
      dst[2] = static_cast<char>('0' + i / 100 % 10);
      dst[3] = static_cast<char>('0' + i / 10 % 10);
      dst[4] = static_cast<char>('0' + i % 10);
      dst[5] = 0;
      if constexpr (std::floating_point<T>)
        store_le64(dst + 6, std::bit_cast<std::uint64_t>(static_cast<double>(values[i])));
      else if constexpr (width == 4)
        store_le32(dst + 6, static_cast<std::uint32_t>(values[i]));
      else
        store_le64(dst + 6, static_cast<std::uint64_t>(values[i]));
      dst += width + 6;
    }
    *dst = 0;
  }
  (void)after_value();
  return true;
}

template <auto Config, std::size_t MaxOutput>
template <std::signed_integral T>
auto Writer<Config, MaxOutput>::try_write_indexed_signed_array(std::span<const T> values) -> bool {
  if (values.size() > array_index::kTable.size()) return false;
  const auto bytes = indexed_bytes<T>(values.size());
  const auto size = logical_size();
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  // On limit failure the scalar path preserves the exact partial output.
  if (size > limit || bytes > limit - size) return false;
  char* dst{};
  if (bytes <= buf_.size() - buf_len_) {
    dst = buf_.data() + buf_len_;
    buf_len_ += bytes;
  } else {
    // Source storage may itself reference output; keep the normal fallback
    // in that unusual case rather than invalidate it by growing output.
    const auto source =
        std::string_view(::hosq::detail::char_data(values.data()), values.size_bytes());
    if (this->aliases_output(source)) return false;
    flush();
    if (bytes <= buf_.size()) {
      dst = buf_.data();
      buf_len_ = bytes;
    } else {
      this->output_.resize(size + bytes);
      dst = this->output_.data() + size;
    }
  }
  write_fixed_payload(dst, values);
  return true;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::prefix(unsigned marker) -> bool {
  if (depth_ != 0) {
    const auto& f = frames_[depth_ - 1];
    if (f.state == FrameState::static_value && f.index_or_length <= 62) {
      const auto n = f.index_or_length + 2;
      if (n <= buf_.size() - buf_len_) {
        if (!has_room(n)) return false;
        buf_[buf_len_] = static_cast<char>(marker);
        buf_len_ += n;
        return true;
      }
    }
  }
  return prefix_unstaged(marker);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::prefix_unstaged(unsigned marker) -> bool {
  if (depth_ == 0) return fail_flushed(ErrorCode::unsupported_type, "BSON root must be a document");
  auto& f = frames_[depth_ - 1];
  if (f.state == FrameState::key)
    return fail_flushed(ErrorCode::type_mismatch, "BSON object key must be a string");
  if (f.state == FrameState::array) {
    if (f.index_or_length < array_index::kTable.size()) [[likely]] {
      const auto& e = array_index::kTable[f.index_or_length];
      return put_short_prefix(marker, e.text.data(), e.len);
    }
    std::array<char, 26> digits{};
    digits[0] = static_cast<char>(marker);
    const auto res =
        std::to_chars(digits.data() + 1, digits.data() + digits.size() - 1, f.index_or_length);
    *res.ptr = '\0';
    return put_bytes(digits.data(), static_cast<std::size_t>(res.ptr - digits.data()) + 1);
  }
  const std::string_view key = f.state == FrameState::static_value
                                   ? std::string_view(f.key_data, f.index_or_length)
                                   : std::string_view(dynamic_key_);
  if (key.size() <= 62) [[likely]]
    return put_short_prefix(marker, key.data(), key.size());
  return put_byte(marker) && put_bytes(key.data(), key.size()) && put_byte(0);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_dom(DomView dom) -> bool {
  if constexpr (options.shortest_numbers) return ::hosq::detail::encode_dom_node(dom, *this);
  if (dom.empty() || !this->ready() || depth_ != 0) [[unlikely]] {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  const auto nodes = ::hosq::detail::DomInternalAccess::nodes(dom);
  const auto arena = ::hosq::detail::DomInternalAccess::arena(dom);
  const auto root_idx = ::hosq::detail::DomInternalAccess::root(dom);
  if (nodes[root_idx].kind != DomKind::Object) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  if (!arena.empty() && !std::less<const char*>{}(arena.data(), this->output_.data()) &&
      !std::less<const char*>{}(this->output_.data() + this->output_.size(), arena.data())) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }

  flush();
  const std::size_t start = this->output_.size();
  const std::size_t limit =
      MaxOutput < this->output_.max_size() ? MaxOutput : this->output_.max_size();

  ::hosq::detail::DirectOutput buf{this->output_, start + arena.size() + nodes.size() * 14 + 64};

  auto emit_doc = [&](auto&& self, std::size_t idx, bool is_array, std::size_t cur_depth) -> bool {
    if (cur_depth >= MaxDepth) [[unlikely]]
      return false;
    buf.ensure(5);
    const auto doc_start = static_cast<std::size_t>(buf.cur - this->output_.data());
    buf.cur += 4;  // placeholder for int32 document length

    auto emit_elem = [&](std::size_t v_idx, const char* key_ptr, std::size_t key_len) -> bool {
      const auto& v = nodes[v_idx];
      switch (v.kind) {
        case DomKind::Null:
          buf.ensure(key_len + 2);
          *buf.cur++ = static_cast<char>(0x0a);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          return true;
        case DomKind::Bool:
          buf.ensure(key_len + 3);
          *buf.cur++ = static_cast<char>(0x08);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          *buf.cur++ = static_cast<char>(v.aux != 0 ? 1 : 0);
          return true;
        case DomKind::Int64:
          buf.ensure(key_len + 10);
          *buf.cur++ = static_cast<char>(0x12);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          store_le64(buf.cur, v.bits());
          buf.cur += 8;
          return true;
        case DomKind::Uint64:
          if (v.bits() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return false;
          buf.ensure(key_len + 10);
          *buf.cur++ = static_cast<char>(0x12);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          store_le64(buf.cur, v.bits());
          buf.cur += 8;
          return true;
        case DomKind::Double:
          buf.ensure(key_len + 10);
          *buf.cur++ = static_cast<char>(0x01);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          store_le64(buf.cur, v.bits());
          buf.cur += 8;
          return true;
        case DomKind::String: {
          const auto s = ::hosq::detail::DomInternalAccess::string_at(dom, v);
          if (s.size() >= 0x7fffffffULL) return false;
          buf.ensure(key_len + s.size() + 7);
          *buf.cur++ = static_cast<char>(0x02);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          store_le32(buf.cur, static_cast<std::uint32_t>(s.size() + 1));
          buf.cur += 4;
          if (!s.empty()) std::memcpy(buf.cur, s.data(), s.size());
          buf.cur += s.size();
          *buf.cur++ = '\0';
          return true;
        }
        case DomKind::Binary: {
          if (v.aux == 2 || v.count >= 0x7fffffffU) return false;
          buf.ensure(key_len + v.count + 7);
          *buf.cur++ = static_cast<char>(0x05);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          store_le32(buf.cur, v.count);
          buf.cur += 4;
          *buf.cur++ = static_cast<char>(v.aux);
          if (v.count != 0) std::memcpy(buf.cur, arena.data() + v.offset(), v.count);
          buf.cur += v.count;
          return true;
        }
        case DomKind::Object:
        case DomKind::Array:
          buf.ensure(key_len + 2);
          *buf.cur++ = static_cast<char>(v.kind == DomKind::Object ? 0x03 : 0x04);
          if (key_len != 0) std::memcpy(buf.cur, key_ptr, key_len);
          buf.cur += key_len;
          *buf.cur++ = '\0';
          return self(self, v_idx, v.kind == DomKind::Array, cur_depth + 1);
        default:
          return false;
      }
    };

    const auto& container = nodes[idx];
    if (!is_array) {
      for (std::uint32_t k = ::hosq::detail::dom_first_child(container);
           k != ::hosq::detail::kDomNullIdx;) {
        const std::uint32_t v = nodes[k].next_sibling;
        if (nodes[k].kind != DomKind::String) return false;
        const auto key = ::hosq::detail::DomInternalAccess::string_at(dom, nodes[k]);
        if (key.find('\0') != std::string_view::npos) return false;
        if (!emit_elem(v, key.data(), key.size())) return false;
        k = nodes[v].next_sibling;
      }
    } else {
      std::size_t arr_idx = 0;
      for (std::uint32_t pos = ::hosq::detail::dom_first_child(container);
           pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling, ++arr_idx) {
        if (arr_idx < array_index::kTable.size()) [[likely]] {
          const auto& e = array_index::kTable[arr_idx];
          if (!emit_elem(pos, e.text.data(), e.len)) return false;
        } else {
          std::array<char, 24> digits{};
          const auto res = std::to_chars(digits.data(), digits.data() + digits.size(), arr_idx);
          if (!emit_elem(pos, digits.data(), static_cast<std::size_t>(res.ptr - digits.data())))
            return false;
        }
      }
    }

    buf.ensure(1);
    *buf.cur++ = '\0';
    const auto doc_end = static_cast<std::size_t>(buf.cur - this->output_.data());
    const auto doc_size = doc_end - doc_start;
    if (doc_size > 0x7fffffffULL || doc_end > limit) return false;
    store_le32(this->output_.data() + doc_start, static_cast<std::uint32_t>(doc_size));
    return true;
  };

  if (!buf.finish(emit_doc(emit_doc, root_idx, false, 0)))
    return ::hosq::detail::encode_dom_node(dom, *this);
  root_ = true;
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::after_value() -> bool {
  if (depth_ == 0) {
    flush();
    root_ = true;
    return true;
  }
  auto& f = frames_[depth_ - 1];
  if (f.state == FrameState::array)
    ++f.index_or_length;
  else
    f.state = FrameState::key;
  return true;
}

}  // namespace hosq::bson

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto WriterTraits<bson::Writer<D, O>>::write_key(bson::Writer<D, O>& writer)
    -> bool {
  return writer.template write_const_key<Name>();
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<bson::Writer<D, O>>::operator()(DomView dom, bson::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
