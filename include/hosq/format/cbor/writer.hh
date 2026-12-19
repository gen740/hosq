#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "hosq/bytes_view.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/binary_document_size.hh"
#include "hosq/detail/binary_map_text.hh"
#include "hosq/detail/binary_record_writer.hh"
#include "hosq/detail/buffered_binary_writer.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/direct_object.hh"
#include "hosq/detail/direct_output.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/dom.hh"
#include "hosq/format/cbor/typed_array.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/format/detail/shortest_float.hh"
#include "hosq/mapping_value.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::cbor::detail {

using ::hosq::detail::wire_integer::store_be;

}

namespace hosq::cbor {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
  bool shortest_numbers = false;
};

namespace fast_doc_detail {

template <auto Config, std::size_t MaxOutput>
struct FastEmitter;

}

// RFC 8949 CBOR writer with shortest-form integers, in-place small-container
// backpatching, and zero-copy string/binary emission.
/// Not thread-safe. Use a separate writer and output buffer per thread.
template <auto Config = 64, std::size_t MaxOutput = std::numeric_limits<std::size_t>::max()>
class Writer : public ::hosq::detail::BufferedBinaryWriter<Writer<Config, MaxOutput>, MaxOutput> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<WriterOptions, Config>();

 private:
  static constexpr std::size_t MaxDepth = options.max_depth;
  using Base = ::hosq::detail::BufferedBinaryWriter<Writer, MaxOutput>;
  using SemanticBase = ::hosq::detail::SemanticWriter<Writer, MaxOutput>;
  using Base::buf_;
  using Base::buf_len_;
  using Base::fail_flushed;
  using Base::flush;
  using Base::logical_size;
  using Base::put_byte;
  using Base::put_bytes;

  template <class>
  friend struct detail::EncodeTypedArray;
  template <class T>
  auto write_typed_array(std::span<const T> values) -> bool;

  struct Frame {
    bool map;
    // Keys and values both count as one wire item. Only a map's closing
    // header needs to convert wire items into key/value pairs.
    std::uint64_t items;

    [[nodiscard]] auto count() const noexcept -> std::uint64_t;

    std::size_t header;
  };

 public:
  explicit Writer(std::string& output);

  template <class Row>
  [[nodiscard]] auto contains_record_output(std::span<const Row> rows) const noexcept -> bool;

  template <class Row>
    requires(MaxOutput == std::numeric_limits<std::size_t>::max() &&
             !Writer::options.shortest_numbers &&
             ::hosq::detail::record_encode::is_record<Writer, Row, true>())
  void write_records(std::span<const Row> rows);

  auto check_string_size(std::size_t n) -> bool;

  auto write_string(std::string_view value) -> bool;

  template <StringLiteral Name>
  HOSQ_ALWAYS_INLINE auto write_const_key() -> bool;

  template <std::integral T>
    requires(!std::same_as<T, bool>)
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto write_number(T value) -> bool;

  template <class T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  auto try_write_real_array(std::span<const T> values) -> bool;

  template <std::integral T>
    requires(!std::same_as<T, bool> && sizeof(T) <= 8)
  HOSQ_ALWAYS_INLINE auto write_number_array(std::span<const T> values) -> bool;

  HOSQ_ALWAYS_INLINE auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_binary(BytesView value) -> bool;

  auto write_dom(DomView dom) -> bool;

  auto try_write_string_mapping(const MappingValue<std::string, std::string>& value) -> bool;

  template <class T>
  auto try_encode_document(const T& value) -> bool;

 private:
  using Base::output_;
  struct RecordWire;
  friend struct ::hosq::detail::binary_record::Cursor<Writer>;
  friend SemanticBase;
  friend struct fast_doc_detail::FastEmitter<Config, MaxOutput>;

  HOSQ_ALWAYS_INLINE static auto encode_head(char* buf, unsigned major, std::uint64_t arg)
      -> std::size_t;

  // Branchless multi-byte integer encoding for 64-bit values into a buffer
  // with >= 9 writable bytes. Narrower types keep the compact branching path.
  template <std::integral T>
  HOSQ_ALWAYS_INLINE static auto encode_int9(char* buf, T value) noexcept -> std::size_t;

  template <std::integral T>
  HOSQ_ALWAYS_INLINE static auto integer_head(T value) -> std::pair<unsigned, std::uint64_t>;

  template <std::integral T>
  HOSQ_ALWAYS_INLINE auto write_integral_item(T value) -> bool;

  HOSQ_ALWAYS_INLINE auto write_head(unsigned major, std::uint64_t arg) -> bool;

  HOSQ_ALWAYS_INLINE auto before_value() -> bool;

  HOSQ_ALWAYS_INLINE auto after_value() -> bool;

  HOSQ_COLD_NOINLINE auto patch_large_header(Frame frame, unsigned base) -> bool;

  HOSQ_ALWAYS_INLINE void write_structure(TokenType type);

  std::array<Frame, MaxDepth> frames_;
  std::size_t depth_ = 0;
  bool root_ = false;
};

}  // namespace hosq::cbor

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<cbor::Writer<D, O>> {
  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T&) noexcept -> std::size_t {
    if constexpr (O != std::numeric_limits<std::size_t>::max()) return 0;
    if constexpr (std::same_as<T, Dom>) return n + 256;
    // Numeric fields can use a wider representation on output.
    return n + std::min<std::size_t>(n / 2, std::size_t{64} * 1024) + 256;
  }

  using native_record_traits = WriterTraits;
  static constexpr Format format = Format::cbor;
  static constexpr bool is_binary_format = true;

  template <StringLiteral Name>
  static HOSQ_ALWAYS_INLINE auto write_key(cbor::Writer<D, O>& writer) -> bool;

  static auto try_write_string_mapping(cbor::Writer<D, O>& writer,
                                       const MappingValue<std::string, std::string>& value) -> bool;

  template <class T>
  static auto try_encode_document(cbor::Writer<D, O>& writer, const T& value) -> bool;
};

static_assert(WriterConcept<cbor::Writer<>>);

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<cbor::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<cbor::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

template <auto D, std::size_t O>
struct EncodeDom<cbor::Writer<D, O>> {
  auto operator()(DomView dom, cbor::Writer<D, O>& writer) const -> bool;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::cbor {

// Wire rules for the shared record cursor. The caller reserves up to nine
// header bytes for outer arrays and bounds nested lengths to uint16.
template <auto Config, std::size_t MaxOutput>
struct Writer<Config, MaxOutput>::RecordWire {
  static constexpr unsigned small_array_max = 23, small_map_max = 23, small_text_max = 23;
  static constexpr unsigned array_marker = 0x80, map_marker = 0xa0, text_marker = 0x60;
  static constexpr unsigned false_marker = 0xf4, float_marker = 0xfa, double_marker = 0xfb;

  static auto can_patch_array(const Writer&, std::size_t) -> bool { return true; }

  static auto can_append(std::uint64_t) -> bool { return true; }

  static auto array_count(Frame& frame) -> auto& { return frame.items; }

  static auto array_frame(std::size_t offset) -> Frame { return {false, 0, offset}; }

  static HOSQ_ALWAYS_INLINE auto append_array_header(char* out, std::size_t n) -> char* {
    return out + encode_head(out, 4, n);
  }

  static HOSQ_ALWAYS_INLINE auto append_text_header(char* out, std::size_t n) -> char* {
    return out + encode_head(out, 3, n);
  }
};

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::Frame::count() const noexcept -> std::uint64_t {
  return items >> map;
}

template <auto Config, std::size_t MaxOutput>
// write_structure initializes each complete frame on push.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
inline Writer<Config, MaxOutput>::Writer(std::string& output) : Base(output) {}

template <auto Config, std::size_t MaxOutput>
template <class Row>
auto Writer<Config, MaxOutput>::contains_record_output(std::span<const Row> rows) const noexcept
    -> bool {
  return ::hosq::detail::record_encode::rows_contain_output(this->output_, rows);
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
  requires(MaxOutput == std::numeric_limits<std::size_t>::max() &&
           !Writer<Config, MaxOutput>::options.shortest_numbers &&
           ::hosq::detail::record_encode::is_record<Writer<Config, MaxOutput>, Row, true>())
void Writer<Config, MaxOutput>::write_records(std::span<const Row> rows) {
  ::hosq::detail::binary_record::Cursor<Writer>::template write<MaxDepth>(*this, rows);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::check_string_size(std::size_t n) -> bool {
  if (n > MaxOutput)
    return fail_flushed(ErrorCode::output_too_large, "CBOR string exceeds output limit");
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready() || !this->valid_string(value) || !before_value()) return false;
  if (this->aliases_output(value)) [[unlikely]] {
    const std::string copy(value);
    return write_head(3, copy.size()) && put_bytes(copy.data(), copy.size()) && after_value();
  }
  if (value.size() <= 23) [[likely]] {
    const auto size = 1 + value.size();
    const auto head = static_cast<char>((3u << 5) | value.size());
    if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
      if (buf_.size() - buf_len_ >= size) [[likely]] {
        auto* dst = buf_.data() + buf_len_;
        dst[0] = head;
        if (!value.empty()) std::memcpy(dst + 1, value.data(), value.size());
        buf_len_ += size;
        return after_value();
      }
    }
    std::array<char, 24> tmp{};
    tmp[0] = head;
    if (!value.empty()) std::memcpy(tmp.data() + 1, value.data(), value.size());
    return put_bytes(tmp.data(), size) && after_value();
  }
  return write_head(3, value.size()) && put_bytes(value.data(), value.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_const_key() -> bool {
  constexpr auto view = Name.view();
  if (!this->ready() || !check_string_size(view.size()) || !before_value()) [[unlikely]]
    return false;
  if constexpr ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(view) != view.size())) {
    return fail_flushed(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if constexpr (view.size() <= 23) {
    static constexpr auto kEncoded = []() -> auto {
      constexpr auto v = Name.view();
      std::array<char, 1 + v.size()> buf{};
      buf[0] = static_cast<char>((3u << 5) | v.size());
      for (std::size_t i = 0; i < v.size(); ++i) buf[1 + i] = v[i];
      return buf;
    }();
    if (!put_bytes(kEncoded.data(), kEncoded.size())) [[unlikely]]
      return false;
    return after_value();
  }
  return write_head(3, view.size()) && put_bytes(view.data(), view.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if constexpr (sizeof(T) > 8)
    return fail_flushed(ErrorCode::unsupported_type,
                        "CBOR integers wider than 64 bits are unsupported");
  if constexpr (std::is_signed_v<T>) {
    if (value < 0) {
      // Major type 1 encodes -1 - arg.
      const auto mag = static_cast<std::uint64_t>(-(value + 1));
      return write_head(1, mag) && after_value();
    }
  }
  return write_head(0, static_cast<std::uint64_t>(value)) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if constexpr (std::same_as<T, float>) {
    if constexpr (options.shortest_numbers) {
      if (const auto bits = ::hosq::detail::exact_float_bits<std::uint16_t>(value)) {
        std::array<char, 3> bytes{};
        bytes[0] = static_cast<char>(0xf9);
        detail::store_be(bytes.data() + 1, *bits);
        return put_bytes(bytes.data(), bytes.size()) && after_value();
      }
    }
    std::array<char, 5> buf{};
    buf[0] = static_cast<char>(0xfa);
    detail::store_be(buf.data() + 1, std::bit_cast<std::uint32_t>(value));
    return put_bytes(buf.data(), 5) && after_value();
  } else {
    double converted = 0.0;
    if (!this->binary_double(value, converted)) [[unlikely]] {
      flush();
      return false;
    }
    if constexpr (options.shortest_numbers) {
      if (const auto bits = ::hosq::detail::exact_float_bits<std::uint16_t>(converted)) {
        std::array<char, 3> bytes{};
        bytes[0] = static_cast<char>(0xf9);
        detail::store_be(bytes.data() + 1, *bits);
        return put_bytes(bytes.data(), bytes.size()) && after_value();
      }
    }
    if constexpr (options.shortest_numbers) {
      if (const auto bits = ::hosq::detail::exact_float_bits<std::uint32_t>(converted)) {
        std::array<char, 5> bytes{};
        bytes[0] = static_cast<char>(0xfa);
        detail::store_be(bytes.data() + 1, *bits);
        return put_bytes(bytes.data(), bytes.size()) && after_value();
      }
    }
    std::array<char, 9> buf{};
    buf[0] = static_cast<char>(0xfb);
    detail::store_be(buf.data() + 1, std::bit_cast<std::uint64_t>(converted));
    return put_bytes(buf.data(), 9) && after_value();
  }
}

template <auto Config, std::size_t MaxOutput>
template <class T>
  requires(std::same_as<T, float> || std::same_as<T, double>)
auto Writer<Config, MaxOutput>::try_write_real_array(std::span<const T> values) -> bool {
  if constexpr (options.shortest_numbers) return false;
  if (depth_ >= MaxDepth || values.size() > 65535) return false;
  constexpr auto width = 1 + sizeof(T);
  const std::size_t head_len = values.size() <= 23 ? 1 : (values.size() <= 255 ? 2 : 3);
  const auto bytes = head_len + width * values.size();
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (logical_size() > limit || bytes > limit - logical_size()) return false;
  if (bytes <= buf_.size() - buf_len_) {
    if (!this->ready() || !before_value()) return true;
    auto* dst = buf_.data() + buf_len_;
    dst += encode_head(dst, 4, values.size());
    for (T item : values) {
      if constexpr (std::same_as<T, float>) {
        *dst++ = static_cast<char>(0xfa);
        detail::store_be(dst, std::bit_cast<std::uint32_t>(item));
      } else {
        *dst++ = static_cast<char>(0xfb);
        detail::store_be(dst, std::bit_cast<std::uint64_t>(item));
      }
      dst += sizeof(T);
    }
    buf_len_ += bytes;
    (void)after_value();
    return true;
  }
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (!this->ready() || !before_value()) return true;
    flush();
    const std::size_t start = this->output_.size();
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    this->output_.resize_and_overwrite(
        start + bytes, [&](char* data, std::size_t n) noexcept -> std::size_t {
          char* dst = data + start;
          dst += encode_head(dst, 4, values.size());
          for (T item : values) {
            if constexpr (std::same_as<T, float>) {
              *dst++ = static_cast<char>(0xfa);
              detail::store_be(dst, std::bit_cast<std::uint32_t>(item));
            } else {
              *dst++ = static_cast<char>(0xfb);
              detail::store_be(dst, std::bit_cast<std::uint64_t>(item));
            }
            dst += sizeof(T);
          }
          return n;
        });
#else
    this->output_.resize(start + bytes);
    char* dst = this->output_.data() + start;
    dst += encode_head(dst, 4, values.size());
    for (T item : values) {
      if constexpr (std::same_as<T, float>) {
        *dst++ = static_cast<char>(0xfa);
        detail::store_be(dst, std::bit_cast<std::uint32_t>(item));
      } else {
        *dst++ = static_cast<char>(0xfb);
        detail::store_be(dst, std::bit_cast<std::uint64_t>(item));
      }
      dst += sizeof(T);
    }
#endif
    (void)after_value();
    return true;
  }
  return false;
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool> && sizeof(T) <= 8)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number_array(std::span<const T> values)
    -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if (depth_ >= MaxDepth) [[unlikely]]
    return fail_flushed(ErrorCode::depth_limit_exceeded, "CBOR writer depth");
  if (!write_head(4, values.size())) return false;
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    constexpr std::size_t max_size = 1 + sizeof(T);
    while (!values.empty()) {
      // Each item fits in max_size bytes. Write a whole run before updating
      // writer state; the normal single-item path still handles boundaries.
      const auto remaining = (buf_.size() - buf_len_) / max_size;
      if (remaining == 0) {
        if (!write_integral_item(values.front())) return false;
        values = values.subspan(1);
        continue;
      }
      const auto count = std::min(remaining, values.size());
      char* const begin = buf_.data() + buf_len_;
      char* cursor = begin;
      for (T value : values.first(count)) {
        cursor += encode_int9(cursor, value);
      }
      buf_len_ += static_cast<std::size_t>(cursor - begin);
      values = values.subspan(count);
    }
  } else {
    for (T value : values) {
      if (!write_integral_item(value)) return false;
    }
  }
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  return this->ready() && before_value() && put_byte(value ? 0xf5 : 0xf4) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  return this->ready() && before_value() && put_byte(0xf6) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <class T>
auto Writer<Config, MaxOutput>::write_typed_array(std::span<const T> values) -> bool {
  if (!this->ready() || !check_string_size(values.size_bytes()) || !before_value()) return false;
  if (depth_ >= MaxDepth) return fail_flushed(ErrorCode::depth_limit_exceeded, "CBOR writer depth");
  const auto emit = [&](std::string_view bytes) -> bool {
    return write_head(6, detail::array_tag<T>()) && write_head(2, bytes.size()) &&
           (bytes.empty() || put_bytes(bytes.data(), bytes.size())) && after_value();
  };
  if (values.empty()) return emit({});
  const std::string_view bytes(::hosq::detail::char_data(values.data()), values.size_bytes());
  if (this->aliases_output(bytes)) return emit(std::string(bytes));
  return emit(bytes);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView value) -> bool {
  if (!this->ready() || !check_string_size(value.size()) || !before_value()) return false;
  const auto sv = value.as_string_view();
  if (this->aliases_output(sv)) [[unlikely]] {
    const std::string copy(sv);
    return write_head(2, copy.size()) && put_bytes(copy.data(), copy.size()) && after_value();
  }
  return write_head(2, sv.size()) && put_bytes(sv.data(), sv.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::encode_head(char* buf, unsigned major,
                                                               std::uint64_t arg) -> std::size_t {
  const unsigned base = major << 5;
  std::size_t len = 0;
  if (arg <= 23) {
    buf[0] = static_cast<char>(base | static_cast<unsigned>(arg));
    len = 1;
  } else if (arg <= 0xffULL) {
    buf[0] = static_cast<char>(base | 24u);
    buf[1] = static_cast<char>(arg);
    len = 2;
  } else if (arg <= 0xffffULL) {
    buf[0] = static_cast<char>(base | 25u);
    detail::store_be(buf + 1, static_cast<std::uint16_t>(arg));
    len = 3;
  } else if (arg <= 0xffffffffULL) {
    buf[0] = static_cast<char>(base | 26u);
    detail::store_be(buf + 1, static_cast<std::uint32_t>(arg));
    len = 5;
  } else {
    buf[0] = static_cast<char>(base | 27u);
    detail::store_be<std::uint64_t>(buf + 1, arg);
    len = 9;
  }
  return len;
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::encode_int9(char* buf, T value) noexcept
    -> std::size_t {
  const auto [major, arg] = integer_head(value);
  if constexpr (sizeof(T) == 8 && std::endian::native == std::endian::little) {
    const unsigned base = major << 5;
    if (arg <= 23ULL) {
      buf[0] = static_cast<char>(base | static_cast<unsigned>(arg));
      return 1u;
    }
    const unsigned k = static_cast<unsigned>(arg > 0xffULL) +
                       static_cast<unsigned>(arg > 0xffffULL) +
                       static_cast<unsigned>(arg > 0xffffffffULL);
    const unsigned n = 1u << k;
    buf[0] = static_cast<char>(base | (24u + k));
    const std::uint64_t payload = ::hosq::detail::wire_integer::reverse(arg) >> (64u - 8u * n);
    std::memcpy(buf + 1, &payload, 8);
    return 1u + n;
  } else {
    return encode_head(buf, major, arg);
  }
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::integer_head(T value)
    -> std::pair<unsigned, std::uint64_t> {
  if constexpr (std::is_signed_v<T>) {
    if (value < 0) return {1, static_cast<std::uint64_t>(-(value + 1))};
  }
  return {0, static_cast<std::uint64_t>(value)};
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_integral_item(T value) -> bool {
  auto [major, arg] = integer_head(value);
  return write_head(major, arg);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_head(unsigned major, std::uint64_t arg)
    -> bool {
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (buf_.size() - buf_len_ >= 9) [[likely]] {
      buf_len_ += encode_head(buf_.data() + buf_len_, major, arg);
      return true;
    }
  }
  std::array<char, 9> tmp{};
  const auto size = encode_head(tmp.data(), major, arg);
  return put_bytes(tmp.data(), size);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::before_value() -> bool {
  if (depth_ == 0 && root_) [[unlikely]]
    return fail_flushed(ErrorCode::invalid_state, "CBOR root already written");
  return true;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::after_value() -> bool {
  if (depth_ == 0) {
    flush();
    root_ = true;
    return true;
  }
  auto& f = frames_[depth_ - 1];
  ++f.items;
  return true;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_COLD_NOINLINE inline auto Writer<Config, MaxOutput>::patch_large_header(Frame frame,
                                                                             unsigned base) -> bool {
  flush();
  std::array<char, 9> hdr{};
  unsigned n = 0;
  if (frame.count() <= 0xffULL) {
    hdr[0] = static_cast<char>(base | 24u);
    hdr[1] = static_cast<char>(frame.count());
    n = 1;
  } else if (frame.count() <= 0xffffULL) {
    hdr[0] = static_cast<char>(base | 25u);
    detail::store_be(hdr.data() + 1, static_cast<std::uint16_t>(frame.count()));
    n = 2;
  } else if (frame.count() <= 0xffffffffULL) {
    hdr[0] = static_cast<char>(base | 26u);
    detail::store_be(hdr.data() + 1, static_cast<std::uint32_t>(frame.count()));
    n = 4;
  } else {
    hdr[0] = static_cast<char>(base | 27u);
    detail::store_be<std::uint64_t>(hdr.data() + 1, frame.count());
    n = 8;
  }
  if (!this->room(n)) return false;
  this->output_.replace(frame.header, 1, hdr.data(), 1 + n);
  return true;
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) [[unlikely]] {
      (void)fail_flushed(ErrorCode::depth_limit_exceeded, "CBOR writer depth");
      return;
    }
    if (!before_value()) [[unlikely]]
      return;
    const bool map = type == TokenType::ObjectBegin;
    const auto start = logical_size();
    if (!put_byte((map ? 5u : 4u) << 5)) [[unlikely]]
      return;
    frames_[depth_++] = Frame{map, 0, start};
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool map = type == TokenType::ObjectEnd;
    if (depth_ == 0 || frames_[depth_ - 1].map != map || (map && (frames_[depth_ - 1].items & 1)))
        [[unlikely]] {
      (void)fail_flushed(ErrorCode::invalid_state, "mismatched or incomplete CBOR container");
      return;
    }
    const auto frame = frames_[--depth_];
    const unsigned base = (map ? 5u : 4u) << 5;
    if (frame.count() <= 23) [[likely]] {
      const char marker = static_cast<char>(base | static_cast<unsigned>(frame.count()));
      if (frame.header >= this->output_.size()) [[likely]] {
        buf_[frame.header - this->output_.size()] = marker;
      } else {
        this->output_[frame.header] = marker;
      }
    } else {
      if (!patch_large_header(frame, base)) return;
    }
    (void)after_value();
    return;
  }
  if (type == TokenType::End) {
    if (depth_ != 0 || !root_) [[unlikely]] {
      (void)fail_flushed(ErrorCode::invalid_state, "unfinished CBOR document");
      return;
    }
    flush();
    this->finished_ = true;
    return;
  }
  (void)fail_flushed(ErrorCode::invalid_token, "unexpected CBOR writer token");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_dom(DomView dom) -> bool {
  if constexpr (options.shortest_numbers || MaxOutput != std::numeric_limits<std::size_t>::max()) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  if (dom.empty() || !this->ready()) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  if (depth_ == 0 && root_) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const auto nodes = ::hosq::detail::DomInternalAccess::nodes(dom);
  const auto arena = ::hosq::detail::DomInternalAccess::arena(dom);
  if (this->aliases_output(arena)) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  if (buf_len_) flush();
  const std::size_t start = output_.size();

  struct DomBuf : ::hosq::detail::DirectOutput {
    using DirectOutput::DirectOutput;

    void put_head(unsigned major, std::uint64_t arg) {
      ensure(9);
      cur += Writer::encode_head(cur, major, arg);
    }

    void put_bytes_str(unsigned major, const char* data, std::size_t len) {
      ensure(9 + len);
      cur += Writer::encode_head(cur, major, len);
      if (len != 0) {
        // Both fixed-size copies stay inside the string, even when they overlap.
        if (len >= 4 && len <= 8) {
          std::memcpy(cur, data, 4);
          std::memcpy(cur + len - 4, data + len - 4, 4);
        } else
          std::memcpy(cur, data, len);
        cur += len;
      }
    }
  };

  DomBuf buf{output_, start + arena.size() + nodes.size() * 4 + 64};

  // Only containers need a recursive call. Keep scalar children in this frame.
  auto scalar = [&](std::size_t idx) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    const auto& n = nodes[idx];
    switch (n.kind) {
      case DomKind::Null:
        buf.ensure(1);
        *buf.cur++ = static_cast<char>(0xf6);
        return true;
      case DomKind::Bool:
        buf.ensure(1);
        *buf.cur++ = static_cast<char>(n.aux != 0 ? 0xf5 : 0xf4);
        return true;
      case DomKind::Int64:
        buf.ensure(9);
        buf.cur += encode_int9(buf.cur, std::bit_cast<std::int64_t>(n.bits()));
        return true;
      case DomKind::Uint64:
        buf.ensure(9);
        buf.cur += encode_int9(buf.cur, static_cast<std::uint64_t>(n.bits()));
        return true;
      case DomKind::Double:
        buf.ensure(9);
        *buf.cur++ = static_cast<char>(0xfb);
        detail::store_be<std::uint64_t>(buf.cur, n.bits());
        buf.cur += 8;
        return true;
      case DomKind::String: {
        const auto s = ::hosq::detail::DomInternalAccess::string_at(dom, n);
        buf.put_bytes_str(3, s.data(), s.size());
        return true;
      }
      case DomKind::Binary:
        buf.put_bytes_str(2, arena.data() + n.offset(), n.count);
        return true;
      default:
        return false;
    }
  };
  auto emit = [&](auto&& self, std::size_t idx, std::size_t cur_depth) -> bool {
    const auto& n = nodes[idx];
    auto child = [&](std::uint32_t i) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      const auto kind = nodes[i].kind;
      if (kind == DomKind::Array || kind == DomKind::Object) return self(self, i, cur_depth + 1);
      return scalar(i);
    };
    switch (n.kind) {
      case DomKind::Array: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        buf.put_head(4, n.count);
        for (std::uint32_t pos = ::hosq::detail::dom_first_child(n);
             pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling) {
          if (!child(pos)) return false;
        }
        return true;
      }
      case DomKind::Object: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        buf.put_head(5, n.count);
        for (std::uint32_t k = ::hosq::detail::dom_first_child(n);
             k != ::hosq::detail::kDomNullIdx;) {
          const std::uint32_t v = nodes[k].next_sibling;
          if (nodes[k].kind == DomKind::String) [[likely]] {
            const auto key = ::hosq::detail::DomInternalAccess::string_at(dom, nodes[k]);
            buf.put_bytes_str(3, key.data(), key.size());
          } else if (!child(k)) {
            return false;
          }
          if (!child(v)) return false;
          k = nodes[v].next_sibling;
        }
        return true;
      }
      default:
        return scalar(idx);
    }
  };

  if (!buf.finish(emit(emit, ::hosq::detail::DomInternalAccess::root(dom), depth_)))
    return ::hosq::detail::encode_dom_node(dom, *this);
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::try_write_string_mapping(
    const MappingValue<std::string, std::string>& value) -> bool {
  if constexpr (MaxOutput != std::numeric_limits<std::size_t>::max()) {
    return false;
  } else {
    if (!this->ready() || depth_ >= MaxDepth) [[unlikely]]
      return false;
    const auto& entries = value.entries();
    const char* const out_begin = this->output_.data();
    const char* const out_end = out_begin + this->output_.size();
    const bool check_alias = !this->output_.empty();
    std::size_t bytes = 9;
    for (const auto& [k, v] : entries) {
      if (check_alias) {
        if ((!k.empty() && !std::less<const char*>{}(k.data(), out_begin) &&
             !std::less<const char*>{}(out_end, k.data())) ||
            (!v.empty() && !std::less<const char*>{}(v.data(), out_begin) &&
             !std::less<const char*>{}(out_end, v.data())))
          return false;
      }
      if ((options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(k)) ||
          (options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(v)))
        return false;
      bytes += k.size() + v.size() + 10;
    }
    if (!before_value()) return true;
    flush();
    const std::size_t start = this->output_.size();
    auto emit = [&](char* data, std::size_t) noexcept -> std::size_t {
      char* cur = data + start;
      cur += encode_head(cur, 5, entries.size());
      for (const auto& [k, v] : entries) {
        cur += encode_head(cur, 3, k.size());
        cur = std::ranges::copy(k, cur).out;
        cur += encode_head(cur, 3, v.size());
        cur = std::ranges::copy(v, cur).out;
      }
      return static_cast<std::size_t>(cur - data);
    };
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    this->output_.resize_and_overwrite(start + bytes, emit);
#else
    this->output_.resize(start + bytes);
    this->output_.resize(emit(this->output_.data(), this->output_.size()));
#endif
    (void)after_value();
    return true;
  }
}

namespace fast_doc_detail {

constexpr auto accepts_key(std::string_view key) -> bool {
  return ::hosq::detail::invalid_utf8_offset(key) == key.size();
}

template <class W>
using DirectObject =
    ::hosq::detail::DirectObject<W, accepts_key, /*AllowNull=*/true, detail::EncodeTypedArray>;

template <auto Config, std::size_t MaxOutput>
struct FastEmitter {
  static constexpr auto options = Writer<Config, MaxOutput>::options;
  static constexpr std::size_t MaxDepth = options.max_depth;
  ::hosq::detail::DirectOutput buf;
  using W = Writer<Config, MaxOutput>;

  HOSQ_ALWAYS_INLINE auto emit_string(std::string_view s) -> bool {
    if ((options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(s))) [[unlikely]]
      return false;
    buf.ensure(s.size() + 9);
    buf.cur += W::encode_head(buf.cur, 3, s.size());
    if (!s.empty()) std::memcpy(buf.cur, s.data(), s.size());
    buf.cur += s.size();
    return true;
  }

  template <class Seq>
  HOSQ_ALWAYS_INLINE auto emit_sequence(const Seq& v, std::size_t depth) -> bool {
    using T = typename Seq::value_type;
    if (depth >= MaxDepth) [[unlikely]]
      return false;
    if constexpr (std::floating_point<T>) {
      buf.ensure(v.size() * (sizeof(T) + 1) + 9);
      char* cur = buf.cur;
      cur += W::encode_head(cur, 4, v.size());
      for (T item : v) {
        if constexpr (std::same_as<T, float>) {
          *cur++ = static_cast<char>(0xfa);
          detail::store_be(cur, std::bit_cast<std::uint32_t>(item));
        } else {
          *cur++ = static_cast<char>(0xfb);
          detail::store_be(cur, std::bit_cast<std::uint64_t>(item));
        }
        cur += sizeof(T);
      }
      buf.cur = cur;
      return true;
    } else if constexpr (std::integral<T> && !std::same_as<T, bool>) {
      buf.ensure(9);
      buf.cur += W::encode_head(buf.cur, 4, v.size());
      for (std::size_t i = 0; i < v.size();) {
        const auto stop = i + buf.template batch<9>(v.size() - i);
        auto* cur = buf.cur;
        for (; i < stop; ++i) cur += W::encode_int9(cur, v[i]);
        buf.cur = cur;
      }
      return true;
    } else {
      buf.ensure(9);
      buf.cur += W::encode_head(buf.cur, 4, v.size());
      for (const auto& item : v) {
        if (!emit_storage(item, depth + 1)) return false;
      }
      return true;
    }
  }

  template <class T>
  HOSQ_ALWAYS_INLINE auto emit_storage(const T& v, std::size_t depth) -> bool {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::same_as<U, std::nullptr_t>) {
      buf.ensure(1);
      *buf.cur++ = static_cast<char>(0xf6);
      return true;
    } else if constexpr (std::same_as<U, bool>) {
      buf.ensure(1);
      *buf.cur++ = static_cast<char>(v ? 0xf5 : 0xf4);
      return true;
    } else if constexpr (std::integral<U>) {
      buf.ensure(9);
      buf.cur += W::encode_int9(buf.cur, v);
      return true;
    } else if constexpr (std::same_as<U, float>) {
      buf.ensure(5);
      *buf.cur++ = static_cast<char>(0xfa);
      detail::store_be(buf.cur, std::bit_cast<std::uint32_t>(v));
      buf.cur += 4;
      return true;
    } else if constexpr (std::same_as<U, double>) {
      buf.ensure(9);
      *buf.cur++ = static_cast<char>(0xfb);
      detail::store_be(buf.cur, std::bit_cast<std::uint64_t>(v));
      buf.cur += 8;
      return true;
    } else if constexpr (std::same_as<U, std::string> || std::same_as<U, std::string_view>) {
      return emit_string(v);
    } else if constexpr (::hosq::detail::is_specialization_v<U, std::optional>) {
      if (!v.has_value()) return false;
      return emit_storage(*v, depth);
    } else if constexpr (::hosq::detail::is_writer_sequence_v<U>) {
      return emit_sequence(v, depth);
    } else if constexpr (::hosq::detail::ObjectSchemaT<U>) {
      return emit_object(v, depth);
    } else {
      return false;
    }
  }

  // Ordinary arrays and RFC 8746 arrays share span storage. Keep the encoder
  // step through outer containers so only the declared leaves receive tags.
  template <bool InSequence = false, class Val, auto Step>
  HOSQ_ALWAYS_INLINE auto emit_elem_value(const Val& v, std::size_t depth, Pipeline<Step>) -> bool {
    using S = std::remove_cvref_t<decltype(Step)>;
    if constexpr (::hosq::detail::is_specialization_v<S, detail::EncodeTypedArray>) {
      if (depth >= MaxDepth) return false;
      const auto bytes = v.size_bytes();
      buf.ensure(11 + bytes);
      *buf.cur++ = static_cast<char>(0xd8);
      *buf.cur++ = static_cast<char>(detail::array_tag<typename Val::value_type>());
      buf.cur += W::encode_head(buf.cur, 2, bytes);
      // Inline short payloads without reading past either end of the span.
      if (InSequence && bytes >= 16 && bytes <= 32) {
        const auto* src = ::hosq::detail::char_data(v.data());
        std::memcpy(buf.cur, src, 16);
        std::memcpy(buf.cur + bytes - 16, src + bytes - 16, 16);
      } else if (bytes) {
        std::memcpy(buf.cur, v.data(), bytes);
      }
      buf.cur += bytes;
      return true;
    } else if constexpr (::hosq::detail::is_specialization_v<S, encode::detail::TypedArrayImpl>) {
      using Child = typename S::element_type;
      if constexpr (std::is_arithmetic_v<typename Child::storage_type>) {
        return emit_sequence(v, depth);
      } else {
        if (depth >= MaxDepth) return false;
        buf.ensure(9);
        buf.cur += W::encode_head(buf.cur, 4, v.size());
        for (const auto& item : v) {
          if (!emit_elem_value<true>(item, depth + 1, typename Child::encoder_type{})) return false;
        }
        return true;
      }
    } else if constexpr (::hosq::detail::is_specialization_v<S, encode::detail::TypedOptionalImpl>) {
      return v && emit_elem_value<InSequence>(*v, depth, typename S::element_type::encoder_type{});
    } else if constexpr (::hosq::detail::IsMappingValue<Val>::value) {
      if (depth >= MaxDepth) [[unlikely]]
        return false;
      buf.ensure(9);
      buf.cur += W::encode_head(buf.cur, 5, v.size());
      for (const auto& [k, item] : v.entries()) {
        if (k.size() >= 8 && k.size() <= 23 && item.size() <= 23) {
          buf.ensure(k.size() + item.size() + 2);
          auto* p = buf.cur;
          if (::hosq::detail::copy_ascii_key(p + 1, k)) {
            if ((options.check_utf8 && !::hosq::detail::valid_map_text(item))) return false;
            *p = static_cast<char>(0x60 + k.size());
            p += k.size() + 1;
            *p++ = static_cast<char>(0x60 + item.size());
            // The wire length precedes the payload. There is no terminator.
            // NOLINTNEXTLINE(bugprone-not-null-terminated-result)
            if (!item.empty()) std::memcpy(p, item.data(), item.size());
            buf.cur = p + item.size();
            continue;
          }
        }
        if (!emit_string(k) || !emit_string(item)) return false;
      }
      return true;
    } else {
      return emit_storage(v, depth);
    }
  }

  template <class T>
  HOSQ_ALWAYS_INLINE auto emit_object(const T& obj, std::size_t depth) -> bool {
    if (depth >= MaxDepth) [[unlikely]]
      return false;
    std::size_t count = 0;
    std::apply(
        [&](const auto&... entry) -> void {
          ((count += [&]() -> std::size_t {
             using Raw = std::remove_cvref_t<decltype(entry)>;
             if constexpr (::hosq::detail::IsOmitAbsentField<Raw>::value)
               return (*entry).has_value() ? 1 : 0;
             else
               return 1;
           }()),
           ...);
        },
        ::hosq::detail::as_tuple(obj));
    buf.ensure(9);
    buf.cur += W::encode_head(buf.cur, 5, count);
    auto emit_member = [&]<class Entry>(const Entry& entry) -> bool {
      using Raw = std::remove_cvref_t<Entry>;
      if constexpr (::hosq::detail::IsOmitAbsentField<Raw>::value) {
        if (!(*entry).has_value()) return true;
      }
      static constexpr auto key = Raw::key_literal;
      if constexpr (key.size() <= 23) {
        static constexpr auto kEnc = []() -> auto {
          std::array<char, 1 + key.size()> b{};
          b[0] = static_cast<char>((3u << 5) | key.size());
          std::copy_n(key.data(), key.size(), b.data() + 1);
          return b;
        }();
        buf.ensure(kEnc.size());
        std::memcpy(buf.cur, kEnc.data(), kEnc.size());
        buf.cur += kEnc.size();
      } else {
        buf.ensure(key.size() + 9);
        buf.cur += W::encode_head(buf.cur, 3, key.size());
        std::memcpy(buf.cur, key.data(), key.size());
        buf.cur += key.size();
      }
      return emit_elem_value(*entry, depth + 1, typename Raw::value_type::encoder_type{});
    };
    return std::apply([&](const auto&... entry) -> bool { return (emit_member(entry) && ...); },
                      ::hosq::detail::as_tuple(obj));
  }
};

}  // namespace fast_doc_detail

template <auto Config, std::size_t MaxOutput>
template <class T>
inline auto Writer<Config, MaxOutput>::try_encode_document(const T& value) -> bool {
  if constexpr (options.shortest_numbers) return false;
  constexpr bool is_single_record_array =
      ::hosq::detail::record_encode::is_single_record_array<Writer, T, true>();
  if constexpr (MaxOutput != std::numeric_limits<std::size_t>::max() || is_single_record_array ||
                !fast_doc_detail::DirectObject<Writer>::template accepts<T>()) {
    return false;
  } else {
    if (!this->output_.empty() || !this->ready() || depth_ != 0 || root_) [[unlikely]]
      return false;
    using Emitter = fast_doc_detail::FastEmitter<Config, MaxOutput>;
    Emitter emitter{.buf = {this->output_, value, ::hosq::detail::BinaryDocumentSize::estimate<T>}};
    if (!emitter.buf.finish(emitter.emit_object(value, 0))) [[unlikely]]
      return false;
    root_ = true;
    return true;
  }
}

}  // namespace hosq::cbor

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto WriterTraits<cbor::Writer<D, O>>::write_key(cbor::Writer<D, O>& writer)
    -> bool {
  return writer.template write_const_key<Name>();
}

template <auto D, std::size_t O>
auto WriterTraits<cbor::Writer<D, O>>::try_write_string_mapping(
    cbor::Writer<D, O>& writer, const MappingValue<std::string, std::string>& value) -> bool {
  return writer.try_write_string_mapping(value);
}

template <auto D, std::size_t O>
template <class T>
auto WriterTraits<cbor::Writer<D, O>>::try_encode_document(cbor::Writer<D, O>& writer,
                                                           const T& value) -> bool {
  return writer.try_encode_document(value);
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<cbor::Writer<D, O>>::operator()(DomView dom, cbor::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
