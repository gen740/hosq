#pragma once

#include <array>
#include <string_view>

#include "hosq/bytes_view.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/binary_document_size.hh"
#include "hosq/detail/binary_map_text.hh"
#include "hosq/detail/binary_record_writer.hh"
#include "hosq/detail/buffered_binary_writer.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/direct_object.hh"
#include "hosq/detail/direct_output.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/dom.hh"
#include "hosq/extended_value_types.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/format/detail/shortest_float.hh"
#include "hosq/mapping_value.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::msgpack::detail {

using ::hosq::detail::wire_integer::store_be;

}

namespace hosq::msgpack {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
  bool shortest_numbers = false;
};

namespace fast_doc_detail {

template <auto Config, std::size_t MaxOutput>
struct FastEmitter;

}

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

  struct Frame {
    bool map{};
    bool key = true;
    std::uint64_t count = 0;
    std::size_t header{};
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

  auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_binary(BytesView value) -> bool;

  auto write_extension(std::int8_t type, BytesView value) -> bool;

  auto write_semantic(const InstantValue& value) -> bool;

  auto write_semantic(const ExtensionValue& value) -> bool;

  auto write_dom(DomView dom) -> bool;

  auto try_write_string_mapping(const MappingValue<std::string, std::string>& value) -> bool;

  template <class T>
  auto try_encode_document(const T& value) -> bool;

 private:
  friend struct fast_doc_detail::FastEmitter<Config, MaxOutput>;
  // Branchless multi-byte integer encoding for 64-bit values into a buffer
  // with >= 9 writable bytes. Narrower types keep the compact branching path.
  template <std::integral T>
  HOSQ_ALWAYS_INLINE static auto encode_int9(char* buf, T value) noexcept -> std::size_t;

  template <std::integral T>
  HOSQ_ALWAYS_INLINE static auto encode_integer(char* buf, T value) -> std::size_t;

  template <std::integral T>
  HOSQ_ALWAYS_INLINE auto put_integer(T value) -> bool;

  using Base::output_;
  struct RecordWire;
  friend struct ::hosq::detail::binary_record::Cursor<Writer>;
  friend SemanticBase;

  HOSQ_ALWAYS_INLINE void write_structure(TokenType type);

  HOSQ_COLD_NOINLINE auto patch_large_header(Frame frame, bool map) -> bool;

  auto write_string_unaliased(std::string_view value) -> bool;

  auto write_extension_unaliased(std::int8_t type, std::string_view sv) -> bool;

  auto before_value() -> bool;

  auto after_value() -> bool;

  auto sized_marker(unsigned base, std::size_t n) -> bool;

  std::array<Frame, MaxDepth> frames_;
  std::size_t depth_ = 0;
  bool root_ = false;
};

}  // namespace hosq::msgpack

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<msgpack::Writer<D, O>> {
  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T&) noexcept -> std::size_t {
    if constexpr (O != std::numeric_limits<std::size_t>::max()) return 0;
    // The DOM emitter requires a complete upper bound before it starts.
    if constexpr (std::same_as<T, Dom>) return 0;
    return n + 256;
  }

  using native_record_traits = WriterTraits;
  static constexpr Format format = Format::msgpack;
  static constexpr bool is_binary_format = true;

  template <StringLiteral Name>
  static HOSQ_ALWAYS_INLINE auto write_key(msgpack::Writer<D, O>& writer) -> bool;

  static auto try_write_string_mapping(msgpack::Writer<D, O>& writer,
                                       const MappingValue<std::string, std::string>& value) -> bool;

  template <class T>
  static auto try_encode_document(msgpack::Writer<D, O>& writer, const T& value) -> bool;
};

static_assert(WriterConcept<msgpack::Writer<>>);

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<msgpack::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<msgpack::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

template <auto D, std::size_t O>
struct EncodeDom<msgpack::Writer<D, O>> {
  auto operator()(DomView dom, msgpack::Writer<D, O>& writer) const -> bool;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::msgpack {

// Wire rules for the shared record cursor. The caller reserves up to nine
// header bytes for outer arrays and bounds nested lengths to uint16.
template <auto Config, std::size_t MaxOutput>
struct Writer<Config, MaxOutput>::RecordWire {
  static constexpr unsigned small_array_max = 15, small_map_max = 15, small_text_max = 31;
  static constexpr unsigned array_marker = 0x90, map_marker = 0x80, text_marker = 0xa0;
  static constexpr unsigned false_marker = 0xc2, float_marker = 0xca, double_marker = 0xcb;

  static auto can_patch_array(const Writer& w, std::size_t n) -> bool {
    return n <= 0xffffffffULL && (w.depth_ <= 1 || can_append(w.frames_[w.depth_ - 2].count));
  }

  static auto can_append(std::uint64_t n) -> bool { return n < 0xffffffffULL; }

  static auto array_count(Frame& frame) -> auto& { return frame.count; }

  static auto array_frame(std::size_t offset) -> Frame { return {false, true, 0, offset}; }

  static HOSQ_ALWAYS_INLINE auto append_array_header(char* out, std::size_t n) -> char* {
    if (n <= 0xffffu) {
      out[0] = static_cast<char>(0xdc);
      detail::store_be(out + 1, static_cast<std::uint16_t>(n));
      return out + 3;
    }
    out[0] = static_cast<char>(0xdd);
    detail::store_be(out + 1, static_cast<std::uint32_t>(n));
    return out + 5;
  }

  static HOSQ_ALWAYS_INLINE auto append_text_header(char* out, std::size_t n) -> char* {
    if (n <= 255) {
      *out++ = static_cast<char>(0xd9);
      *out++ = static_cast<char>(n);
    } else {
      *out++ = static_cast<char>(0xda);
      detail::store_be(out, static_cast<std::uint16_t>(n));
      out += 2;
    }
    return out;
  }
};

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
  requires(MaxOutput == std::numeric_limits<std::size_t>::max() &&
           !Writer<Config, MaxOutput>::options.shortest_numbers &&
           ::hosq::detail::record_encode::is_record<Writer<Config, MaxOutput>, Row, true>())
void Writer<Config, MaxOutput>::write_records(std::span<const Row> rows) {
  ::hosq::detail::binary_record::Cursor<Writer>::template write<MaxDepth>(*this, rows);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::check_string_size(std::size_t n) -> bool {
  if (n > 0xffffffffULL || n > MaxOutput)
    return fail_flushed(ErrorCode::output_too_large,
                        "MessagePack string length exceeds uint32/output limit");
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready() || !this->valid_string(value) || !before_value()) return false;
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
  if (!this->ready() || !check_string_size(view.size()) || !before_value()) [[unlikely]]
    return false;
  if constexpr ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(view) != view.size())) {
    return fail_flushed(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if constexpr (view.size() <= 31) {
    static constexpr auto kEncoded = []() -> auto {
      constexpr auto v = Name.view();
      std::array<char, 1 + v.size()> buf{};
      buf[0] = static_cast<char>(0xa0 + v.size());
      for (std::size_t i = 0; i < v.size(); ++i) buf[1 + i] = v[i];
      return buf;
    }();
    if (!put_bytes(kEncoded.data(), kEncoded.size())) [[unlikely]]
      return false;
    return after_value();
  }
  return write_string_unaliased(view);
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if constexpr (sizeof(T) > 8)
    return fail_flushed(ErrorCode::unsupported_type,
                        "MessagePack integers wider than 64 bits are unsupported");
  return put_integer(value) && after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if constexpr (std::same_as<T, float>) {
    std::array<char, 5> buf{};
    buf[0] = static_cast<char>(0xca);
    detail::store_be(buf.data() + 1, std::bit_cast<std::uint32_t>(value));
    if (!put_bytes(buf.data(), 5)) [[unlikely]]
      return false;
  } else {
    double converted{};
    if (!this->binary_double(value, converted)) [[unlikely]] {
      flush();
      return false;
    }
    if constexpr (options.shortest_numbers) {
      if (const auto bits = ::hosq::detail::exact_float_bits<std::uint32_t>(converted)) {
        std::array<char, 5> bytes{};
        bytes[0] = static_cast<char>(0xca);
        detail::store_be(bytes.data() + 1, *bits);
        return put_bytes(bytes.data(), bytes.size()) && after_value();
      }
    }
    std::array<char, 9> buf{};
    buf[0] = static_cast<char>(0xcb);
    detail::store_be(buf.data() + 1, std::bit_cast<std::uint64_t>(converted));
    if (!put_bytes(buf.data(), 9)) [[unlikely]]
      return false;
  }
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
template <class T>
  requires(std::same_as<T, float> || std::same_as<T, double>)
auto Writer<Config, MaxOutput>::try_write_real_array(std::span<const T> values) -> bool {
  if constexpr (options.shortest_numbers) return false;
  if (depth_ >= MaxDepth || values.size() > 65535) return false;
  constexpr auto width = 1 + sizeof(T);
  const std::size_t head_len = values.size() <= 15 ? 1 : 3;
  const auto bytes = head_len + width * values.size();
  const auto limit = std::min(MaxOutput, this->output_.max_size());
  if (logical_size() > limit || bytes > limit - logical_size()) return false;
  auto write_head_and_items = [&](char* dst) noexcept -> void {
    if (values.size() <= 15) {
      *dst++ = static_cast<char>(0x90 + values.size());
    } else {
      *dst++ = static_cast<char>(0xdc);
      detail::store_be(dst, static_cast<std::uint16_t>(values.size()));
      dst += 2;
    }
    for (T item : values) {
      if constexpr (std::same_as<T, float>) {
        *dst++ = static_cast<char>(0xca);
        detail::store_be(dst, std::bit_cast<std::uint32_t>(item));
      } else {
        *dst++ = static_cast<char>(0xcb);
        detail::store_be(dst, std::bit_cast<std::uint64_t>(item));
      }
      dst += sizeof(T);
    }
  };
  if (bytes <= buf_.size() - buf_len_) {
    if (!this->ready() || !before_value()) return true;
    write_head_and_items(buf_.data() + buf_len_);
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
    this->output_.resize_and_overwrite(start + bytes,
                                       [&](char* data, std::size_t n) noexcept -> std::size_t {
                                         write_head_and_items(data + start);
                                         return n;
                                       });
#else
    this->output_.resize(start + bytes);
    write_head_and_items(this->output_.data() + start);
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
    return fail_flushed(ErrorCode::depth_limit_exceeded, "MessagePack writer depth");
  const std::size_t n = values.size();
  if (n > 0xffffffffULL) [[unlikely]]
    return fail_flushed(ErrorCode::output_too_large, "MessagePack container count exceeds uint32");
  if (n <= 15) [[likely]] {
    if (!put_byte(0x90 + n)) return false;
  } else if (n <= 65535) {
    std::array<char, 3> hdr{};
    hdr[0] = static_cast<char>(0xdc);
    detail::store_be(hdr.data() + 1, static_cast<std::uint16_t>(n));
    if (!put_bytes(hdr.data(), 3)) return false;
  } else {
    std::array<char, 5> hdr{};
    hdr[0] = static_cast<char>(0xdd);
    detail::store_be(hdr.data() + 1, static_cast<std::uint32_t>(n));
    if (!put_bytes(hdr.data(), 5)) return false;
  }
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (n <= (buf_.size() - buf_len_) / 9) {
      auto* dst = buf_.data() + buf_len_;
      for (T value : values) dst += encode_int9(dst, value);
      buf_len_ = static_cast<std::size_t>(dst - buf_.data());
      return after_value();
    }
  }
  for (T value : values)
    if (!put_integer(value)) [[unlikely]]
      return false;
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  return this->ready() && before_value() && put_byte(value ? 0xc3 : 0xc2) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  return this->ready() && before_value() && put_byte(0xc0) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView value) -> bool {
  if (!this->ready() || !check_string_size(value.size()) || !before_value()) return false;
  const auto sv = value.as_string_view();
  if (this->aliases_output(sv)) [[unlikely]] {
    const std::string copy(sv);
    return sized_marker(0xc4, copy.size()) && put_bytes(copy.data(), copy.size()) && after_value();
  }
  return sized_marker(0xc4, sv.size()) && put_bytes(sv.data(), sv.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_extension(std::int8_t type, BytesView value) -> bool {
  if (!this->ready() || !check_string_size(value.size()) || !before_value()) return false;
  const auto sv = value.as_string_view();
  if (this->aliases_output(sv)) [[unlikely]] {
    const std::string copy(sv);
    return write_extension_unaliased(type, copy);
  }
  return write_extension_unaliased(type, sv);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const InstantValue& value) -> bool {
  if (!this->ready()) return false;
  if (value.nanoseconds >= 1000000000)
    return this->fail(ErrorCode::out_of_range, "MessagePack timestamp nanoseconds exceed 999999999");
  std::array<std::uint8_t, 12> payload{};
  auto put = [&](std::uint64_t bits, unsigned start, unsigned width) -> auto {
    for (unsigned i = 0; i < width; ++i)
      payload[start + i] = static_cast<std::uint8_t>(bits >> (8 * (width - i - 1)));
  };
  unsigned size{};
  if (value.seconds >= 0 && value.seconds <= 0xffffffffLL && value.nanoseconds == 0) {
    size = 4;
    put(static_cast<std::uint64_t>(value.seconds), 0, 4);
  } else if (value.seconds >= 0 && value.seconds <= 0x3ffffffffLL) {
    size = 8;
    put((std::uint64_t{value.nanoseconds} << 34) | static_cast<std::uint64_t>(value.seconds), 0, 8);
  } else {
    size = 12;
    put(value.nanoseconds, 0, 4);
    put(static_cast<std::uint64_t>(value.seconds), 4, 8);
  }
  return write_extension(-1, BytesView(payload.data(), size));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_semantic(const ExtensionValue& value) -> bool {
  if (!this->ready()) return false;
  if (value.type == -1) {
    const auto size = value.payload.size();
    if (size != 4 && size != 8 && size != 12)
      return this->fail(ErrorCode::invalid_length,
                        "MessagePack timestamp requires 4, 8, or 12 bytes");
    if (size != 4) {
      std::uint32_t nanos = 0;
      for (unsigned i = 0; i < 4; ++i)
        nanos = (nanos << 8) | std::to_integer<std::uint8_t>(value.payload[i]);
      if (size == 8) nanos >>= 2;
      if (nanos >= 1000000000)
        return this->fail(ErrorCode::out_of_range,
                          "MessagePack timestamp nanoseconds exceed 999999999");
    }
  }
  return write_extension(
      value.type, BytesView(::hosq::detail::byte_data(value.payload.data()), value.payload.size()));
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::encode_int9(char* buf, T value) noexcept
    -> std::size_t {
  if constexpr (sizeof(T) == 8 && std::endian::native == std::endian::little) {
    const auto bits = static_cast<std::uint64_t>(value);
    const bool negative = std::is_signed_v<T> && (bits >> 63) != 0;
    if (bits <= 127 || (negative && ~bits <= 31)) {
      buf[0] = static_cast<char>(bits);
      return 1;
    }
    // Negative payloads reserve a sign bit. Folding it into the magnitude
    // gives both marker families the same width thresholds.
    const auto magnitude = negative ? (~bits << 1) : bits;
    const unsigned k = static_cast<unsigned>(magnitude > 0xffu) +
                       static_cast<unsigned>(magnitude > 0xffffu) +
                       static_cast<unsigned>(magnitude > 0xffffffffu);
    const unsigned n = 1u << k;
    buf[0] = static_cast<char>((negative ? 0xd0u : 0xccu) + k);
    const std::uint64_t payload = ::hosq::detail::wire_integer::reverse(bits) >> (64u - 8u * n);
    std::memcpy(buf + 1, &payload, sizeof(payload));
    return 1u + n;
  } else {
    return encode_integer(buf, value);
  }
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::encode_integer(char* buf, T value)
    -> std::size_t {
  std::size_t len = 0;
  if constexpr (std::is_signed_v<T>) {
    if (value < 0) {
      const auto v = static_cast<std::int64_t>(+value);
      if (v >= -32) {
        buf[0] = static_cast<char>(static_cast<unsigned char>(v));
        len = 1;
      } else if (v >= -128) {
        buf[0] = static_cast<char>(0xd0);
        buf[1] = static_cast<char>(static_cast<std::int8_t>(v));
        len = 2;
      } else if (v >= -32768) {
        buf[0] = static_cast<char>(0xd1);
        detail::store_be(buf + 1, static_cast<std::uint16_t>(v));
        len = 3;
      } else if (v >= std::numeric_limits<std::int32_t>::min()) {
        buf[0] = static_cast<char>(0xd2);
        detail::store_be(buf + 1, static_cast<std::uint32_t>(v));
        len = 5;
      } else {
        buf[0] = static_cast<char>(0xd3);
        detail::store_be(buf + 1, static_cast<std::uint64_t>(v));
        len = 9;
      }
      return len;
    }
  }
  const auto v = static_cast<std::uint64_t>(+value);
  if (v <= 127) {
    buf[0] = static_cast<char>(v);
    len = 1;
  } else if (v <= 255) {
    buf[0] = static_cast<char>(0xcc);
    buf[1] = static_cast<char>(v);
    len = 2;
  } else if (v <= 65535) {
    buf[0] = static_cast<char>(0xcd);
    detail::store_be(buf + 1, static_cast<std::uint16_t>(v));
    len = 3;
  } else if (v <= 0xffffffffULL) {
    buf[0] = static_cast<char>(0xce);
    detail::store_be(buf + 1, static_cast<std::uint32_t>(v));
    len = 5;
  } else {
    buf[0] = static_cast<char>(0xcf);
    detail::store_be<std::uint64_t>(buf + 1, v);
    len = 9;
  }
  return len;
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::put_integer(T value) -> bool {
  if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
    if (buf_.size() - buf_len_ >= 9) [[likely]] {
      buf_len_ += encode_int9(buf_.data() + buf_len_, value);
      return true;
    }
  }
  std::array<char, 9> tmp{};
  const auto size = encode_int9(tmp.data(), value);
  return put_bytes(tmp.data(), size);
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) [[unlikely]] {
      (void)fail_flushed(ErrorCode::depth_limit_exceeded, "MessagePack writer depth");
      return;
    }
    if (!before_value()) [[unlikely]]
      return;
    const bool map = type == TokenType::ObjectBegin;
    const auto start = logical_size();
    if (!put_byte(map ? 0x80 : 0x90)) [[unlikely]]
      return;
    frames_[depth_++] = Frame{map, true, 0, start};
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool map = type == TokenType::ObjectEnd;
    if (depth_ == 0 || frames_[depth_ - 1].map != map || (map && !frames_[depth_ - 1].key))
        [[unlikely]] {
      (void)fail_flushed(ErrorCode::invalid_state, "mismatched or incomplete MessagePack container");
      return;
    }
    const auto frame = frames_[--depth_];
    if (frame.count <= 15) [[likely]] {
      const char marker = static_cast<char>((map ? 0x80 : 0x90) + frame.count);
      if (frame.header >= this->output_.size()) [[likely]] {
        buf_[frame.header - this->output_.size()] = marker;
      } else {
        this->output_[frame.header] = marker;
      }
    } else {
      if (!patch_large_header(frame, map)) return;
    }
    (void)after_value();
    return;
  }
  if (type == TokenType::End) {
    if (depth_ != 0 || !root_) [[unlikely]] {
      (void)fail_flushed(ErrorCode::invalid_state, "unfinished MessagePack document");
      return;
    }
    flush();
    this->finished_ = true;
    return;
  }
  (void)fail_flushed(ErrorCode::invalid_token, "unexpected MessagePack writer token");
}

template <auto Config, std::size_t MaxOutput>
HOSQ_COLD_NOINLINE inline auto Writer<Config, MaxOutput>::patch_large_header(Frame frame, bool map)
    -> bool {
  flush();
  const unsigned n = frame.count <= 65535 ? 2 : 4;
  std::array<char, 5> header{};
  header[0] = static_cast<char>(map ? (n == 2 ? 0xde : 0xdf) : (n == 2 ? 0xdc : 0xdd));
  for (unsigned i = 0; i < n; ++i)
    header[1 + i] = static_cast<char>(frame.count >> (8 * (n - i - 1)));
  if (!this->room(n)) return false;
  this->output_.replace(frame.header, 1, header.data(), 1 + n);
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string_unaliased(std::string_view value) -> bool {
  if (value.size() <= 31) {
    if constexpr (MaxOutput == std::numeric_limits<std::size_t>::max()) {
      if (buf_.size() - buf_len_ >= 1 + value.size()) [[likely]] {
        buf_[buf_len_++] = static_cast<char>(0xa0 + value.size());
        if (!value.empty()) std::memcpy(buf_.data() + buf_len_, value.data(), value.size());
        buf_len_ += value.size();
        return after_value();
      }
    }
    std::array<char, 32> buf{};
    buf[0] = static_cast<char>(0xa0 + value.size());
    if (!value.empty()) std::memcpy(buf.data() + 1, value.data(), value.size());
    if (!put_bytes(buf.data(), 1 + value.size())) return false;
    return after_value();
  }
  return sized_marker(0xd9, value.size()) && put_bytes(value.data(), value.size()) && after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_extension_unaliased(std::int8_t type,
                                                                 std::string_view sv) -> bool {
  unsigned fixed = 0;
  switch (sv.size()) {
    case 1:
      fixed = 0xd4;
      break;
    case 2:
      fixed = 0xd5;
      break;
    case 4:
      fixed = 0xd6;
      break;
    case 8:
      fixed = 0xd7;
      break;
    case 16:
      fixed = 0xd8;
      break;
    default:
      break;
  }
  if (fixed) {
    if (!put_byte(fixed)) return false;
  } else if (!sized_marker(0xc7, sv.size()))
    return false;
  return put_byte(static_cast<unsigned char>(type)) && put_bytes(sv.data(), sv.size()) &&
         after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::before_value() -> bool {
  if (depth_ == 0 && root_)
    return fail_flushed(ErrorCode::invalid_state, "MessagePack root already written");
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
  if (f.map) {
    f.key = !f.key;
    if (!f.key) return true;
  }
  if (f.count == 0xffffffffULL)
    return fail_flushed(ErrorCode::output_too_large, "MessagePack container count exceeds uint32");
  ++f.count;
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::sized_marker(unsigned base, std::size_t n) -> bool {
  std::array<char, 5> buf{};
  std::size_t len = 0;
  if (n <= 255) {
    buf[0] = static_cast<char>(base);
    buf[1] = static_cast<char>(n);
    len = 2;
  } else if (n <= 65535) {
    buf[0] = static_cast<char>(base + 1);
    detail::store_be(buf.data() + 1, static_cast<std::uint16_t>(n));
    len = 3;
  } else {
    buf[0] = static_cast<char>(base + 2);
    detail::store_be(buf.data() + 1, static_cast<std::uint32_t>(n));
    len = 5;
  }
  return put_bytes(buf.data(), len);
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

  flush();
  const std::size_t start = output_.size();

  // Reserve once for all markers and payloads. Repeated references to
  // the same string or binary slice each emit their own copy.
  const auto payload = ::hosq::detail::DomInternalAccess::payload_bound(dom);
  const auto room = output_.max_size() - start;
  if (payload > room || nodes.size() > (room - payload) / 9) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  const auto max_bytes = start + static_cast<std::size_t>(payload) + nodes.size() * 9;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  output_.resize_and_overwrite(max_bytes,
                               [](char*, std::size_t n) noexcept -> std::size_t { return n; });
#else
  output_.resize(max_bytes);
#endif
  char* cur = output_.data() + start;

  auto put_str = [](char*& p, const char* data, std::size_t len) noexcept -> auto {
    if (len <= 31) [[likely]] {
      *p++ = static_cast<char>(0xa0u | len);
    } else if (len <= 0xffu) {
      *p++ = static_cast<char>(0xd9);
      *p++ = static_cast<char>(len);
    } else if (len <= 0xffffu) {
      *p++ = static_cast<char>(0xda);
      detail::store_be(p, static_cast<std::uint16_t>(len));
      p += 2;
    } else {
      *p++ = static_cast<char>(0xdb);
      detail::store_be(p, static_cast<std::uint32_t>(len));
      p += 4;
    }
    if (len != 0) {
      // Both fixed-size copies stay inside the string, even when they overlap.
      if (len >= 4 && len <= 8) {
        std::memcpy(p, data, 4);
        std::memcpy(p + len - 4, data + len - 4, 4);
      } else
        std::memcpy(p, data, len);
      p += len;
    }
  };

  // Only containers need a recursive call. Keep scalar children in this frame.
  auto scalar = [&](std::size_t idx, char*& p) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    const auto& n = nodes[idx];
    switch (n.kind) {
      case DomKind::Null:
        *p++ = static_cast<char>(0xc0);
        return true;
      case DomKind::Bool:
        *p++ = static_cast<char>(n.aux != 0 ? 0xc3 : 0xc2);
        return true;
      case DomKind::Int64:
        p += encode_int9(p, std::bit_cast<std::int64_t>(n.bits()));
        return true;
      case DomKind::Uint64:
        p += encode_int9(p, static_cast<std::uint64_t>(n.bits()));
        return true;
      case DomKind::Double:
        *p++ = static_cast<char>(0xcb);
        detail::store_be<std::uint64_t>(p, n.bits());
        p += 8;
        return true;
      case DomKind::String: {
        const auto s = ::hosq::detail::DomInternalAccess::string_at(dom, n);
        put_str(p, s.data(), s.size());
        return true;
      }
      case DomKind::Binary: {
        const std::size_t len = n.count;
        if (len <= 0xffu) {
          *p++ = static_cast<char>(0xc4);
          *p++ = static_cast<char>(len);
        } else if (len <= 0xffffu) {
          *p++ = static_cast<char>(0xc5);
          detail::store_be(p, static_cast<std::uint16_t>(len));
          p += 2;
        } else {
          *p++ = static_cast<char>(0xc6);
          detail::store_be(p, static_cast<std::uint32_t>(len));
          p += 4;
        }
        if (len != 0) {
          std::memcpy(p, arena.data() + n.offset(), len);
          p += len;
        }
        return true;
      }
      default:
        return false;
    }
  };
  auto emit = [&](auto&& self, std::size_t idx, std::size_t cur_depth, char*& p) -> bool {
    const auto& n = nodes[idx];
    auto child = [&](std::uint32_t i) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      const auto kind = nodes[i].kind;
      if (kind == DomKind::Array || kind == DomKind::Object) return self(self, i, cur_depth + 1, p);
      return scalar(i, p);
    };
    switch (n.kind) {
      case DomKind::Array: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        if (n.count <= 15) {
          *p++ = static_cast<char>(0x90u | n.count);
        } else if (n.count <= 0xffffu) {
          *p++ = static_cast<char>(0xdc);
          detail::store_be(p, static_cast<std::uint16_t>(n.count));
          p += 2;
        } else {
          *p++ = static_cast<char>(0xdd);
          detail::store_be(p, static_cast<std::uint32_t>(n.count));
          p += 4;
        }
        for (std::uint32_t pos = ::hosq::detail::dom_first_child(n);
             pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling) {
          if (!child(pos)) return false;
        }
        return true;
      }
      case DomKind::Object: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        if (n.count <= 15) {
          *p++ = static_cast<char>(0x80u | n.count);
        } else if (n.count <= 0xffffu) {
          *p++ = static_cast<char>(0xde);
          detail::store_be(p, static_cast<std::uint16_t>(n.count));
          p += 2;
        } else {
          *p++ = static_cast<char>(0xdf);
          detail::store_be(p, static_cast<std::uint32_t>(n.count));
          p += 4;
        }
        for (std::uint32_t k = ::hosq::detail::dom_first_child(n);
             k != ::hosq::detail::kDomNullIdx;) {
          const std::uint32_t v = nodes[k].next_sibling;
          if (nodes[k].kind == DomKind::String) [[likely]] {
            const auto key = ::hosq::detail::DomInternalAccess::string_at(dom, nodes[k]);
            put_str(p, key.data(), key.size());
          } else if (!child(k)) {
            return false;
          }
          if (!child(v)) return false;
          k = nodes[v].next_sibling;
        }
        return true;
      }
      default:
        return scalar(idx, p);
    }
  };

  if (!emit(emit, ::hosq::detail::DomInternalAccess::root(dom), depth_, cur)) {
    output_.resize(start);
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  output_.resize(static_cast<std::size_t>(cur - output_.data()));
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
    if (entries.size() > 0xffffffffULL) return false;
    const char* const out_begin = this->output_.data();
    const char* const out_end = out_begin + this->output_.size();
    const bool check_alias = !this->output_.empty();
    std::size_t bytes = 5;
    for (const auto& [k, v] : entries) {
      if (k.size() > 0xffffffffULL || v.size() > 0xffffffffULL) return false;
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
    const auto put_str = [](char* cur, const std::string& s) noexcept -> char* {
      const std::size_t n = s.size();
      if (n <= 31) {
        *cur++ = static_cast<char>(0xa0 | n);
      } else if (n <= 0xff) {
        *cur++ = static_cast<char>(0xd9);
        *cur++ = static_cast<char>(n);
      } else if (n <= 0xffff) {
        *cur++ = static_cast<char>(0xda);
        detail::store_be(cur, static_cast<std::uint16_t>(n));
        cur += 2;
      } else {
        *cur++ = static_cast<char>(0xdb);
        detail::store_be(cur, static_cast<std::uint32_t>(n));
        cur += 4;
      }
      return std::ranges::copy(s, cur).out;
    };
    const std::size_t start = this->output_.size();
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    this->output_.resize_and_overwrite(start + bytes,
                                       [&](char* data, std::size_t) noexcept -> std::size_t {
                                         char* cur = data + start;
                                         const std::size_t n = entries.size();
                                         if (n <= 15) {
                                           *cur++ = static_cast<char>(0x80 | n);
                                         } else if (n <= 0xffff) {
                                           *cur++ = static_cast<char>(0xde);
                                           detail::store_be(cur, static_cast<std::uint16_t>(n));
                                           cur += 2;
                                         } else {
                                           *cur++ = static_cast<char>(0xdf);
                                           detail::store_be(cur, static_cast<std::uint32_t>(n));
                                           cur += 4;
                                         }
                                         for (const auto& [k, v] : entries) {
                                           cur = put_str(cur, k);
                                           cur = put_str(cur, v);
                                         }
                                         return static_cast<std::size_t>(cur - data);
                                       });
#else
    this->output_.resize(start + bytes);
    char* cur = this->output_.data() + start;
    const std::size_t n = entries.size();
    if (n <= 15) {
      *cur++ = static_cast<char>(0x80 | n);
    } else if (n <= 0xffff) {
      *cur++ = static_cast<char>(0xde);
      detail::store_be(cur, static_cast<std::uint16_t>(n));
      cur += 2;
    } else {
      *cur++ = static_cast<char>(0xdf);
      detail::store_be(cur, static_cast<std::uint32_t>(n));
      cur += 4;
    }
    for (const auto& [k, v] : entries) {
      cur = put_str(cur, k);
      cur = put_str(cur, v);
    }
    this->output_.resize(static_cast<std::size_t>(cur - this->output_.data()));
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
using DirectObject = ::hosq::detail::DirectObject<W, accepts_key, /*AllowNull=*/true>;

template <auto Config, std::size_t MaxOutput>
struct FastEmitter {
  static constexpr auto options = Writer<Config, MaxOutput>::options;
  static constexpr std::size_t MaxDepth = options.max_depth;
  ::hosq::detail::DirectOutput buf;
  using W = Writer<Config, MaxOutput>;

  static HOSQ_ALWAYS_INLINE auto write_arr_head(char* cur, std::size_t n) -> char* {
    if (n <= 15) {
      *cur++ = static_cast<char>(0x90 | n);
    } else if (n <= 0xffff) {
      *cur++ = static_cast<char>(0xdc);
      detail::store_be(cur, static_cast<std::uint16_t>(n));
      cur += 2;
    } else {
      *cur++ = static_cast<char>(0xdd);
      detail::store_be(cur, static_cast<std::uint32_t>(n));
      cur += 4;
    }
    return cur;
  }

  static HOSQ_ALWAYS_INLINE auto write_map_head(char* cur, std::size_t n) -> char* {
    if (n <= 15) {
      *cur++ = static_cast<char>(0x80 | n);
    } else if (n <= 0xffff) {
      *cur++ = static_cast<char>(0xde);
      detail::store_be(cur, static_cast<std::uint16_t>(n));
      cur += 2;
    } else {
      *cur++ = static_cast<char>(0xdf);
      detail::store_be(cur, static_cast<std::uint32_t>(n));
      cur += 4;
    }
    return cur;
  }

  HOSQ_ALWAYS_INLINE auto emit_string(std::string_view s) -> bool {
    if (s.size() > 0xffffffffULL ||
        (options.check_utf8 && !::hosq::detail::valid_binary_owned_utf8(s))) [[unlikely]]
      return false;
    buf.ensure(s.size() + 5);
    const std::size_t n = s.size();
    if (n <= 31) {
      *buf.cur++ = static_cast<char>(0xa0 | n);
    } else if (n <= 0xff) {
      *buf.cur++ = static_cast<char>(0xd9);
      *buf.cur++ = static_cast<char>(n);
    } else if (n <= 0xffff) {
      *buf.cur++ = static_cast<char>(0xda);
      detail::store_be(buf.cur, static_cast<std::uint16_t>(n));
      buf.cur += 2;
    } else {
      *buf.cur++ = static_cast<char>(0xdb);
      detail::store_be(buf.cur, static_cast<std::uint32_t>(n));
      buf.cur += 4;
    }
    if (n != 0) std::memcpy(buf.cur, s.data(), n);
    buf.cur += n;
    return true;
  }

  template <class Seq>
  HOSQ_ALWAYS_INLINE auto emit_sequence(const Seq& v, std::size_t depth) -> bool {
    using T = typename Seq::value_type;
    if (depth >= MaxDepth || v.size() > 0xffffffffULL) [[unlikely]]
      return false;
    if constexpr (std::floating_point<T>) {
      buf.ensure(v.size() * (sizeof(T) + 1) + 5);
      char* cur = write_arr_head(buf.cur, v.size());
      for (T item : v) {
        if constexpr (std::same_as<T, float>) {
          *cur++ = static_cast<char>(0xca);
          detail::store_be(cur, std::bit_cast<std::uint32_t>(item));
        } else {
          *cur++ = static_cast<char>(0xcb);
          detail::store_be(cur, std::bit_cast<std::uint64_t>(item));
        }
        cur += sizeof(T);
      }
      buf.cur = cur;
      return true;
    } else if constexpr (std::integral<T> && !std::same_as<T, bool>) {
      buf.ensure(5);
      buf.cur = write_arr_head(buf.cur, v.size());
      for (std::size_t i = 0; i < v.size();) {
        const auto stop = i + buf.template batch<9>(v.size() - i);
        auto* cur = buf.cur;
        for (; i < stop; ++i) cur += W::encode_int9(cur, v[i]);
        buf.cur = cur;
      }
      return true;
    } else {
      buf.ensure(5);
      buf.cur = write_arr_head(buf.cur, v.size());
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
      *buf.cur++ = static_cast<char>(0xc0);
      return true;
    } else if constexpr (std::same_as<U, bool>) {
      buf.ensure(1);
      *buf.cur++ = static_cast<char>(v ? 0xc3 : 0xc2);
      return true;
    } else if constexpr (std::integral<U>) {
      buf.ensure(9);
      buf.cur += W::encode_int9(buf.cur, v);
      return true;
    } else if constexpr (std::same_as<U, float>) {
      buf.ensure(5);
      *buf.cur++ = static_cast<char>(0xca);
      detail::store_be(buf.cur, std::bit_cast<std::uint32_t>(v));
      buf.cur += 4;
      return true;
    } else if constexpr (std::same_as<U, double>) {
      buf.ensure(9);
      *buf.cur++ = static_cast<char>(0xcb);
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

  template <class E>
  HOSQ_ALWAYS_INLINE auto emit_elem_value(const typename E::storage_type& v, std::size_t depth)
      -> bool {
    using Val = typename E::storage_type;
    if constexpr (::hosq::detail::IsMappingValue<Val>::value) {
      if (depth >= MaxDepth || v.size() > 0xffffffffULL) [[unlikely]]
        return false;
      buf.ensure(5);
      buf.cur = write_map_head(buf.cur, v.size());
      for (const auto& [k, item] : v.entries()) {
        if (k.size() >= 8 && k.size() <= 24 && item.size() <= 31) {
          buf.ensure(k.size() + item.size() + 2);
          auto* p = buf.cur;
          if (::hosq::detail::copy_ascii_key(p + 1, k)) {
            if ((options.check_utf8 && !::hosq::detail::valid_map_text(item))) return false;
            *p = static_cast<char>(0xa0 + k.size());
            p += k.size() + 1;
            *p++ = static_cast<char>(0xa0 + item.size());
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
    buf.ensure(5);
    buf.cur = write_map_head(buf.cur, count);
    auto emit_member = [&]<class Entry>(const Entry& entry) -> bool {
      using Raw = std::remove_cvref_t<Entry>;
      if constexpr (::hosq::detail::IsOmitAbsentField<Raw>::value) {
        if (!(*entry).has_value()) return true;
      }
      static constexpr auto key = Raw::key_literal;
      if constexpr (key.size() <= 31) {
        static constexpr auto kEnc = []() -> auto {
          std::array<char, 1 + key.size()> b{};
          b[0] = static_cast<char>(0xa0 | key.size());
          std::copy_n(key.data(), key.size(), b.data() + 1);
          return b;
        }();
        buf.ensure(kEnc.size());
        std::memcpy(buf.cur, kEnc.data(), kEnc.size());
        buf.cur += kEnc.size();
      } else {
        if (!emit_string(key.view())) return false;
      }
      return emit_elem_value<typename Raw::value_type>(*entry, depth + 1);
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

}  // namespace hosq::msgpack

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto WriterTraits<msgpack::Writer<D, O>>::write_key(msgpack::Writer<D, O>& writer)
    -> bool {
  return writer.template write_const_key<Name>();
}

template <auto D, std::size_t O>
auto WriterTraits<msgpack::Writer<D, O>>::try_write_string_mapping(
    msgpack::Writer<D, O>& writer, const MappingValue<std::string, std::string>& value) -> bool {
  return writer.try_write_string_mapping(value);
}

template <auto D, std::size_t O>
template <class T>
auto WriterTraits<msgpack::Writer<D, O>>::try_encode_document(msgpack::Writer<D, O>& writer,
                                                              const T& value) -> bool {
  return writer.try_encode_document(value);
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<msgpack::Writer<D, O>>::operator()(DomView dom, msgpack::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
