#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "hosq/bytes_view.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/record_reserve.hh"
#include "hosq/detail/semantic_record_writer.hh"
#include "hosq/detail/semantic_writer.hh"
#include "hosq/dom.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/fwd.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::flexbuffers {

struct WriterOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
};

namespace detail {

enum class Type : std::uint8_t {
  Null = 0,
  Int = 1,
  UInt = 2,
  Float = 3,
  Key = 4,
  String = 5,
  IndirectInt = 6,
  IndirectUInt = 7,
  IndirectFloat = 8,
  Map = 9,
  Vector = 10,
  VectorInt = 11,
  VectorUInt = 12,
  VectorFloat = 13,
  VectorKey = 14,
  VectorStringDeprecated = 15,
  Blob = 25,
  Bool = 26,
  VectorBool = 36,
};

enum class BitWidth : std::uint8_t { W8 = 0, W16 = 1, W32 = 2, W64 = 3 };

constexpr auto width_u(std::uint64_t u) noexcept -> BitWidth;

constexpr auto width_i(std::int64_t i) noexcept -> BitWidth;

constexpr auto width_f(double d) noexcept -> BitWidth;

constexpr auto byte_width(BitWidth bw) noexcept -> std::size_t;

constexpr auto pack_type(Type t, BitWidth bw) noexcept -> std::uint8_t;

constexpr auto is_inline(Type t) noexcept -> bool;

}  // namespace detail

// FlatBuffers FlexBuffers wire-compatible writer. Writes strings/keys/blobs
// immediately into the buffer and finalizes vectors/maps bottom-up with
// lexicographically sorted map keys and minimum bit-width packing.
/// Not thread-safe. Use a separate writer and output buffer per thread.
template <auto Config = 64, std::size_t MaxOutput = std::numeric_limits<std::size_t>::max()>
class Writer : public ::hosq::detail::SemanticWriter<Writer<Config, MaxOutput>, MaxOutput> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<WriterOptions, Config>();

 private:
  static constexpr std::size_t MaxDepth = options.max_depth;
  using Base = ::hosq::detail::SemanticWriter<Writer, MaxOutput>;
  using FType = detail::Type;
  using BitWidth = detail::BitWidth;

  struct Value {
    // The stack initializes each slot on push. Reserving spare slots
    // must not run a constructor for every element of a large vector.
    std::uint64_t u;
    FType type;
    BitWidth min_bit_width;

    [[nodiscard]] auto elem_width(std::size_t buf_size, std::size_t elem_index) const noexcept
        -> BitWidth;

    [[nodiscard]] auto packed_type(BitWidth parent_bw) const noexcept -> std::uint8_t;
  };

  struct Frame {
    bool map = false;
    bool key = true;
    std::size_t stack_start = 0;
  };

 public:
  explicit Writer(std::string& output);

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
    requires((std::integral<T> && !std::same_as<T, bool> && sizeof(T) <= 8) ||
             ((std::same_as<T, float> || std::same_as<T, double>) &&
              MaxOutput == std::numeric_limits<std::size_t>::max()))
  HOSQ_ALWAYS_INLINE auto write_number_array(std::span<const T> values) -> bool;

  HOSQ_ALWAYS_INLINE auto write_boolean(bool value) -> bool;

  auto write_null() -> bool;

  auto write_binary(BytesView value) -> bool;

  auto write_dom(DomView dom) -> bool;

 private:
  template <class W, auto Step>
  friend struct ::hosq::detail::semantic_record::EncodeStep;
  friend struct ::hosq::WriterTraits<Writer>;

  Writer(std::string& output, ::hosq::detail::DocumentArena::Cache* cache);

  template <class Row>
  void reserve_record_output(std::span<const Row> rows);

  friend Base;

  auto align(BitWidth bw) -> bool;

  auto write_le(std::uint64_t v, BitWidth bw) -> bool;

  auto write_any(const Value& val, BitWidth bw) -> bool;

  static constexpr auto hash_key(std::string_view sv) noexcept -> std::size_t;

  // Dispatch once per vector, so stores in the element loop have fixed width.
  template <class F>
  static HOSQ_ALWAYS_INLINE void with_bit_width(BitWidth bw, F&& f);

  static void store_le_raw(char* dst, std::uint64_t v, std::size_t w) noexcept;

  static void write_any_raw(char* dst, std::size_t cur_offset, const Value& val, BitWidth bw,
                            std::size_t w) noexcept;

  template <class Fn>
  HOSQ_ALWAYS_INLINE void append_raw(std::size_t total, Fn&& fn);

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
  auto write_string_value_fused(std::string_view sv) -> bool;
#endif

  auto write_string_unaliased(std::string_view sv) -> bool;

  auto write_blob_unaliased(std::string_view sv) -> bool;

  void push_value(Value v);

  void reserve_siblings(std::size_t count);

  auto before_value() -> bool;

  auto after_value() -> bool;

  auto create_vector(std::size_t start, std::size_t len, std::size_t step, bool typed, bool fixed,
                     const Value* keys, Value& out) -> bool;

  auto create_map(std::size_t start, std::size_t count, Value& out) -> bool;

  void write_structure(TokenType type);

  std::array<Frame, MaxDepth> frames_;
  std::size_t depth_ = 0;
  // Keep a small stack and room for sorting an eight-member map inline.
  // Both vectors release their elements before the workspace returns its blocks.
  alignas(Value) std::array<std::byte, 48 * sizeof(Value)> local_;
  ::hosq::detail::DocumentArena::Workspace workspace_;
  std::pmr::vector<Value> stack_{workspace_.resource()};
  std::pmr::vector<std::pair<Value, Value>> sort_scratch_{workspace_.resource()};
  std::array<std::size_t, 256> key_cache_{};
  bool root_ = false;
};

}  // namespace hosq::flexbuffers

namespace hosq {

template <auto D, std::size_t O>
struct WriterTraits<flexbuffers::Writer<D, O>> {
  template <class T>
  static void reserve_elements(flexbuffers::Writer<D, O>& writer, std::span<const T> values)
    requires(flexbuffers::Writer<D, O>::unbounded_output)
  {
    if (values.size() <= (1U << 20)) writer.reserve_siblings(values.size());
  }

  template <class K, class V, std::size_t N>
  static void reserve_elements(flexbuffers::Writer<D, O>& writer,
                               const MappingValue<K, V, N>& entries)
    requires(flexbuffers::Writer<D, O>::unbounded_output)
  {
    if (entries.size() <= (1U << 19)) writer.reserve_siblings(2 * entries.size());
  }

  static auto with_workspace(std::string& output, detail::DocumentArena::Cache& cache)
      -> flexbuffers::Writer<D, O> {
    return flexbuffers::Writer<D, O>(output, &cache);
  }

  template <class T>
  static constexpr auto document_size_hint(std::size_t n, const T&) noexcept -> std::size_t {
    if constexpr (O != std::numeric_limits<std::size_t>::max()) return 0;
    return n + n / 64 + 256;
  }

  using native_record_traits = WriterTraits;
  using native_record_views = WriterTraits;
  static constexpr Format format = Format::flexbuffers;
  static constexpr bool is_binary_format = true;

  template <StringLiteral Name>
  static HOSQ_ALWAYS_INLINE auto write_key(flexbuffers::Writer<D, O>& writer) -> bool;
};

static_assert(WriterConcept<flexbuffers::Writer<>>);

}  // namespace hosq

namespace hosq::ext {

template <auto D, auto Step>
  requires ::hosq::detail::semantic_record::RecordStep<std::remove_cvref_t<decltype(Step)>>
struct EncodePipeline<flexbuffers::Writer<D>, Pipeline<Step>>
    : ::hosq::detail::semantic_record::EncodeStep<flexbuffers::Writer<D>, Step> {
  using default_pipeline = EncodePipeline;
};

template <auto D, std::size_t O>
struct EncodeDom<flexbuffers::Writer<D, O>> {
  auto operator()(DomView dom, flexbuffers::Writer<D, O>& writer) const -> bool;
};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::flexbuffers::detail {

constexpr auto width_u(std::uint64_t u) noexcept -> BitWidth {
  if (u <= 0xffULL) return BitWidth::W8;
  if (u <= 0xffffULL) return BitWidth::W16;
  if (u <= 0xffffffffULL) return BitWidth::W32;
  return BitWidth::W64;
}

constexpr auto width_i(std::int64_t i) noexcept -> BitWidth {
  if (i >= -128 && i <= 127) return BitWidth::W8;
  if (i >= -32768 && i <= 32767) return BitWidth::W16;
  if (i >= std::numeric_limits<std::int32_t>::min() && i <= std::numeric_limits<std::int32_t>::max())
    return BitWidth::W32;
  return BitWidth::W64;
}

constexpr auto width_f(double d) noexcept -> BitWidth {
  if (static_cast<double>(static_cast<float>(d)) == d) return BitWidth::W32;
  return BitWidth::W64;
}

constexpr auto byte_width(BitWidth bw) noexcept -> std::size_t {
  return std::size_t{1} << static_cast<unsigned>(bw);
}

constexpr auto pack_type(Type t, BitWidth bw) noexcept -> std::uint8_t {
  return static_cast<std::uint8_t>((static_cast<unsigned>(t) << 2) | static_cast<unsigned>(bw));
}

constexpr auto is_inline(Type t) noexcept -> bool { return t <= Type::Float || t == Type::Bool; }

}  // namespace hosq::flexbuffers::detail

namespace hosq::flexbuffers {

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::Value::elem_width(std::size_t buf_size,
                                                         std::size_t elem_index) const noexcept
    -> BitWidth {
  if (detail::is_inline(type)) return min_bit_width;
  // Offset is relative to the element's aligned position.
  for (unsigned bw = 0; bw < 4; ++bw) {
    const std::size_t w = std::size_t{1} << bw;
    const std::size_t pad = (~buf_size + 1) & (w - 1);
    const std::size_t elem_pos = buf_size + pad + elem_index * w;
    const std::uint64_t offset = elem_pos - u;
    if (detail::width_u(offset) <= static_cast<BitWidth>(bw)) return static_cast<BitWidth>(bw);
  }
  return BitWidth::W64;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::Value::packed_type(BitWidth parent_bw) const noexcept
    -> std::uint8_t {
  return detail::pack_type(type, detail::is_inline(type) ? parent_bw : min_bit_width);
}

template <auto Config, std::size_t MaxOutput>
inline Writer<Config, MaxOutput>::Writer(std::string& output) : Writer(output, nullptr) {}

template <auto Config, std::size_t MaxOutput>
inline Writer<Config, MaxOutput>::Writer(std::string& output,
                                         ::hosq::detail::DocumentArena::Cache* cache)
    : Base(output), workspace_(local_, cache) {
  stack_.reserve(32);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::check_string_size(std::size_t n) -> bool {
  if (n > MaxOutput)
    return this->fail(ErrorCode::output_too_large, "FlexBuffers string exceeds output limit");
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string(std::string_view value) -> bool {
  if (!this->ready() || !check_string_size(value.size()) || !before_value()) return false;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
  const bool is_key = depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key;
  if (!is_key && !this->aliases_output(value)) [[likely]] {
    return write_string_value_fused(value);
  }
#endif
  if ((options.check_utf8 && ::hosq::detail::invalid_utf8_offset(value) != value.size()))
    return this->fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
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
    return this->fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  }
  if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key) [[likely]] {
    if constexpr (view.find('\0') != std::string_view::npos) {
      return this->fail(ErrorCode::invalid_token, "FlexBuffers key cannot contain NUL");
    }
    constexpr std::size_t kSlot = hash_key(view) & 255u;
    const std::size_t cached = key_cache_[kSlot];
    if (cached != 0) [[likely]] {
      const std::size_t off = cached - 1;
      if (off + view.size() < this->output_.size() && this->output_[off + view.size()] == '\0' &&
          (view.empty() || std::memcmp(this->output_.data() + off, view.data(), view.size()) == 0))
          [[likely]] {
        push_value(Value{off, FType::Key, BitWidth::W8});
        return after_value();
      }
    }
    const std::size_t start = this->output_.size();
    if (!this->room(view.size() + 1)) return false;
    this->output_.append(view);
    this->output_.push_back('\0');
    key_cache_[kSlot] = start + 1;
    push_value(Value{start, FType::Key, BitWidth::W8});
    return after_value();
  }
  return write_string_unaliased(view);
}

template <auto Config, std::size_t MaxOutput>
template <std::integral T>
  requires(!std::same_as<T, bool>)
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) return false;
  if constexpr (sizeof(T) > 8)
    return this->fail(ErrorCode::unsupported_type,
                      "FlexBuffers integers wider than 64 bits unsupported");
  if constexpr (std::is_signed_v<T>) {
    const auto iv = static_cast<std::int64_t>(value);
    push_value(Value{static_cast<std::uint64_t>(iv), FType::Int, detail::width_i(iv)});
  } else {
    const auto uv = static_cast<std::uint64_t>(value);
    push_value(Value{uv, FType::UInt, detail::width_u(uv)});
  }
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
template <std::floating_point T>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number(T value) -> bool {
  if (!this->ready() || !before_value()) return false;
  double converted = 0.0;
  if (!this->binary_double(value, converted)) return false;
  push_value(
      Value{std::bit_cast<std::uint64_t>(converted), FType::Float, detail::width_f(converted)});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
template <class T>
  requires((std::integral<T> && !std::same_as<T, bool> && sizeof(T) <= 8) ||
           ((std::same_as<T, float> || std::same_as<T, double>) &&
            MaxOutput == std::numeric_limits<std::size_t>::max()))
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_number_array(std::span<const T> values)
    -> bool {
  if (!this->ready() || !before_value()) [[unlikely]]
    return false;
  if (depth_ >= MaxDepth) [[unlikely]]
    return this->fail(ErrorCode::depth_limit_exceeded, "FlexBuffers writer depth");
  if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key) [[unlikely]]
    return this->fail(ErrorCode::type_mismatch, "FlexBuffers map key must be a string");
  const std::size_t len = values.size();
  BitWidth bw = detail::width_u(len);
  for (T value : values) {
    BitWidth ebw{};
    if constexpr (std::floating_point<T>) {
      ebw = detail::width_f(static_cast<double>(value));
    } else if constexpr (std::is_signed_v<T>) {
      ebw = detail::width_i(static_cast<std::int64_t>(value));
    } else {
      ebw = detail::width_u(static_cast<std::uint64_t>(value));
    }
    if (ebw > bw) bw = ebw;
    if constexpr (std::floating_point<T>) {
      if (bw == BitWidth::W64) break;
    }
  }
  const std::size_t w = detail::byte_width(bw);
  const std::size_t base_size = this->output_.size();
  const std::size_t pad = (~base_size + 1) & (w - 1);
  const std::size_t total = pad + (1 + len) * w + len;
  if (!this->room(total)) return false;
  append_raw(total, [&](char* dst) noexcept -> auto {
    if (pad != 0) {
      std::memset(dst, 0, pad);
      dst += pad;
    }
    store_le_raw(dst, len, w);
    dst += w;
    with_bit_width(bw, [&]<BitWidth Width>() -> auto {
      constexpr auto ew = detail::byte_width(Width);
      for (T value : values) {
        if constexpr (std::floating_point<T>) {
          if constexpr (Width == BitWidth::W32)
            store_le_raw(dst, std::bit_cast<std::uint32_t>(static_cast<float>(value)), 4);
          else if constexpr (Width == BitWidth::W64)
            store_le_raw(dst, std::bit_cast<std::uint64_t>(static_cast<double>(value)), 8);
        } else {
          store_le_raw(dst, static_cast<std::uint64_t>(value), ew);
        }
        dst += ew;
      }
    });
    constexpr auto type = std::floating_point<T> ? FType::Float
                          : std::is_signed_v<T>  ? FType::Int
                                                 : FType::UInt;
    const char elem_packed = static_cast<char>(detail::pack_type(type, bw));
    if (len != 0) std::memset(dst, elem_packed, len);
  });
  const std::size_t vloc = base_size + pad + w;
  push_value(Value{vloc, FType::Vector, bw});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
HOSQ_ALWAYS_INLINE auto Writer<Config, MaxOutput>::write_boolean(bool value) -> bool {
  if (!this->ready() || !before_value()) return false;
  push_value(Value{value ? 1ULL : 0ULL, FType::Bool, BitWidth::W8});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_null() -> bool {
  if (!this->ready() || !before_value()) return false;
  push_value(Value{0ULL, FType::Null, BitWidth::W8});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_binary(BytesView value) -> bool {
  if (!this->ready() || !check_string_size(value.size()) || !before_value()) return false;
  const auto sv = value.as_string_view();
  if (this->aliases_output(sv)) [[unlikely]] {
    const std::string copy(sv);
    return write_blob_unaliased(copy);
  }
  return write_blob_unaliased(sv);
}

template <auto Config, std::size_t MaxOutput>
template <class Row>
void Writer<Config, MaxOutput>::reserve_record_output(std::span<const Row> rows) {
  if (!this->ready() ||
      (rows.size() < 128 && !::hosq::detail::record_encode::starts_with_long_text(rows)))
    return;
  // A field can itself be the destination. Keep the original alias path.
  if (::hosq::detail::record_encode::rows_contain_output(this->output_, rows)) return;
  // One live vector slot per finished row, plus one row being built.
  // Reserve only for bounded batches, since encoding may stop early.
  constexpr auto fields = std::tuple_size_v<decltype(::hosq::detail::as_tuple(rows.front()))>;
  if (rows.size() <= (1U << 20)) stack_.reserve(stack_.size() + rows.size() + 2 * fields);
  // Maps store both key and value offsets; leave room for variable
  // alignment and slot widths. The backing buffer may still grow normally.
  ::hosq::detail::record_encode::reserve_record_hint<true>(this->output_, rows, 14);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::align(BitWidth bw) -> bool {
  const std::size_t w = detail::byte_width(bw);
  const std::size_t pad = (~this->output_.size() + 1) & (w - 1);
  if (pad == 0) return true;
  if (!this->room(pad)) return false;
  this->output_.append(pad, '\0');
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_le(std::uint64_t v, BitWidth bw) -> bool {
  return this->integer_bytes(v, static_cast<unsigned>(detail::byte_width(bw)), true);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_any(const Value& val, BitWidth bw) -> bool {
  if (val.type == FType::Float) {
    const auto d = std::bit_cast<double>(val.u);
    if (bw == BitWidth::W32) {
      const auto f = static_cast<float>(d);
      return write_le(std::bit_cast<std::uint32_t>(f), BitWidth::W32);
    }
    return write_le(val.u, BitWidth::W64);
  }
  if (detail::is_inline(val.type)) {
    return write_le(val.u, bw);
  }
  const std::size_t cur = this->output_.size();
  const std::uint64_t rel = cur - val.u;
  return write_le(rel, bw);
}

template <auto Config, std::size_t MaxOutput>
constexpr auto Writer<Config, MaxOutput>::hash_key(std::string_view sv) noexcept -> std::size_t {
  std::size_t h = 1469598103934665603ULL;
  for (unsigned char c : sv) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

template <auto Config, std::size_t MaxOutput>
template <class F>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::with_bit_width(BitWidth bw, F&& f) {
  switch (bw) {
    case BitWidth::W8:
      return std::forward<F>(f).template operator()<BitWidth::W8>();
    case BitWidth::W16:
      return std::forward<F>(f).template operator()<BitWidth::W16>();
    case BitWidth::W32:
      return std::forward<F>(f).template operator()<BitWidth::W32>();
    case BitWidth::W64:
      return std::forward<F>(f).template operator()<BitWidth::W64>();
  }
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::store_le_raw(char* dst, std::uint64_t v,
                                                    std::size_t w) noexcept {
  if constexpr (std::endian::native == std::endian::little) {
    std::memcpy(dst, &v, w);
  } else {
    for (std::size_t i = 0; i < w; ++i) dst[i] = static_cast<char>(v >> (8 * i));
  }
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::write_any_raw(char* dst, std::size_t cur_offset,
                                                     const Value& val, BitWidth bw,
                                                     std::size_t w) noexcept {
  if (val.type == FType::Float) {
    const auto d = std::bit_cast<double>(val.u);
    if (bw == BitWidth::W32) {
      const auto f = static_cast<float>(d);
      store_le_raw(dst, std::bit_cast<std::uint32_t>(f), 4);
    } else {
      store_le_raw(dst, val.u, 8);
    }
    return;
  }
  if (detail::is_inline(val.type)) {
    store_le_raw(dst, val.u, w);
    return;
  }
  store_le_raw(dst, cur_offset - val.u, w);
}

template <auto Config, std::size_t MaxOutput>
template <class Fn>
HOSQ_ALWAYS_INLINE void Writer<Config, MaxOutput>::append_raw(std::size_t total, Fn&& fn) {
  const std::size_t old_size = this->output_.size();
#if defined(__cpp_lib_string_resize_and_overwrite)
  this->output_.resize_and_overwrite(old_size + total, [&](char* p, std::size_t n) noexcept -> auto {
    std::forward<Fn>(fn)(p + old_size);
    return n;
  });
#else
  this->output_.resize(old_size + total);
  std::forward<Fn>(fn)(this->output_.data() + old_size);
#endif
}

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string_value_fused(std::string_view sv) -> bool {
  const BitWidth bw = detail::width_u(sv.size());
  const std::size_t w = detail::byte_width(bw);
  const std::size_t old_size = this->output_.size();
  const std::size_t pad = (~old_size + 1) & (w - 1);
  const std::size_t total = pad + w + sv.size() + 1;
  if (!this->room(total)) return false;
  bool valid = true;
  this->output_.resize_and_overwrite(old_size + total, [&](char* p, std::size_t n) noexcept -> auto {
    char* dst = p + old_size;
    if (pad != 0) {
      std::memset(dst, 0, pad);
      dst += pad;
    }
    store_le_raw(dst, sv.size(), w);
    dst += w;
    if (!sv.empty()) {
      constexpr std::size_t kFusedMin = 64;
      if (!options.check_utf8) {
        std::memcpy(dst, sv.data(), sv.size());
      } else if (sv.size() >= kFusedMin) {
        valid = ::hosq::detail::copy_valid_long_binary_utf8(sv, dst);
      } else {
        valid = ::hosq::detail::valid_binary_owned_utf8(sv);
        if (valid) std::memcpy(dst, sv.data(), sv.size());
      }
      if (!valid) return old_size;
    }
    dst[sv.size()] = '\0';
    return n;
  });
  if (!valid) [[unlikely]]
    return this->fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
  const std::size_t start = old_size + pad + w;
  push_value(Value{start, FType::String, bw});
  return after_value();
}
#endif

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_string_unaliased(std::string_view sv) -> bool {
  if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key) {
    if (sv.find('\0') != std::string_view::npos)
      return this->fail(ErrorCode::invalid_token, "FlexBuffers key cannot contain NUL");
    const std::size_t slot = hash_key(sv) & (key_cache_.size() - 1);
    const std::size_t cached = key_cache_[slot];
    if (cached != 0) {
      const std::size_t off = cached - 1;
      if (off + sv.size() < this->output_.size() && this->output_[off + sv.size()] == '\0' &&
          (sv.empty() || std::memcmp(this->output_.data() + off, sv.data(), sv.size()) == 0)) {
        push_value(Value{off, FType::Key, BitWidth::W8});
        return after_value();
      }
    }
    const std::size_t start = this->output_.size();
    if (!this->room(sv.size() + 1)) return false;
    this->output_.append(sv);
    this->output_.push_back('\0');
    key_cache_[slot] = start + 1;
    push_value(Value{start, FType::Key, BitWidth::W8});
    return after_value();
  }
  const BitWidth bw = detail::width_u(sv.size());
  const std::size_t w = detail::byte_width(bw);
  const std::size_t pad = (~this->output_.size() + 1) & (w - 1);
  const std::size_t total = pad + w + sv.size() + 1;
  if (!this->room(total)) return false;
  const std::size_t old_size = this->output_.size();
  append_raw(total, [&](char* dst) noexcept -> auto {
    if (pad != 0) std::memset(dst, 0, pad);
    dst += pad;
    store_le_raw(dst, sv.size(), w);
    dst += w;
    if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
    dst[sv.size()] = '\0';
  });
  const std::size_t start = old_size + pad + w;
  push_value(Value{start, FType::String, bw});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_blob_unaliased(std::string_view sv) -> bool {
  const BitWidth bw = detail::width_u(sv.size());
  if (!align(bw) || !write_le(sv.size(), bw)) return false;
  const std::size_t start = this->output_.size();
  if (!this->append(sv)) return false;
  push_value(Value{start, FType::Blob, bw});
  return after_value();
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::push_value(Value v) {
  stack_.push_back(v);
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::before_value() -> bool {
  if (depth_ == 0 && root_)
    return this->fail(ErrorCode::invalid_state, "FlexBuffers root already written");
  if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key)
    return true;  // key check handled in write_string / write_structure
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::after_value() -> bool {
  if (depth_ == 0) {
    root_ = true;
    return true;
  }
  auto& f = frames_[depth_ - 1];
  if (f.map) f.key = !f.key;
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::create_vector(std::size_t start, std::size_t len,
                                                     std::size_t step, bool typed, bool fixed,
                                                     const Value* keys, Value& out) -> bool {
  const std::size_t base_size = this->output_.size();
  BitWidth bw = detail::width_u(len);
  std::size_t prefix_elems = fixed ? 0 : 1;
  if (keys) {
    const BitWidth kbw = keys->elem_width(base_size, 0);
    if (kbw > bw) bw = kbw;
    prefix_elems += 2;
  }
  for (std::size_t i = 0; i < len; ++i) {
    const BitWidth ebw = stack_[start + i * step].elem_width(base_size, i + prefix_elems);
    if (ebw > bw) bw = ebw;
  }
  const std::size_t w = detail::byte_width(bw);
  const std::size_t pad = (~base_size + 1) & (w - 1);
  const std::size_t total = pad + (prefix_elems + len) * w + (typed ? 0 : len);
  if (!this->room(total)) return false;
  std::size_t vloc = 0;
  append_raw(total, [&](char* dst) noexcept -> auto {
    std::size_t cur = base_size;
    if (pad != 0) {
      std::memset(dst, 0, pad);
      dst += pad;
      cur += pad;
    }
    if (keys) {
      write_any_raw(dst, cur, *keys, bw, w);
      dst += w;
      cur += w;
      store_le_raw(dst, detail::byte_width(keys->min_bit_width), w);
      dst += w;
      cur += w;
    }
    if (!fixed) {
      store_le_raw(dst, len, w);
      dst += w;
      cur += w;
    }
    vloc = cur;
    with_bit_width(bw, [&]<BitWidth Width>() -> auto {
      constexpr auto ew = detail::byte_width(Width);
      for (std::size_t i = 0; i < len; ++i) {
        write_any_raw(dst, cur, stack_[start + i * step], Width, ew);
        dst += ew;
        cur += ew;
      }
    });
    if (!typed) {
      for (std::size_t i = 0; i < len; ++i) {
        *dst++ = static_cast<char>(stack_[start + i * step].packed_type(bw));
      }
    }
  });
  const FType vtype = keys ? FType::Map : typed ? FType::VectorKey : FType::Vector;
  out = Value{vloc, vtype, bw};
  return true;
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::reserve_siblings(std::size_t count) {
  // Each completed child occupies one slot. Allow a small nested record
  // at the end, but avoid doubling a large stack for a known child count.
  const auto required = stack_.size() + count;
  const auto capacity = stack_.capacity();
  if (required <= capacity) return;
  // Small records often contain variable-length arrays. Give those arrays
  // room to grow, then limit the slack retained by larger arena blocks.
  constexpr std::size_t small_stack = std::size_t{16} * 1024 / sizeof(Value);
  const auto growth = capacity <= small_stack ? capacity : capacity / 2;
  stack_.reserve(std::max(capacity + growth, required + 32));
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::create_map(std::size_t start, std::size_t count, Value& out)
    -> bool {
  // Key offsets refer to the current output. Sort whole pairs before
  // appending the two vectors, which can move the output buffer.
  const char* base = this->output_.data();
  for (std::size_t i = 1; i < count; ++i) {
    const auto next = start + 2 * i;
    if (std::strcmp(base + stack_[next - 2].u, base + stack_[next].u) <= 0) continue;
    sort_scratch_.clear();
    sort_scratch_.reserve(count);
    for (std::size_t j = 0; j < count; ++j)
      sort_scratch_.emplace_back(stack_[start + 2 * j], stack_[start + 2 * j + 1]);
    std::sort(sort_scratch_.begin(), sort_scratch_.end(),
              [base](const auto& a, const auto& b) -> bool {
                return std::strcmp(base + a.first.u, base + b.first.u) < 0;
              });
    for (std::size_t j = 0; j < count; ++j) {
      stack_[start + 2 * j] = sort_scratch_[j].first;
      stack_[start + 2 * j + 1] = sort_scratch_[j].second;
    }
    break;
  }
  Value keys{};
  return create_vector(start, count, 2, true, false, nullptr, keys) &&
         create_vector(start + 1, count, 2, false, false, &keys, out);
}

template <auto Config, std::size_t MaxOutput>
inline void Writer<Config, MaxOutput>::write_structure(TokenType type) {
  if (type == TokenType::ObjectBegin || type == TokenType::ArrayBegin) {
    if (depth_ >= MaxDepth) {
      this->fail(ErrorCode::depth_limit_exceeded, "FlexBuffers writer depth");
      return;
    }
    if (depth_ == 0 && root_) {
      this->fail(ErrorCode::invalid_state, "FlexBuffers root already written");
      return;
    }
    if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key) {
      this->fail(ErrorCode::type_mismatch, "FlexBuffers map key must be a string");
      return;
    }
    frames_[depth_++] = Frame{type == TokenType::ObjectBegin, true, stack_.size()};
    return;
  }
  if (type == TokenType::ObjectEnd || type == TokenType::ArrayEnd) {
    const bool map = type == TokenType::ObjectEnd;
    if (depth_ == 0 || frames_[depth_ - 1].map != map || (map && !frames_[depth_ - 1].key)) {
      this->fail(ErrorCode::invalid_state, "mismatched or incomplete FlexBuffers container");
      return;
    }
    const auto frame = frames_[--depth_];
    Value result{};
    if (map) {
      const std::size_t pair_count = (stack_.size() - frame.stack_start) / 2;
      if (!create_map(frame.stack_start, pair_count, result)) return;
    } else {
      const std::size_t len = stack_.size() - frame.stack_start;
      if (!create_vector(frame.stack_start, len, 1, false, false, nullptr, result)) return;
    }
    stack_.resize(frame.stack_start);
    push_value(result);
    (void)after_value();
    return;
  }
  if (type == TokenType::End) {
    if (depth_ != 0 || !root_ || stack_.size() != 1) {
      this->fail(ErrorCode::invalid_state, "unfinished FlexBuffers document");
      return;
    }
    const Value root_val = stack_.back();
    stack_.pop_back();
    const BitWidth bw = root_val.elem_width(this->output_.size(), 0);
    if (!align(bw) || !write_any(root_val, bw) || !this->byte(root_val.packed_type(bw)) ||
        !this->byte(static_cast<unsigned>(detail::byte_width(bw))))
      return;
    this->finished_ = true;
    return;
  }
  this->fail(ErrorCode::invalid_token, "unexpected FlexBuffers writer token");
}

template <auto Config, std::size_t MaxOutput>
inline auto Writer<Config, MaxOutput>::write_dom(DomView dom) -> bool {
  if constexpr (MaxOutput != std::numeric_limits<std::size_t>::max()) {
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  if (dom.empty() || !this->ready()) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  if (depth_ == 0 && root_) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);
  if (depth_ != 0 && frames_[depth_ - 1].map && frames_[depth_ - 1].key) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const auto nodes = ::hosq::detail::DomInternalAccess::nodes(dom);
  const auto arena = ::hosq::detail::DomInternalAccess::arena(dom);
  if (this->aliases_output(arena)) [[unlikely]]
    return ::hosq::detail::encode_dom_node(dom, *this);

  const std::size_t start_out = this->output_.size();
  const std::size_t start_stack = stack_.size();
  const auto saved_cache = key_cache_;
  if (this->output_.capacity() - start_out < 1024)
    this->output_.reserve(start_out + arena.size() + nodes.size() * 6 + 64);
  auto write_key_str = [&](std::string_view sv) -> bool {
    if (std::memchr(sv.data(), '\0', sv.size()) != nullptr) [[unlikely]]
      return false;
    const std::size_t slot = hash_key(sv) & (key_cache_.size() - 1);
    const std::size_t cached = key_cache_[slot];
    if (cached != 0) {
      const std::size_t off = cached - 1;
      if (off + sv.size() < this->output_.size() && this->output_[off + sv.size()] == '\0' &&
          (sv.empty() || std::memcmp(this->output_.data() + off, sv.data(), sv.size()) == 0)) {
        stack_.push_back(Value{off, FType::Key, BitWidth::W8});
        return true;
      }
    }
    const std::size_t start = this->output_.size();
    this->output_.append(sv);
    this->output_.push_back('\0');
    key_cache_[slot] = start + 1;
    stack_.push_back(Value{start, FType::Key, BitWidth::W8});
    return true;
  };

  auto write_val_str = [&](std::string_view sv) -> void {
    const BitWidth bw = detail::width_u(sv.size());
    const std::size_t w = detail::byte_width(bw);
    const std::size_t pad = (~this->output_.size() + 1) & (w - 1);
    const std::size_t total = pad + w + sv.size() + 1;
    const std::size_t old_size = this->output_.size();
    append_raw(total, [&](char* dst) noexcept -> void {
      if (pad != 0) std::memset(dst, 0, pad);
      dst += pad;
      store_le_raw(dst, sv.size(), w);
      dst += w;
      if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
      dst[sv.size()] = '\0';
    });
    stack_.push_back(Value{old_size + pad + w, FType::String, bw});
  };

  auto emit = [&](auto&& self, std::size_t idx, std::size_t cur_depth) -> bool {
    const auto& n = nodes[idx];
    switch (n.kind) {
      case DomKind::Null:
        stack_.push_back(Value{0, FType::Null, BitWidth::W8});
        return true;
      case DomKind::Bool:
        stack_.push_back(Value{n.aux != 0 ? 1ULL : 0ULL, FType::Bool, BitWidth::W8});
        return true;
      case DomKind::Int64: {
        const auto v = std::bit_cast<std::int64_t>(n.bits());
        stack_.push_back(Value{n.bits(), FType::Int, detail::width_i(v)});
        return true;
      }
      case DomKind::Uint64:
        stack_.push_back(Value{n.bits(), FType::UInt, detail::width_u(n.bits())});
        return true;
      case DomKind::Double: {
        const auto d = std::bit_cast<double>(n.bits());
        stack_.push_back(Value{n.bits(), FType::Float, detail::width_f(d)});
        return true;
      }
      case DomKind::String:
        write_val_str(::hosq::detail::DomInternalAccess::string_at(dom, n));
        return true;
      case DomKind::Binary: {
        const std::string_view sv(arena.data() + n.offset(), n.count);
        const BitWidth bw = detail::width_u(sv.size());
        const std::size_t w = detail::byte_width(bw);
        const std::size_t pad = (~this->output_.size() + 1) & (w - 1);
        const std::size_t total = pad + w + sv.size();
        const std::size_t old_size = this->output_.size();
        append_raw(total, [&](char* dst) noexcept -> void {
          if (pad != 0) std::memset(dst, 0, pad);
          dst += pad;
          store_le_raw(dst, sv.size(), w);
          dst += w;
          if (!sv.empty()) std::memcpy(dst, sv.data(), sv.size());
        });
        stack_.push_back(Value{old_size + pad + w, FType::Blob, bw});
        return true;
      }
      case DomKind::Array: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        const std::size_t s0 = stack_.size();
        reserve_siblings(n.count);
        for (std::uint32_t pos = ::hosq::detail::dom_first_child(n);
             pos != ::hosq::detail::kDomNullIdx; pos = nodes[pos].next_sibling) {
          if (!self(self, pos, cur_depth + 1)) return false;
        }
        Value result{};
        if (!create_vector(s0, n.count, 1, false, false, nullptr, result)) return false;
        stack_.resize(s0);
        stack_.push_back(result);
        return true;
      }
      case DomKind::Object: {
        if (cur_depth >= MaxDepth) [[unlikely]]
          return false;
        const std::size_t s0 = stack_.size();
        reserve_siblings(std::size_t{2} * n.count);
        for (std::uint32_t k = ::hosq::detail::dom_first_child(n);
             k != ::hosq::detail::kDomNullIdx;) {
          const std::uint32_t v = nodes[k].next_sibling;
          if (nodes[k].kind != DomKind::String) [[unlikely]]
            return false;
          if (!write_key_str(::hosq::detail::DomInternalAccess::string_at(dom, nodes[k])))
            return false;
          if (!self(self, v, cur_depth + 1)) return false;
          k = nodes[v].next_sibling;
        }
        Value result{};
        if (!create_map(s0, n.count, result)) return false;
        stack_.resize(s0);
        stack_.push_back(result);
        return true;
      }
      default:
        return false;
    }
  };

  if (!emit(emit, ::hosq::detail::DomInternalAccess::root(dom), depth_)) {
    this->output_.resize(start_out);
    stack_.resize(start_stack);
    key_cache_ = saved_cache;
    return ::hosq::detail::encode_dom_node(dom, *this);
  }
  return after_value();
}

}  // namespace hosq::flexbuffers

namespace hosq {

template <auto D, std::size_t O>
template <StringLiteral Name>
HOSQ_ALWAYS_INLINE auto WriterTraits<flexbuffers::Writer<D, O>>::write_key(
    flexbuffers::Writer<D, O>& writer) -> bool {
  return writer.template write_const_key<Name>();
}

namespace ext {

template <auto D, std::size_t O>
auto EncodeDom<flexbuffers::Writer<D, O>>::operator()(DomView dom,
                                                      flexbuffers::Writer<D, O>& writer) const
    -> bool {
  return writer.write_dom(dom);
}

}  // namespace ext

}  // namespace hosq
