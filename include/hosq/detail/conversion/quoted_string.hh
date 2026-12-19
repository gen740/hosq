#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/utf8.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::detail::string_codec {

// Before validation, stop at non-ASCII as well. After validation, UTF-8
// bytes can be copied verbatim along with ordinary ASCII.
template <bool CopyNonAscii>
constexpr auto needs_escape_or_validation(unsigned char c) -> bool;

template <bool CopyNonAscii>
constexpr auto block_flags(const char* data) {
  std::array<std::uint8_t, 16> flags{};
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
  for (std::size_t j = 0; j < flags.size(); ++j)
    flags[j] = needs_escape_or_validation<CopyNonAscii>(data[j]);
  return std::bit_cast<std::array<std::uint64_t, 2>>(flags);
}

template <bool CopyNonAscii>
constexpr auto plain_block(const char* data) -> bool;

template <bool CopyNonAscii>
constexpr auto copyable_prefix(std::string_view text) -> std::size_t;

// ASCII control characters and quotes require escaping but are valid UTF-8.
inline auto valid_string_tail(std::string_view tail) -> bool;

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
inline auto scan_plain_block(const char* input) -> uint8x16_t;

inline auto scan_plain_utf8_block(const char* input) -> uint8x16_t;

inline auto copy_record_block(char* output, const char* input) -> uint8x16_t;

inline auto has_special_byte(uint8x16_t flags) -> bool;

inline auto first_special_byte(uint8x16_t flags) -> std::size_t;
#elif defined(__SSE2__)
inline auto scan_plain_block(const char* input) -> std::uint32_t;

inline auto scan_plain_utf8_block(const char* input) -> std::uint32_t;

inline auto copy_record_block(char* output, const char* input) -> std::uint32_t;

inline auto has_special_byte(std::uint32_t flags) -> bool;

inline auto first_special_byte(std::uint32_t flags) -> std::size_t;
#else
inline auto scan_plain_block(const char* input) -> std::array<std::uint64_t, 2>;

inline auto scan_plain_utf8_block(const char* input) -> std::array<std::uint64_t, 2>;

inline auto copy_record_block(char* output, const char* input) -> std::array<std::uint64_t, 2>;

inline auto has_special_byte(std::array<std::uint64_t, 2> flags) -> bool;

inline auto first_special_byte(std::array<std::uint64_t, 2> flags) -> std::size_t;
#endif

// Fast SIMD scan for the first byte requiring escaping in already-validated
// UTF-8 text (stops at < 0x20, '"', '\\', 0x7f; skips non-ASCII >= 0x80).
inline auto find_plain_utf8_prefix_simd(const char* data, std::size_t size) noexcept -> std::size_t;

// Fast SIMD scan for the first byte requiring escape or UTF-8 validation.
// When ShortHint is true (e.g. object keys), avoid the horizontal reduction on
// the first 16-byte block since the closing quote almost always lands there.
template <bool ShortHint = false>
inline auto find_plain_prefix_simd(const char* data, std::size_t size) noexcept -> std::size_t;

// The destination is an uncommitted record window with room for text.size()
// bytes. Store whole blocks, including the one containing the first escape.
// The caller overwrites the suffix after the returned prefix, or discards
// the tentative row on error.
inline auto copy_record_prefix(char* output, std::string_view text) -> std::size_t;

// Return the number of bytes written for a byte requiring JSON escaping.
inline auto write_escape(char* out, unsigned char c) -> std::size_t;

inline auto append_escaped_body(std::string& out, std::string_view value) -> void;

// The leading byte selected N below. Reject non-canonical encodings,
// surrogate code points and values beyond U+10FFFF. A null output only
// validates.
template <std::size_t N>
inline auto copy_utf8_sequence(char* out, const char* src, std::size_t remaining) -> bool;

// For spans with ordinary UTF-8 and the two byte-preserving JSON escapes,
// classify 16 bytes at once. Return at a character boundary; the scalar
// encoder handles controls, short tails, and exact error reporting.
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
// All comparisons are lane-local except the shifted previous bytes. The
// mask is nonzero when this block cannot be emitted by the fast encoder.
inline auto json_block_errors(uint8x16_t v, uint8x16_t preceding) -> uint8x16_t;

inline auto copy_quoted_blocks(char* out, std::string_view& tail, std::size_t& room) -> char*;
#endif

// Trusted text still needs JSON control, quote and backslash escaping.
// Only write complete runs that fit the unpublished staging window.
inline auto copy_trusted_tail(char* out, std::string_view tail, std::size_t room) -> char*;

inline auto copy_escaped_tail(char* out, std::string_view tail, std::size_t room) -> char*;

// Process a full printable-ASCII span even when escapes are interleaved.
// A non-ASCII byte stays unconsumed so the ordinary UTF-8 path owns it.
[[gnu::noinline]] inline auto copy_ascii_escape_blocks(char* out, std::string_view& tail,
                                                       std::size_t& room) -> char*;

// Typed record output is speculative, so a long ASCII span can expand
// in place before the existing UTF-8 fallback takes over.
[[gnu::noinline]] inline auto copy_record_escaped_tail(char* out, std::string_view tail,
                                                       std::size_t room) -> char*;

inline auto read_hex4(const char*& p, const char* end, std::uint32_t& code) -> bool;

struct DecodedEscape {
  const char* next;
  char* dst;
};

inline auto decode_unicode_escape(const char* p, const char* end, char* dst) -> DecodedEscape;

#if (defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE
// Stay within the staging buffer and stop at the first syntax byte.
// A chunk boundary can land inside a UTF-8 sequence; leave those bytes
// to the next iteration. Invalid input falls back to the scalar decoder.
[[gnu::noinline]] inline auto copy_multibyte_run(const char* first, std::size_t room, char* dst)
    -> std::size_t;
#endif

// Both the resolved scalar pipeline and the native field path use this
// validated decoder. Only the end condition differs: quote or known length.
template <bool Quoted, bool CheckUtf8 = true, class Output>
inline auto read_escaped_string(const char* start, const char* p, const char* end, Output& out)
    -> const char*;

/// Strictly resolves one JSON string body, including UTF-16 surrogate pairs.
template <bool CheckUtf8 = true>
inline auto unescape_json_string(std::string_view body, std::string& out) -> bool;

}  // namespace hosq::detail::string_codec

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail::string_codec {

template <bool CopyNonAscii>
constexpr auto needs_escape_or_validation(unsigned char c) -> bool {
  return (c < 0x20) | (CopyNonAscii ? c == 0x7f : c >= 0x7f) | (c == '"') | (c == '\\');
}

template <bool CopyNonAscii>
constexpr auto plain_block(const char* data) -> bool {
  const auto flags = block_flags<CopyNonAscii>(data);
  return !(flags[0] | flags[1]);
}

template <bool CopyNonAscii>
constexpr auto copyable_prefix(std::string_view text) -> std::size_t {
  if (!std::is_constant_evaluated()) {
    if constexpr (CopyNonAscii)
      return find_plain_utf8_prefix_simd(text.data(), text.size());
    else
      return find_plain_prefix_simd(text.data(), text.size());
  }
  constexpr auto special = needs_escape_or_validation<CopyNonAscii>;
  if (!text.empty() && special(text.front())) return 0;
  std::size_t i = 0;
  constexpr std::size_t width = 16;
  for (; text.size() - i >= width; i += width) {
    if (!plain_block<CopyNonAscii>(text.data() + i)) break;
  }
  while (i < text.size() && !special(text[i])) ++i;
  return i;
}

inline auto valid_string_tail(std::string_view tail) -> bool {
  while (tail.size() >= 16) {
    std::array<std::uint64_t, 2> words{};
    std::memcpy(words.data(), tail.data(), 16);
    if ((words[0] | words[1]) & 0x8080808080808080ULL) break;
    tail.remove_prefix(16);
  }
  return ::hosq::detail::invalid_utf8_offset(tail) == tail.size();
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
inline auto scan_plain_block(const char* input) -> uint8x16_t {
  const auto bytes = vld1q_u8(::hosq::detail::byte_data(input));
  // Unsigned subtraction maps printable ASCII to [0, 94].
  const auto outside = vcgtq_u8(vsubq_u8(bytes, vdupq_n_u8(0x20)), vdupq_n_u8(0x7e - 0x20));
  const auto quoted = vorrq_u8(vceqq_u8(bytes, vdupq_n_u8('"')), vceqq_u8(bytes, vdupq_n_u8('\\')));
  return vorrq_u8(outside, quoted);
}

inline auto scan_plain_utf8_block(const char* input) -> uint8x16_t {
  const auto bytes = vld1q_u8(::hosq::detail::byte_data(input));
  // Quote, backslash and DEL have distinct low nibbles; 0x00 is covered by <
  // 0x20.
  constexpr uint8x16_t escapes = {0, 0, '"', 0, 0, 0, 0, 0, 0, 0, 0, 0, '\\', 0, 0, 0x7f};
  const auto cand = vqtbl1q_u8(escapes, vandq_u8(bytes, vdupq_n_u8(15)));
  return vorrq_u8(vcltq_u8(bytes, vdupq_n_u8(0x20)), vceqq_u8(bytes, cand));
}

inline auto copy_record_block(char* output, const char* input) -> uint8x16_t {
  const auto bytes = vld1q_u8(::hosq::detail::byte_data(input));
  const auto outside = vcgtq_u8(vsubq_u8(bytes, vdupq_n_u8(0x20)), vdupq_n_u8(0x7e - 0x20));
  const auto quoted = vorrq_u8(vceqq_u8(bytes, vdupq_n_u8('"')), vceqq_u8(bytes, vdupq_n_u8('\\')));
  vst1q_u8(::hosq::detail::byte_data(output), bytes);
  return vorrq_u8(outside, quoted);
}

inline auto has_special_byte(uint8x16_t flags) -> bool { return vmaxvq_u8(flags) != 0; }

inline auto first_special_byte(uint8x16_t flags) -> std::size_t {
  // Each flagged byte is 0xff. Keep one nibble per byte in input order.
  const auto nibbles = vshrn_n_u16(vreinterpretq_u16_u8(flags), 4);
  return std::countr_zero(vget_lane_u64(vreinterpret_u64_u8(nibbles), 0)) / 4;
}
#elif defined(__SSE2__)
inline auto scan_plain_block(const char* input) -> std::uint32_t {
  __m128i bytes;
  std::memcpy(&bytes, input, sizeof(bytes));
  // Printable ASCII is [0x20, 0x7e]. In signed int8, bytes < 0x20 (includes
  // negative >= 0x80) or == 0x7f need escaping/validation.
  const auto low_or_non_ascii = _mm_cmplt_epi8(bytes, _mm_set1_epi8(0x20));
  const auto del = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(0x7f));
  const auto quote = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('"'));
  const auto slash = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'));
  const auto special = _mm_or_si128(_mm_or_si128(low_or_non_ascii, del), _mm_or_si128(quote, slash));
  return static_cast<std::uint32_t>(_mm_movemask_epi8(special));
}

inline auto scan_plain_utf8_block(const char* input) -> std::uint32_t {
  __m128i bytes;
  std::memcpy(&bytes, input, sizeof(bytes));
  const auto zero = _mm_setzero_si128();
  const auto c0 =
      _mm_andnot_si128(_mm_cmpgt_epi8(zero, bytes), _mm_cmplt_epi8(bytes, _mm_set1_epi8(0x20)));
  const auto del = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(0x7f));
  const auto quote = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('"'));
  const auto slash = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'));
  const auto special = _mm_or_si128(_mm_or_si128(c0, del), _mm_or_si128(quote, slash));
  return static_cast<std::uint32_t>(_mm_movemask_epi8(special));
}

inline auto copy_record_block(char* output, const char* input) -> std::uint32_t {
  __m128i bytes;
  std::memcpy(&bytes, input, sizeof(bytes));
  const auto low_or_non_ascii = _mm_cmplt_epi8(bytes, _mm_set1_epi8(0x20));
  const auto del = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(0x7f));
  const auto quote = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('"'));
  const auto slash = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'));
  const auto special = _mm_or_si128(_mm_or_si128(low_or_non_ascii, del), _mm_or_si128(quote, slash));
  std::memcpy(output, &bytes, sizeof(bytes));
  return static_cast<std::uint32_t>(_mm_movemask_epi8(special));
}

inline auto has_special_byte(std::uint32_t flags) -> bool { return flags != 0; }

inline auto first_special_byte(std::uint32_t flags) -> std::size_t {
  return static_cast<std::size_t>(std::countr_zero(flags));
}
#else
inline auto scan_plain_block(const char* input) -> std::array<std::uint64_t, 2> {
  return block_flags<false>(input);
}

inline auto scan_plain_utf8_block(const char* input) -> std::array<std::uint64_t, 2> {
  return block_flags<true>(input);
}

inline auto copy_record_block(char* output, const char* input) -> std::array<std::uint64_t, 2> {
  const auto flags = block_flags<false>(input);
  std::memcpy(output, input, 16);
  return flags;
}

inline auto has_special_byte(std::array<std::uint64_t, 2> flags) -> bool {
  return (flags[0] | flags[1]) != 0;
}

inline auto first_special_byte(std::array<std::uint64_t, 2> flags) -> std::size_t {
  const auto word = flags[0] ? flags[0] : flags[1];
  const auto zeros =
      std::endian::native == std::endian::little ? std::countr_zero(word) : std::countl_zero(word);
  return (flags[0] ? 0 : 8) + zeros / 8;
}
#endif

template <bool AllowUtf8, bool ShortHint>
inline auto plain_run(const char* data, std::size_t size) noexcept -> std::size_t {
  constexpr auto scan = AllowUtf8 ? scan_plain_utf8_block : scan_plain_block;
  std::size_t i = 0;
  if constexpr (ShortHint) {
    if (size >= 16) {
      const auto flags = scan(data);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
      const auto first = first_special_byte(flags);
      if (first < 16) return first;
#else
      if (has_special_byte(flags)) return first_special_byte(flags);
#endif
      i = 16;
    }
  }
#if (defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)) || defined(__SSE2__)
  for (; size - i >= 64; i += 64) {
    const auto a = scan(data + i);
    const auto b = scan(data + i + 16);
    const auto c = scan(data + i + 32);
    const auto d = scan(data + i + 48);
    if (!has_special_byte(a | b | c | d)) continue;
    if (has_special_byte(a)) return i + first_special_byte(a);
    if (has_special_byte(b)) return i + 16 + first_special_byte(b);
    if (has_special_byte(c)) return i + 32 + first_special_byte(c);
    return i + 48 + first_special_byte(d);
  }
#endif
  for (; size - i >= 16; i += 16) {
    const auto flags = scan(data + i);
    if (has_special_byte(flags)) return i + first_special_byte(flags);
  }
  while (i < size && !needs_escape_or_validation<AllowUtf8>(static_cast<unsigned char>(data[i])))
    ++i;
  return i;
}

inline auto find_plain_utf8_prefix_simd(const char* data, std::size_t size) noexcept -> std::size_t {
  return plain_run<true, false>(data, size);
}

template <bool ShortHint>
inline auto find_plain_prefix_simd(const char* data, std::size_t size) noexcept -> std::size_t {
  return plain_run<false, ShortHint>(data, size);
}

// Only the less common mixed and long cases enter this loop.
template <bool CheckUtf8>
[[gnu::noinline]] inline auto quoted_tail(const char* p, const char* end) noexcept -> const char* {
  if constexpr (!CheckUtf8) return p + plain_run<true, false>(p, end - p);
  for (;;) {
    p += find_plain_prefix_simd<true>(p, end - p);
    if (p == end || static_cast<unsigned char>(*p) < 0x80) return p;
    while (p < end && static_cast<unsigned char>(*p) >= 0x80) {
      const auto c = static_cast<unsigned char>(*p);
      const auto left = static_cast<std::size_t>(end - p);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
      if (left >= 128 && static_cast<unsigned char>(p[16]) >= 0x80 &&
          !has_special_byte(scan_plain_utf8_block(p))) {
        const auto run = ::hosq::detail::plain_utf8_prefix<false>({p, left}, nullptr);
        if (run) {
          p += run;
          continue;
        }
      }
#endif
      if (c < 0xe0) {
        if (!copy_utf8_sequence<2>(nullptr, p, left)) return nullptr;
        p += 2;
      } else if (c < 0xf0) {
        if (!copy_utf8_sequence<3>(nullptr, p, left)) return nullptr;
        p += 3;
      } else {
        if (!copy_utf8_sequence<4>(nullptr, p, left)) return nullptr;
        p += 4;
      }
    }

    if (p == end || *p == '"') return p;
  }
}

// Keep the cursor on the first non-text byte. The format decides
// whether it closes the string, starts an escape or reports an error.
template <bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto quoted_stop(const char* p, const char* end) noexcept -> const char* {
  if (end - p >= 16) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    if (CheckUtf8 && static_cast<unsigned char>(*p) >= 0x80) {
      // E1..EC followed by two continuation bytes is always a scalar.
      // All other leads (including E0 and ED) require the full range checks.
      constexpr uint8x16_t lo = {0xe1, 128,  128, 0xe1, 128,  128, 0xe1, 128,
                                 128,  0xe1, 128, 128,  0xe1, 128, 128,  0xe1};
      constexpr uint8x16_t range = {11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11};
      const auto bytes = vld1q_u8(::hosq::detail::byte_data(p));
      const auto bad = vcgtq_u8(vsubq_u8(bytes, lo), range);
      const auto stop = first_special_byte(bad);
      if (stop < 16 && stop % 3 == 0 && p[stop] == '"') return p + stop;
      return quoted_tail<CheckUtf8>(p, end);
    }
#endif
    const auto flags = CheckUtf8 ? scan_plain_block(p) : scan_plain_utf8_block(p);
    if (has_special_byte(flags)) {
      p += first_special_byte(flags);
      if (!CheckUtf8 || static_cast<unsigned char>(*p) < 0x80) return p;
    } else {
      p += 16;
    }
  }
  return quoted_tail<CheckUtf8>(p, end);
}

inline auto copy_record_prefix(char* output, std::string_view text) -> std::size_t {
  constexpr std::size_t width = 16;
  std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  // Keep the reduction out of each individual 16-byte copy on long ASCII
  // runs. On a hit, find the exact first special byte in this block only.
  if (text.size() >= 256 && !needs_escape_or_validation<false>(text.front())) {
    while (text.size() - i >= 64) {
      const auto a = copy_record_block(output + i, text.data() + i);
      const auto b = copy_record_block(output + i + 16, text.data() + i + 16);
      const auto c = copy_record_block(output + i + 32, text.data() + i + 32);
      const auto d = copy_record_block(output + i + 48, text.data() + i + 48);
      if (has_special_byte(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) {
        if (has_special_byte(a)) return i + first_special_byte(a);
        if (has_special_byte(b)) return i + 16 + first_special_byte(b);
        if (has_special_byte(c)) return i + 32 + first_special_byte(c);
        return i + 48 + first_special_byte(d);
      }
      i += 64;
    }
    if (i == text.size()) return i;
  }
#endif
  if (text.size() - i >= width &&
      (std::endian::native == std::endian::little || std::endian::native == std::endian::big)) {
    for (;;) {
      const auto flags = copy_record_block(output + i, text.data() + i);
      if (has_special_byte(flags)) return i + first_special_byte(flags);
      i += width;
      if (text.size() - i < width) {
        if (i == text.size()) return i;
        const auto last = text.size() - width;
        const auto tail = copy_record_block(output + last, text.data() + last);
        if (has_special_byte(tail)) return last + first_special_byte(tail);
        return text.size();
      }
    }
  }
  while (i < text.size() && !needs_escape_or_validation<false>(text[i])) {
    output[i] = text[i];
    ++i;
  }
  return i;
}

inline auto write_escape(char* out, unsigned char c) -> std::size_t {
  static constexpr auto short_escape = []() -> auto {
    std::array<char, 128> table{};
    table['"'] = '"';
    table['\\'] = '\\';
    table['\b'] = 'b';
    table['\t'] = 't';
    table['\n'] = 'n';
    table['\f'] = 'f';
    table['\r'] = 'r';
    return table;
  }();
  out[0] = '\\';
  if (const char code = short_escape[c]) {
    out[1] = code;
    return 2;
  }
  constexpr std::string_view hex = "0123456789abcdef";
  out[1] = 'u';
  out[2] = '0';
  out[3] = '0';
  out[4] = hex[c >> 4];
  out[5] = hex[c & 15];
  return 6;
}

inline auto append_escaped_body(std::string& out, std::string_view value) -> void {
  while (!value.empty()) {
    const auto count = copyable_prefix<true>(value);
    out.append(value.substr(0, count));
    value.remove_prefix(count);
    if (value.empty()) break;
    std::array<char, 6> escape{};
    const auto n = write_escape(escape.data(), static_cast<unsigned char>(value.front()));
    out.append(escape.data(), n);
    value.remove_prefix(1);
  }
}

template <std::size_t N>
inline auto copy_utf8_sequence(char* out, const char* src, std::size_t remaining) -> bool {
  if (remaining < N) return false;
  const auto lead = static_cast<unsigned char>(src[0]);
  const auto second = static_cast<unsigned char>(src[1]);
  if ((second & 0xc0) != 0x80) return false;
  if constexpr (N == 2) {
    if (lead < 0xc2) return false;
  } else {
    if ((static_cast<unsigned char>(src[2]) & 0xc0) != 0x80) return false;
    if constexpr (N == 3) {
      if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0)) return false;
    } else {
      if ((static_cast<unsigned char>(src[3]) & 0xc0) != 0x80 || lead > 0xf4 ||
          (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
        return false;
    }
  }
  if (out) std::memcpy(out, src, N);
  return true;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
inline auto json_block_errors(uint8x16_t v, uint8x16_t preceding) -> uint8x16_t {
  const auto prev = vextq_u8(preceding, v, 15);
  const auto prev2 = vextq_u8(preceding, v, 14);
  const auto prev3 = vextq_u8(preceding, v, 13);
  auto expect =
      vorrq_u8(vcgeq_u8(prev, vdupq_n_u8(0xc0)),
               vorrq_u8(vcgeq_u8(prev2, vdupq_n_u8(0xe0)), vcgeq_u8(prev3, vdupq_n_u8(0xf0))));
  auto bad = veorq_u8(expect, vceqq_u8(vandq_u8(v, vdupq_n_u8(0xc0)), vdupq_n_u8(0x80)));

  // A pair is forbidden exactly when the previous high nibble, previous
  // low nibble, and current high nibble name the same constraint.
  constexpr unsigned char e0 = 1;
  constexpr unsigned char ed = 2;
  constexpr unsigned char f0 = 4;
  constexpr unsigned char f4 = 8;
  constexpr unsigned char c01 = 16;
  constexpr unsigned char f5ff = 32;

  static constexpr uint8x16_t prev_high = {0, 0, 0, 0, 0,   0, 0,       0,
                                           0, 0, 0, 0, c01, 0, e0 | ed, f0 | f4 | f5ff};
  static constexpr uint8x16_t prev_low = {e0 | f0 | c01, c01,       0,    0,    f4,   f5ff,
                                          f5ff,          f5ff,      f5ff, f5ff, f5ff, f5ff,
                                          f5ff,          ed | f5ff, f5ff, f5ff};
  static constexpr uint8x16_t next_high = {0,
                                           0,
                                           0,
                                           0,
                                           0,
                                           0,
                                           0,
                                           0,
                                           e0 | f0 | c01 | f5ff,
                                           e0 | f4 | c01 | f5ff,
                                           ed | f4 | c01 | f5ff,
                                           ed | f4 | c01 | f5ff,
                                           0,
                                           0,
                                           0,
                                           0};
  const auto constraint = vandq_u8(vqtbl1q_u8(prev_high, vshrq_n_u8(prev, 4)),
                                   vqtbl1q_u8(prev_low, vandq_u8(prev, vdupq_n_u8(15))));
  bad = vorrq_u8(bad, vandq_u8(constraint, vqtbl1q_u8(next_high, vshrq_n_u8(v, 4))));
  // Control characters (and DEL, which this writer escapes) are uncommon;
  // the scalar writer preserves their precise JSON spellings.
  return vorrq_u8(bad, vorrq_u8(vcltq_u8(v, vdupq_n_u8(0x20)), vceqq_u8(v, vdupq_n_u8(0x7f))));
}

inline auto copy_quoted_blocks(char* out, std::string_view& tail, std::size_t& room) -> char* {
  const auto* const src = ::hosq::detail::byte_data(tail.data());
  const auto* p = src;
  const auto* const end = src + tail.size();
  char* const limit = out + room;
  uint8x16_t previous = vdupq_n_u8(0);
  // For a 16-byte block, the final overlapping 16-byte copy begins at
  // most 16 bytes into the input and 32 bytes into the output.
  while (end - p >= 32 && limit - out >= 48) {
    constexpr unsigned n = 16;
    const auto v = vld1q_u8(p);
    if (vmaxvq_u8(json_block_errors(v, previous))) break;
    const auto esc = vorrq_u8(vceqq_u8(v, vdupq_n_u8('"')), vceqq_u8(v, vdupq_n_u8('\\')));
    if (!vmaxvq_u8(esc)) {
      vst1q_u8(::hosq::detail::byte_data(out), v);
      out += n;
    } else {
      const auto flags = vshrn_n_u16(vreinterpretq_u16_u8(esc), 4);
      auto mask = vget_lane_u64(vreinterpret_u64_u8(flags), 0) & 0x1111111111111111ULL;

      unsigned from = 0;
      while (mask) {
        const auto i = static_cast<unsigned>(std::countr_zero(mask) / 4);
        const auto len = i - from;
        // Bytes after the next escape are overwritten by the next store.
        std::memcpy(out, p + from, 16);
        out += len;
        *out++ = '\\';
        *out++ = static_cast<char>(p[i]);
        from = i + 1;
        mask &= mask - 1;
      }
      std::memcpy(out, p + from, 16);
      out += n - from;
    }
    previous = v;
    p += n;
  }
  if (p != src) {
    // If a character straddles the block boundary, give the entire
    // sequence to the scalar validator. Continuations cannot be escapes.
    auto* q = p;
    while (q != src && (q[-1] & 0xc0) == 0x80) --q;
    if (q != src && q[-1] >= 0xc0) {
      --q;
      const auto width = (*q < 0xe0 ? 2 : *q < 0xf0 ? 3 : 4);
      if (p - q < width) {
        out -= p - q;
        p = q;
      }
    }
  }
  room = static_cast<std::size_t>(limit - out);
  tail.remove_prefix(static_cast<std::size_t>(p - src));
  return out;
}
#endif

// Narrow mode avoids reclassifying later lanes on clustered escapes.
template <bool Wide>
inline auto copy_trusted_blocks(char* out, std::string_view tail, std::size_t room) -> char* {
  while (!tail.empty()) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    // Copy clean lanes directly. On a hit keep the lanes before it.
    while (Wide && tail.size() >= 64 && room >= 64) {
      const char* p = tail.data();
      const auto a = scan_plain_utf8_block(p);
      const auto b = scan_plain_utf8_block(p + 16);
      const auto c = scan_plain_utf8_block(p + 32);
      const auto d = scan_plain_utf8_block(p + 48);
      std::memcpy(out, p, 64);
      if (has_special_byte(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) {
        const auto done = has_special_byte(a)   ? 0u
                          : has_special_byte(b) ? 16u
                          : has_special_byte(c) ? 32u
                                                : 48u;
        tail.remove_prefix(done);
        out += done;
        room -= done;
        break;
      }
      tail.remove_prefix(64);
      out += 64;
      room -= 64;
    }
    if (tail.empty()) break;
    // At most 16 six-byte escapes and a final overlapping 16-byte copy.
    // Bytes past the committed prefix stay inside the caller's scratch space.
    if (tail.size() >= 32 && room >= 16 * 6 + 16) {
      const char* p = tail.data();
      const auto flags = scan_plain_utf8_block(p);
      auto mask =
          vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(flags), 4)), 0) &
          0x1111111111111111ULL;
      auto* start = out;
      unsigned from = 0;
      while (mask) {
        const auto i = static_cast<unsigned>(std::countr_zero(mask) / 4);
        std::memcpy(out, p + from, 16);
        out += i - from;
        out += write_escape(out, static_cast<unsigned char>(p[i]));
        from = i + 1;
        mask &= mask - 1;
      }
      std::memcpy(out, p + from, 16);
      out += 16 - from;
      room -= static_cast<std::size_t>(out - start);
      tail.remove_prefix(16);
      continue;
    }
#endif
    const auto n = find_plain_utf8_prefix_simd(tail.data(), tail.size());
    if (n > room) return nullptr;
    std::memcpy(out, tail.data(), n);
    out += n;
    room -= n;
    tail.remove_prefix(n);
    if (tail.empty()) break;
    if (room < 6) return nullptr;
    const auto width = write_escape(out, static_cast<unsigned char>(tail.front()));
    room -= width;
    out += width;
    tail.remove_prefix(1);
  }
  return out;
}

inline auto copy_trusted_tail(char* out, std::string_view tail, std::size_t room) -> char* {
  return copy_trusted_blocks<true>(out, tail, room);
}

inline auto copy_escaped_tail(char* out, std::string_view tail, std::size_t room) -> char* {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  if (tail.size() >= 32) out = copy_quoted_blocks(out, tail, room);
#endif
  // A JSON escape occupies at most six bytes. A tight window is retried by
  // the caller before the ordinary encoder takes over.
  if (tail.size() > room / 6) return nullptr;
  for (std::size_t i = 0; i < tail.size();) {
    const auto c = static_cast<unsigned char>(tail[i]);
    if (c >= 0x80) {
      const auto* src = tail.data() + i;
      const auto remaining = tail.size() - i;
      if (c < 0xe0) {
        if (!copy_utf8_sequence<2>(out, src, remaining)) return nullptr;
        i += 2;
        out += 2;
      } else if (c < 0xf0) {
        if (!copy_utf8_sequence<3>(out, src, remaining)) return nullptr;
        i += 3;
        out += 3;
      } else {
        if (!copy_utf8_sequence<4>(out, src, remaining)) return nullptr;
        i += 4;
        out += 4;
      }
    } else {
      if (needs_escape_or_validation<true>(c))
        out += write_escape(out, c);
      else
        *out++ = static_cast<char>(c);
      ++i;
    }
  }
  return out;
}

[[gnu::noinline]] inline auto copy_ascii_escape_blocks(char* out, std::string_view& tail,
                                                       std::size_t& room) -> char* {
  const char* p = tail.data();
  const char* const end = p + tail.size();
  char* const limit = out + room;
  constexpr std::size_t kBlock = 16;
  // A final overlapping store may follow up to 16 six-byte escapes.
  while (static_cast<std::size_t>(end - p) >= 2 * kBlock &&
         static_cast<std::size_t>(limit - out) >= 7 * kBlock) {
    std::array<unsigned char, kBlock> input{};
    std::memcpy(input.data(), p, kBlock);
    std::array<unsigned char, kBlock> lanes{};
#if defined(__clang__)
#if !__has_feature(address_sanitizer)
#pragma clang loop vectorize_width(16) unroll(disable)
#endif
#endif
    for (std::size_t i = 0; i < kBlock; ++i)
      lanes[i] =
          static_cast<unsigned char>(-static_cast<int>(needs_escape_or_validation<false>(input[i])));
    // Compress each byte flag to a four-bit lane so countr_zero also
    // gives the position. Restrict this mask layout to little endian.
    const auto pairs = std::bit_cast<std::array<std::uint16_t, kBlock / 2>>(lanes);
    std::array<unsigned char, kBlock / 2> flags{};
#if defined(__clang__)
#if !__has_feature(address_sanitizer)
#pragma clang loop vectorize_width(8) unroll(disable)
#endif
#endif
    for (std::size_t i = 0; i < flags.size(); ++i)
      flags[i] = static_cast<unsigned char>(pairs[i] >> 4);
    auto mask = std::bit_cast<std::uint64_t>(flags) & 0x1111111111111111ULL;

    std::memcpy(out, input.data(), kBlock);
    std::size_t from = 0;
    while (mask != 0) {
      const auto i = static_cast<std::size_t>(std::countr_zero(mask)) / 4;
      if (from != 0) std::memcpy(out, p + from, kBlock);
      out += i - from;
      if (input[i] >= 0x80) {
        room = static_cast<std::size_t>(limit - out);
        tail.remove_prefix(static_cast<std::size_t>(p - tail.data()) + i);
        return out;
      }
      out += write_escape(out, input[i]);
      from = i + 1;
      mask &= mask - 1;
    }
    if (from != 0) std::memcpy(out, p + from, kBlock);
    out += kBlock - from;
    p += kBlock;
  }
  room = static_cast<std::size_t>(limit - out);
  tail.remove_prefix(static_cast<std::size_t>(p - tail.data()));
  return out;
}

[[gnu::noinline]] inline auto copy_record_escaped_tail(char* out, std::string_view tail,
                                                       std::size_t room) -> char* {
#if defined(__aarch64__) && defined(__ARM_NEON)
  // The record suffix is unpublished. Validate UTF-8 and check for escapes
  // while copying; the ordinary encoder resumes at the first unproven character.
  if (tail.size() >= 1024 && tail.size() <= room &&
      static_cast<unsigned char>(tail.front()) >= 0x80) {
    const auto certified = ::hosq::detail::copy_utf8_interval_prefix<true>(tail, out);
    auto rest = tail;
    rest.remove_prefix(certified);
    const auto done =
        certified +
        (rest.size() >= 128 ? ::hosq::detail::copy_plain_utf8_prefix(rest, out + certified) : 0);
    out += done;
    if (done == tail.size()) return out;
    room -= done;
    tail.remove_prefix(done);
  }
#elif HOSQ_X86_AVX2_AVAILABLE
  if (tail.size() >= 128 && tail.size() <= room &&
      static_cast<unsigned char>(tail.front()) >= 0x80 && ::hosq::detail::cpu_supports_avx2()) {
    const auto certified = ::hosq::detail::copy_utf8_interval_prefix_x86<true>(tail, out);
    if (certified == tail.size()) return out + certified;
    if (certified != 0) {
      out += certified;
      room -= certified;
      tail.remove_prefix(certified);
    }
    if (tail.size() >= 64 && find_plain_utf8_prefix_simd(tail.data(), tail.size()) == tail.size()) {
      return ::hosq::detail::copy_valid_long_binary_utf8(tail, out) ? out + tail.size() : nullptr;
    }
  }
#endif
  if constexpr (std::endian::native == std::endian::little) {
    if (tail.size() >= 512 && static_cast<unsigned char>(tail.front()) < 0x80)
      out = copy_ascii_escape_blocks(out, tail, room);
  }
  return copy_escaped_tail(out, tail, room);
}

inline auto read_hex4(const char*& p, const char* end, std::uint32_t& code) -> bool {
  if (end - p < 4) return false;
  code = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const char c = *p++;
    const unsigned digit = c >= '0' && c <= '9'   ? c - '0'
                           : c >= 'a' && c <= 'f' ? c - 'a' + 10
                           : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                  : 16;
    if (digit == 16) return false;
    code = (code << 4) | digit;
  }
  return true;
}

inline auto read_escaped_codepoint(const char*& p, const char* end, std::uint32_t& code) -> bool {
  if (!read_hex4(p, end, code)) return false;
  if (code >= 0xd800 && code <= 0xdbff) {
    if (end - p < 6 || p[0] != '\\' || p[1] != 'u') return false;
    p += 2;
    std::uint32_t low{};
    if (!read_hex4(p, end, low) || low < 0xdc00 || low > 0xdfff) return false;
    code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
  } else if (code >= 0xdc00 && code <= 0xdfff) {
    return false;
  }
  return true;
}

inline auto decode_unicode_escape(const char* p, const char* end, char* dst) -> DecodedEscape {
  std::uint32_t code{};
  if (!read_escaped_codepoint(p, end, code)) return {};
  if (code < 0x80) {
    *dst++ = static_cast<char>(code);
  } else {
    if (code < 0x800) {
      *dst++ = static_cast<char>(0xc0 | (code >> 6));
    } else {
      if (code < 0x10000) {
        *dst++ = static_cast<char>(0xe0 | (code >> 12));
      } else {
        *dst++ = static_cast<char>(0xf0 | (code >> 18));
        *dst++ = static_cast<char>(0x80 | ((code >> 12) & 63));
      }
      *dst++ = static_cast<char>(0x80 | ((code >> 6) & 63));
    }
    *dst++ = static_cast<char>(0x80 | (code & 63));
  }
  return {.next = p, .dst = dst};
}

#if (defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE
[[gnu::noinline]] inline auto copy_multibyte_run(const char* first, std::size_t room, char* dst)
    -> std::size_t {
#if defined(__aarch64__) && defined(__ARM_NEON)
  if (room >= 128) {
    if (const auto count = ::hosq::detail::copy_utf8_interval_prefix<true>({first, room}, dst))
      return count;
    return ::hosq::detail::copy_plain_utf8_prefix({first, room}, dst);
  }
#elif HOSQ_X86_AVX2_AVAILABLE
  if (!::hosq::detail::cpu_supports_avx2()) return 0;
  if (room >= 128) {
    if (const auto count = ::hosq::detail::copy_utf8_interval_prefix_x86<true>({first, room}, dst))
      return count;
  }
#endif
  auto size = find_plain_utf8_prefix_simd(first, room);
  if (size == room) {
    // The caller guarantees one more input byte.
    while (size != 0 && (static_cast<unsigned char>(first[size]) & 0xc0) == 0x80) --size;
  }
  if (size < 16) return 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  if (!::hosq::detail::valid_utf8_blocks<true>({first, size}, dst)) return 0;
#else
  if (size < 64 || !::hosq::detail::valid_utf8_blocks_x86({first, size})) return 0;
  std::memcpy(dst, first, size);
#endif
  return size;
}
#endif

inline constexpr auto simple_escapes = []() -> auto {
  std::array<char, 128> codes{};
  codes['"'] = '"';
  codes['\\'] = '\\';
  codes['/'] = '/';
  codes['b'] = '\b';
  codes['f'] = '\f';
  codes['n'] = '\n';
  codes['r'] = '\r';
  codes['t'] = '\t';
  return codes;
}();

// Compact validated two-byte escapes inside a writable document. Stop before
// a Unicode escape so the caller can apply its format's code point rules.
inline auto compact_short_escapes(char*& dst, std::size_t size) noexcept -> const char* {
  const char* src = dst;
  auto* const finish = dst + size;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  // Compact one simple escape per block. All 16 input bytes are loaded
  // before the overlapping store. After a shift the next iteration
  // overwrites the last lane. Multiple or split escapes advance singly.
  constexpr uint8x16_t lanes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  while (size >= 512 && finish - dst >= 16) {
    const auto block = vld1q_u8(::hosq::detail::byte_data(src));
    const auto slash = vceqq_u8(block, vdupq_n_u8('\\'));
    if (!has_special_byte(slash)) {
      vst1q_u8(::hosq::detail::byte_data(dst), block);
      src += 16;
      dst += 16;
      continue;
    }
    const auto pairs = vshrn_n_u16(vreinterpretq_u16_u8(slash), 4);
    const auto mask = vget_lane_u64(vreinterpret_u64_u8(pairs), 0) & 0x1111111111111111ULL;
    const auto n = static_cast<std::size_t>(std::countr_zero(mask)) / 4;
    const auto shifted = vextq_u8(block, block, 1);
    const auto index = vdupq_n_u8(static_cast<std::uint8_t>(n));
    const auto keep = vcltq_u8(lanes, index);
    const auto next = vandq_u8(slash, vceqq_u8(shifted, vdupq_n_u8('u')));
    if ((mask & (mask - 1)) || (mask >> 60) || has_special_byte(next)) {
      const auto c = static_cast<unsigned char>(src[n + 1]);
      if (c == 'u') break;
      std::memmove(dst, src, n);
      dst[n] = simple_escapes[c];
      src += n + 2;
      dst += n + 1;
      continue;
    }
    // Letter escapes are in the ASCII range 96..127. Punctuation
    // escapes already have the right value after shifting.
    const auto escapes = vld1q_u8_x2(::hosq::detail::byte_data(simple_escapes.data() + 96));
    auto text = vbslq_u8(keep, block, shifted);
    const auto decoded = vqtbl2q_u8(escapes, vsubq_u8(shifted, vdupq_n_u8(96)));
    text = vbslq_u8(vtstq_u8(decoded, slash), decoded, text);
    vst1q_u8(::hosq::detail::byte_data(dst), text);
    src += 16;
    dst += 15;
  }
#endif
  while (dst != finish) {
    if (*src != '\\') {
      *dst++ = *src++;
    } else {
      if (src[1] == 'u') return src;
      *dst++ = simple_escapes[static_cast<unsigned char>(src[1])];
      src += 2;
    }
  }
  return nullptr;
}

template <bool Quoted, bool CheckUtf8, class Output>
inline auto read_escaped_string(const char* start, const char* p, const char* end, Output& out)
    -> const char* {
  // Keep the staging buffer below 4 KiB to avoid stack-probe calls on Darwin.
  std::array<char, Quoted ? 2048 : 384> buffer{};
  char* const limit = buffer.data() + buffer.size() - 4;
  char* dst = buffer.data();
  constexpr auto& escapes = simple_escapes;
  auto flush = [&]() -> auto {
    out.append(buffer.data(), static_cast<std::size_t>(dst - buffer.data()));
    dst = buffer.data();
  };
  // When the first block spills, make room for the next block too.
  // A final flush alone still allocates only the decoded length.
  auto spill = [&]() -> void {
    if constexpr (Quoted && requires {
                    out.empty();
                    out.reserve(buffer.size());
                  }) {
      if (out.empty()) out.reserve(2 * buffer.size());
    }
    flush();
  };
  const auto prefix = static_cast<std::size_t>(p - start);
  if (prefix < static_cast<std::size_t>(limit - buffer.data())) {
    std::memcpy(buffer.data(), start, prefix);
    dst += prefix;
  } else {
    out.append(start, prefix);
  }
  while (p != end) {
    if (dst >= limit) [[unlikely]]
      spill();
    const auto c = static_cast<unsigned char>(*p);
    if (c < 0x80) {
      ++p;
      if (c == '"') {
        if constexpr (!Quoted) return nullptr;
        flush();
        return p;
      }
      if (c == '\\') {
        if (p == end) return nullptr;
        const auto escaped = static_cast<unsigned char>(*p++);
        if (escaped == 'u') {
          const auto decoded = decode_unicode_escape(p, end, dst);
          if (!decoded.next) return nullptr;
          p = decoded.next;
          dst = decoded.dst;
        } else {
          if (escaped >= escapes.size() || escapes[escaped] == 0) return nullptr;
          *dst++ = escapes[escaped];
        }
        if constexpr (Quoted) {
          // Only commit the printable prefix; speculative bytes in the
          // staging buffer after dst are never flushed.
          while (end - p >= 16 && limit - dst >= 16) {
            const auto flags = copy_record_block(dst, p);
            if (has_special_byte(flags)) {
              const auto plain = first_special_byte(flags);
              p += plain;
              dst += plain;
              break;
            }
            p += 16;
            dst += 16;
          }
        }
      } else if (c < 0x20) {
        return nullptr;
      } else {
        *dst++ = static_cast<char>(c);
      }
    } else if constexpr (!CheckUtf8) {
      *dst++ = *p++;
    } else {
      const auto n = static_cast<std::size_t>(end - p);
#if (defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE
      if constexpr (Quoted) {
        if (n >= 129 && (static_cast<unsigned char>(p[16]) & 0x80)) {
          if (limit - dst < 128 && dst != buffer.data()) spill();
          const auto capacity = static_cast<std::size_t>(limit - dst);
          if (const auto count = copy_multibyte_run(p, std::min(n - 1, capacity), dst)) {
            p += count;
            dst += count;
            continue;
          }
        }
      }
#endif
      if (c < 0xe0) {
        if (!copy_utf8_sequence<2>(dst, p, n)) return nullptr;
        p += 2;
        dst += 2;
      } else if (c < 0xf0) {
        if (!copy_utf8_sequence<3>(dst, p, n)) return nullptr;
        p += 3;
        dst += 3;
      } else {
        if (!copy_utf8_sequence<4>(dst, p, n)) return nullptr;
        p += 4;
        dst += 4;
      }
    }
  }
  if constexpr (Quoted) return nullptr;
  flush();
  return end;
}

template <bool CheckUtf8>
inline auto unescape_json_string(std::string_view body, std::string& out) -> bool {
  out.clear();
  if (body.empty()) return true;
  if (read_escaped_string<false, CheckUtf8>(body.data(), body.data(), body.data() + body.size(),
                                            out))
    return true;
  out.clear();
  return false;
}

}  // namespace hosq::detail::string_codec
