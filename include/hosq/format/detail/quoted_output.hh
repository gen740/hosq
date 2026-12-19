#pragma once

#include <array>
#include <cstddef>
#include <cstring>
#include <string_view>

#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/detail/direct_output.hh"

namespace hosq::detail {

// JSON strings and TOML basic strings have the same quoting and UTF-8 rules.
// Only publish a string after both its contents and its closing quote fit.
template <bool CheckUtf8>
struct QuotedOutput : DirectOutput {
  using DirectOutput::DirectOutput;

  // Leave room for the caller's next delimiter, even when escaping expands the text.
  HOSQ_ALWAYS_INLINE auto write_string(std::string_view text, std::size_t suffix = 1) -> bool {
    using namespace string_codec;
    const auto size = text.size();
    ensure(size + 2 + suffix);
    char* const dst = cur + 1;
    const char* const src = text.data();
#if (defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)) || defined(__SSE2__)
    if (size >= 4 && size < 16) {
      const bool plain = size < 8 ? copy_ends<4>(dst, text) : copy_ends<8>(dst, text);
      if (plain) return close(dst + size);
    }
    if constexpr (!CheckUtf8) {
      if (size >= 16 && size <= 32) {
        const auto first = scan_plain_utf8_block(src);
        const auto last = scan_plain_utf8_block(src + size - 16);
        if (!has_special_byte(first | last)) {
          std::memcpy(dst, src, 16);
          std::memcpy(dst + size - 16, src + size - 16, 16);
          return close(dst + size);
        }
      }
    }
#endif
    if (size < 16) {
      std::size_t i = 0;
      while (i < size) {
        const auto c = static_cast<unsigned char>(src[i]);
        if (!needs_escape_or_validation<!CheckUtf8>(c)) {
          dst[i] = src[i];
          ++i;
        } else if (c < 0x80) {
          return write_tail(text, i, suffix);
        } else if (c < 0xe0) {
          if (!copy_utf8_sequence<2>(dst + i, src + i, size - i)) return false;
          i += 2;
        } else if (c < 0xf0) {
          if (!copy_utf8_sequence<3>(dst + i, src + i, size - i)) return false;
          i += 3;
        } else {
          if (!copy_utf8_sequence<4>(dst + i, src + i, size - i)) return false;
          i += 4;
        }
      }
      return close(dst + size);
    }
    if constexpr (CheckUtf8) {
      const auto plain = copy_record_prefix(dst, text);
      if (plain == size) return close(dst + size);
      return write_tail(text, plain, suffix);
    }
    return write_tail(text, 0, suffix);
  }

 private:
#if (defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)) || defined(__SSE2__)
  // Combine both ends into one block. Even overlapping loads stay inside the view.
  template <std::size_t Width>
  static HOSQ_ALWAYS_INLINE auto copy_ends(char* dst, std::string_view text) -> bool {
    using namespace string_codec;
    const auto last = text.size() - Width;
    std::array<char, 16> block{};
    std::memcpy(block.data(), text.data(), Width);
    std::memcpy(block.data() + Width, text.data() + last, Width);
    if constexpr (Width == 4) std::memcpy(block.data() + 8, block.data(), 8);
    const auto flags =
        CheckUtf8 ? scan_plain_block(block.data()) : scan_plain_utf8_block(block.data());
    if (has_special_byte(flags)) return false;
    std::memcpy(dst, block.data(), Width);
    std::memcpy(dst + last, block.data() + Width, Width);
    return true;
  }
#endif

  HOSQ_ALWAYS_INLINE auto close(char* last) -> bool {
    *cur = '"';
    *last = '"';
    cur = last + 1;
    return true;
  }

  [[gnu::noinline]] auto write_tail(std::string_view text, std::size_t plain, std::size_t suffix)
      -> bool {
    using namespace string_codec;
    const auto tail = text.substr(plain);
    const auto room = static_cast<std::size_t>(end - cur) - plain - 2 - suffix;
    auto* const dst = cur + 1 + plain;
    char* next = nullptr;
    if constexpr (CheckUtf8)
      next = copy_record_escaped_tail(dst, tail, room);
    else
      next = tail.size() < 512 ? copy_trusted_blocks<false>(dst, tail, room)
                               : copy_trusted_tail(dst, tail, room);
    if (next) return close(next);

    // The checked copy may stop for lack of scratch space even if the final
    // text fits. Validate that suffix before retrying without the scratch bound.
    if constexpr (CheckUtf8) {
      if (!valid_string_tail(tail)) return false;
      next = copy_trusted_tail(dst, tail, room);
    }
    // Grow only for actual expansion. Rebase the suffix after a reallocation.
    while (!next) {
      grow(static_cast<std::size_t>(end - cur) + 1);
      next = copy_trusted_tail(cur + 1 + plain, tail,
                               static_cast<std::size_t>(end - cur) - plain - 2 - suffix);
    }
    return close(next);
  }
};

}  // namespace hosq::detail
