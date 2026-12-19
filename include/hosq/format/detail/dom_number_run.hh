#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "hosq/detail/conversion/wire_integer.hh"
#include "hosq/dom.hh"
#include "hosq/format/detail/binary_dom.hh"

namespace hosq::detail {

// A zero width sends the tag to the full decoder. Width includes the tag.
// The immediate covers signed one-byte integers. Other payloads are unsigned
// big-endian integers or the unmodified bits of a double.
struct ScalarTag {
  DomKind kind;
  std::uint8_t aux;
  std::uint8_t width;
  std::int8_t immediate;

  // The caller has checked the tag plus eight readable bytes. One-byte
  // values ignore the load, with a masked shift to avoid shifting by 64.
  auto bits(const unsigned char* payload) const noexcept -> std::uint64_t {
    const auto word = wire_integer::load<std::uint64_t>(payload, false);
    const unsigned shift = (8u * (9u - width)) & 63u;
    return width == 1 ? static_cast<std::uint64_t>(immediate) : word >> shift;
  }
};

// Mask away bytes after a short key, which may contain non-ASCII tags.
// Called with p at the tag and at least one byte left.
inline auto short_ascii_key(const unsigned char* p, const unsigned char* end,
                            unsigned length) noexcept -> bool {
  if (length == 0 || length > 8 || end - p < 9) return false;
  const auto word = wire_integer::load<std::uint64_t>(p + 1, false);
  return (word & (0x8080808080808080ULL << (64 - 8 * length))) == 0;
}

// Once a short key is validated, a fixed-width scalar can commit both
// nodes together. Leave the cursor and node count unchanged on a miss.
inline auto append_scalar_pair(DomNodeVector& nodes, const unsigned char*& p,
                               const unsigned char* end, const std::array<ScalarTag, 256>& specs,
                               std::uint64_t offset, unsigned length, std::uint32_t& last) -> bool {
  if (end - p < 9 || nodes.capacity() - nodes.size() < 2) return false;
  const auto tag = specs[*p];
  if (!tag.width) return false;
  const auto key = static_cast<std::uint32_t>(nodes.size());
  last = key + 1;
  nodes[key] = DomNode::leaf(DomKind::String, 0, last, length, offset);
  nodes[last] = DomNode::leaf(tag.kind, tag.aux, key + 2, 0, tag.bits(p + 1));
  nodes.set_size_unchecked(key + 2);
  p += tag.width;
  return true;
}

// Small arrays of two reals are common in geometry. Every pair still has
// three tags to check. Leave a mixed or incomplete pair for the caller.
template <unsigned PairTag, unsigned Float64Tag>
inline auto append_float_pairs(DomNodeVector& nodes, const unsigned char*& p,
                               const unsigned char* end, std::uint32_t count, std::uint32_t& last)
    -> std::uint32_t {
  if (end - p < 2 || *p != PairTag) return 0;
  auto append = [&]<class UInt, unsigned Tag>() -> std::uint32_t {
    constexpr auto stride = 1 + sizeof(UInt);
    constexpr auto size = 1 + stride * 2;
    const auto read = [](const unsigned char* payload) -> double {
      const auto bits = wire_integer::load<UInt>(payload, false);
      if constexpr (sizeof(UInt) == 4)
        return std::bit_cast<float>(bits);
      else
        return std::bit_cast<double>(bits);
    };
    auto idx = static_cast<std::uint32_t>(nodes.size());
    const auto limit = std::min<std::size_t>(
        {count, static_cast<std::size_t>(end - p) / size, (nodes.capacity() - idx) / 3});
    std::uint32_t i = 0;
    for (; i < limit; ++i, p += size, idx += 3) {
      if (p[0] != PairTag || p[1] != Tag || p[1 + stride] != Tag) break;
      write_dom_double_pair(nodes.data() + idx, idx, read(p + 2), read(p + 2 + stride));
    }
    if (i) {
      nodes.set_size_unchecked(idx);
      last = idx - 3;
    }
    return i;
  };
  if (p[1] == Float64Tag) return append.template operator()<std::uint64_t, Float64Tag>();
  if (p[1] == Float64Tag - 1) return append.template operator()<std::uint32_t, Float64Tag - 1>();
  return 0;
}

// Both binary readers use a one-byte tag followed by big-endian payloads.
// Reserve only when at least one byte per element remains. The caller resumes
// its normal decoder at the first different tag, including nested values.
template <unsigned Float64Tag, unsigned Uint32Tag, class SmallInteger, class ReadInt>
inline auto append_number_run(DomNodeVector& nodes, const unsigned char*& p,
                              const unsigned char* end, std::uint32_t count,
                              SmallInteger small_integer, ReadInt read_int) -> std::uint32_t {
  const auto remaining = static_cast<std::size_t>(end - p);
  const auto base = nodes.size();
  if (count > remaining || count >= kDomNullIdx - base) return 0;
  nodes.reserve(base + count);
  if (count < 2) return 0;
  auto read = [&]<unsigned Tag, class UInt, DomKind Kind>() -> std::uint32_t {
    constexpr std::size_t stride = sizeof(UInt) + 1;
    if (count > remaining / stride) return 0;
    auto* dst = nodes.data() + base;
    std::uint32_t i = 0;
    for (; i < count && *p == Tag; ++i, p += stride) {
      const auto value = wire_integer::load<UInt>(p + 1, false);
      std::uint64_t bits = value;
      auto kind = Kind;
      if constexpr (Kind == DomKind::Double && sizeof(UInt) == 4) {
        bits = std::bit_cast<std::uint64_t>(static_cast<double>(std::bit_cast<float>(value)));
      } else if constexpr (Kind == DomKind::Uint64) {
        if (!(bits >> 63)) kind = DomKind::Int64;
      }
      dst[i] = DomNode::leaf(kind, 0, static_cast<std::uint32_t>(base + i + 1), 0, bits);
    }
    // No initialization pass over unused slots. Only publish written leaves.
    nodes.set_size_unchecked(static_cast<std::uint32_t>(base + i));
    return i;
  };
  if (*p == Float64Tag)
    return read.template operator()<Float64Tag, std::uint64_t, DomKind::Double>();
  if (*p == Float64Tag - 1)
    return read.template operator()<Float64Tag - 1, std::uint32_t, DomKind::Double>();
  if (*p == Uint32Tag) return read.template operator()<Uint32Tag, std::uint32_t, DomKind::Int64>();
  if (*p == Uint32Tag + 1)
    return read.template operator()<Uint32Tag + 1, std::uint64_t, DomKind::Uint64>();
  auto* dst = nodes.data() + base;
  std::uint32_t i = 0;
  for (; i < count; ++i, ++p) {
    const auto b = *p;
    std::int64_t v{};
    if (!small_integer(b, v)) break;
    dst[i] = DomNode::leaf(DomKind::Int64, 0, static_cast<std::uint32_t>(base + i + 1), 0,
                           static_cast<std::uint64_t>(v));
  }
  // A mixed-width integer vector still has a single semantic type. On
  // conversion failure read_int leaves p at the first unconsumed tag.
  for (; i < count; ++i) {
    std::int64_t v{};
    if (!read_int(p, end, v)) break;
    dst[i] = DomNode::leaf(DomKind::Int64, 0, static_cast<std::uint32_t>(base + i + 1), 0,
                           static_cast<std::uint64_t>(v));
  }
  nodes.set_size_unchecked(static_cast<std::uint32_t>(base + i));
  return i;
}

}  // namespace hosq::detail
