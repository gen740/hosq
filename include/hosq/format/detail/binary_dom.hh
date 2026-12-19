#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "hosq/detail/document_storage.hh"
#include "hosq/dom.hh"

namespace hosq::detail {

// The caller has checked the input and reserved three consecutive slots.
inline void write_dom_double_pair(DomNode* dst, std::uint32_t index, double x, double y) {
  dst[0] = {.kind = DomKind::Array, .next_sibling = index + 3, .count = 2};
  dst[0].set_children(index + 1, index + 2);
  dst[1] = DomNode::leaf(DomKind::Double, 0, index + 2, 0, std::bit_cast<std::uint64_t>(x));
  dst[2] = DomNode::leaf(DomKind::Double, 0, kDomNullIdx, 0, std::bit_cast<std::uint64_t>(y));
}

// Normalized timestamps need owned storage. Keep every earlier wire offset
// valid when switching to the document's reusable byte arena.
template <class State, class T>
inline void capture_binary_pod(DomData& data, const State& state, DomKind kind, const T& value) {
  if (!data.wire.external.empty()) {
    auto& previous = DomInternalAccess::storage(*document_storage(state)->destination());
    data.arena.swap(previous.arena);
    // A temporal array may contain no earlier payloads at all. Only copy
    // the slices already referenced, leaving numeric nodes in place.
    const auto input = data.wire.external;
    data.wire.external = {};
    data.arena.reserve(input.size());
    for (auto& node : data.nodes) {
      if (!node.has_bytes()) continue;
      node.set_offset(data.append_bytes(input.data() + node.offset(), node.count));
    }
  }
  const auto offset = data.append_bytes(&value, sizeof(T));
  const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
  data.nodes.push_back(DomNode::leaf(kind, 0, next, sizeof(T), offset));
}

// NUL and low control bytes are common in lengths, offsets and numeric
// payloads. Long runs without them suggest text-heavy input. This only
// chooses an initial capacity; every reader still checks and grows it.
inline void reserve_binary_nodes(DomData& data, std::string_view input, std::size_t width) {
  if (data.nodes.capacity()) return;
  if (input.size() >= 1U << 20) {
    unsigned text_blocks = 0;
    const auto stride = input.size() / 16;
    for (std::size_t i = 1; i < 16; ++i) {
      const auto sample = input.substr(i * stride, 256);
      if (std::ranges::none_of(sample, [](unsigned char c) -> bool { return c < 8; })) ++text_blocks;
    }
    if (text_blocks >= 4) width = 64;
  }
  data.nodes.reserve(input.size() / width + 16);
}

}  // namespace hosq::detail
