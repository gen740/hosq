#pragma once

#include <algorithm>
#include <cstddef>
#include <string_view>

#include "hosq/dom.hh"

namespace hosq::detail {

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
