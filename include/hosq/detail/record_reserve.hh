#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>

#include "hosq/detail/record_encode.hh"

namespace hosq::detail::record_encode {

// In-place patterns can use a string object that is itself a row field as
// the destination. Check the row objects, not their strings' character data.
template <class Row>
inline auto rows_contain_output(const std::string& output, std::span<const Row> rows) noexcept
    -> bool {
  if (rows.empty()) return false;
  const auto less = std::less<const void*>{};
  return !less(&output, rows.data()) && less(&output, rows.data() + rows.size());
}

// Reuse already-reserved slack, with room to try at least a typical batch
// when the destination can grow. Only a writer's committed prefix is kept.
inline auto record_batch_room(const std::string& output, std::size_t target_bytes) noexcept
    -> std::size_t {
  const auto spare = output.capacity() - output.size();
  const auto remaining = output.max_size() - output.size();
  if (spare >= 1024) return spare;
  return std::min(std::max(spare, target_bytes), remaining);
}

template <class T>
auto has_long_text(const T& v) noexcept -> bool {
  if constexpr (::hosq::detail::is_specialization_v<T, std::optional>)
    return v && has_long_text(*v);
  else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>)
    return v.size() >= 1024;
  else
    return false;
}

template <class Row>
auto starts_with_long_text(std::span<const Row> rows) noexcept -> bool {
  return rows.size() >= 32 &&
         std::apply([](const auto&... field) -> auto { return (has_long_text(*field) || ...); },
                    ::hosq::detail::as_tuple(rows.front()));
}

// This is a hint, not a validation limit or a second encoding pass. A
// heuristic is useful when payload bytes dominate key/scalar overhead.
template <bool Binary>
struct RecordReserveHint {
  static constexpr std::size_t kLimit = std::size_t{64} * 1024 * 1024;
  std::size_t bytes = std::size_t{32} * 1024;

  auto add(std::size_t n, std::size_t width = 1) noexcept -> bool {
    if (n > (kLimit - bytes) / width) return false;
    bytes += n * width;
    return true;
  }

  template <class T>
  auto value(const T& v, std::size_t separation) noexcept -> bool {
    if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
      return !v || value(*v, separation);
    } else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>) {
      // Reserve modest space for occasional escapes. Dense escapes can
      // exceed this estimate and use the writer's ordinary growth policy.
      return add(v.size()) && (Binary || add(v.size() / 16)) && add(3);
    } else if constexpr (requires {
                           typename T::value_type;
                           v.size();
                         }) {
      constexpr auto width = Binary ? 9 : std::floating_point<typename T::value_type> ? 26 : 21;
      return add(v.size(), width + separation) && add(2);
    } else {
      return add(Binary ? 9 : std::is_floating_point_v<T> ? 26 : 21);
    }
  }

  template <class F>
  auto field(const F& f, std::size_t separation) noexcept -> bool {
    using Field = std::remove_cvref_t<F>;
    if constexpr (IsOmitAbsentField<Field>::value)
      if (!(*f).has_value()) return true;
    return add(Field::key_literal.view().size(), 2) && add(separation) && value(*f, separation);
  }
};

template <bool Binary = false, class Row>
[[gnu::noinline]] void reserve_record_hint(std::string& output, std::span<const Row> rows,
                                           std::size_t separation) {
  // Large prepared destinations already have a size estimate. Avoid a
  // second sample when there is room for at least a short row per record.
  const auto spare = output.capacity() - output.size();
  if (spare >= 1024 && spare / 16 >= rows.size()) return;
  RecordReserveHint<Binary> hint;
  // Sample adjacent rows in different parts of a large batch. A single
  // stride can systematically miss periodic changes in record size.
  constexpr std::size_t window = 16;
  constexpr std::size_t windows = 4;
  constexpr auto samples = window * windows;
  const auto base = hint.bytes;
  const auto count = std::min(rows.size(), samples);
  for (std::size_t i = 0; i < count; ++i) {
    const auto index = rows.size() <= samples
                           ? i
                           : ((rows.size() - window) / (windows - 1)) * (i / window) + i % window;
    if (!hint.add(8) ||
        !std::apply([&](const auto&... f) -> auto { return (hint.field(f, separation) && ...); },
                    ::hosq::detail::as_tuple(rows[index])))
      return;
  }
  if (rows.size() > samples) {
    const auto average = (hint.bytes - base + samples - 1) / samples;
    if (!hint.add(rows.size() - samples, average)) return;
  }
  if (hint.bytes <= output.capacity() - output.size() ||
      hint.bytes > output.max_size() - output.size())
    return;
#if defined(__cpp_exceptions)
  try {
#endif
    output.reserve(output.size() + hint.bytes);
#if defined(__cpp_exceptions)
  } catch (const std::bad_alloc&) {
    // A hint must not replace the original error or allocation behavior.
    return;
  }
#endif
}

}  // namespace hosq::detail::record_encode
