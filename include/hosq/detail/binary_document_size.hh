#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/mapping_value.hh"

namespace hosq::detail {

// CBOR and MessagePack use the same initial allocation heuristic. Inspect
// individual fields and sample large batches of variable-width records.
// These are hints, never bounds or encoded lengths.
struct BinaryDocumentSize {
  template <class T>
  static HOSQ_ALWAYS_INLINE auto estimate(const T& obj) noexcept -> std::size_t {
    return std::apply(
        [](const auto&... entry) -> auto { return (std::size_t{4} + ... + field(entry)); },
        ::hosq::detail::as_tuple(obj));
  }

 private:
  template <class Entry>
  static HOSQ_ALWAYS_INLINE auto field(const Entry& entry) noexcept -> std::size_t {
    const auto& v = *entry;
    if constexpr (IsOmitAbsentField<Entry>::value) {
      if (!v.has_value()) return 0;
    }
    using T = typename Entry::value_type::storage_type;
    constexpr auto key = Entry::key_literal.size() + 2;
    if constexpr (WriterText<T>)
      return key + v.size() + 3;
    else if constexpr (is_writer_sequence_v<T>) {
      using Item = typename T::value_type;
      auto width = average<Item>();
      // Large batches can be dominated by variable-length strings. Sample
      // a few rows without turning reservation into a second encoding pass.
      if constexpr (ObjectSchemaT<Item>) {
        constexpr std::size_t limit = std::size_t{64} * 1024 * 1024;
        if (v.size() >= 64 && v.size() <= limit) {
          const auto sample = estimate(v.front()) + estimate(v[v.size() / 2]) + estimate(v.back());
          width = std::max(width, std::min(sample / 3, limit / v.size()));
        }
      }
      return key + v.size() * width + 5;
    } else if constexpr (IsMappingValue<T>::value)
      return key + v.size() * 32 + 5;
    else if constexpr (ObjectSchemaT<T>)
      return key + estimate(v);
    else
      return key + 8;
  }

  template <class T>
  static consteval auto average() noexcept -> std::size_t {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::same_as<U, std::nullptr_t> || std::same_as<U, bool>)
      return 1;
    else if constexpr (std::integral<U>)
      return 5;
    else if constexpr (std::floating_point<U>)
      return sizeof(U) + 1;
    else if constexpr (WriterText<U>)
      return 18;
    else if constexpr (is_specialization_v<U, std::optional>)
      return average<typename U::value_type>();
    else if constexpr (is_writer_sequence_v<U>)
      return 4 * average<typename U::value_type>() + 3;
    else if constexpr (ObjectSchemaT<U>) {
      using Fields = decltype(::hosq::detail::as_tuple(std::declval<const U&>()));
      return []<class... F>(std::type_identity<std::tuple<F...>>) -> auto {
        return (std::size_t{2} + ... +
                (std::remove_cvref_t<F>::key_literal.size() + 2 +
                 average<typename std::remove_cvref_t<F>::value_type::storage_type>()));
      }(std::type_identity<Fields>{});
    } else
      return 12;
  }
};

}  // namespace hosq::detail
