#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/typed_containers.hh"
#include "hosq/pipeline/typed_decode.hh"

namespace hosq::detail::direct_text {

// JSON and TOML can decode these exact pipelines into fields directly.
// Unknown steps, aliases and escaped keys stay on the ordinary reader path.
// Both parsers track field presence in a single word.
inline constexpr std::size_t kMaxFields = std::numeric_limits<std::uint64_t>::digits;

template <class T>
struct IsDirectObject;

template <class Pipe>
struct IsDirectPipe;

template <class E>
concept DirectElement =
    ElemT<E> && IsDirectPipe<typename std::remove_cvref_t<E>::decoder_type>::value;

template <class Step>
struct DirectStepInfo : std::false_type {};

template <class E>
struct DirectStepInfo<decode::detail::TypedArrayImpl<E>>
    : std::bool_constant<DirectElement<E> && !std::same_as<typename E::storage_type, bool>> {
  using kind = decode::detail::TypedArrayImpl<E>;
  using elem_type = E;
};

template <class E>
struct DirectStepInfo<decode::detail::SpanImpl<E>>
    : DirectStepInfo<decode::detail::TypedArrayImpl<E>> {
  using kind = decode::detail::SpanImpl<E>;
};

template <class K, class V>
struct DirectStepInfo<decode::detail::TypedMappingImpl<K, V>>
    : std::bool_constant<(IsOwnedTypedStringPipeline<typename K::decoder_type>::value &&
                          IsOwnedTypedStringPipeline<typename V::decoder_type>::value) ||
                         (document_text<typename K::decoder_type> &&
                          document_text<typename V::decoder_type>)> {
  using kind = decode::detail::TypedMappingImpl<K, V>;
};

template <class E>
struct DirectStepInfo<decode::detail::TypedOptionalImpl<E>> : std::bool_constant<DirectElement<E>> {
  using kind = decode::detail::TypedOptionalImpl<E>;
  using elem_type = E;
};

template <class E>
struct DirectStepInfo<decode::detail::TypedValueImpl<E>> : std::bool_constant<DirectElement<E>> {
  using kind = decode::detail::TypedValueImpl<E>;
  using elem_type = E;
};

template <class Pipe>
struct IsDirectContainerPipe : std::false_type {};

template <auto Step, auto Store>
  requires NonOptionalStore<std::remove_cv_t<decltype(Store)>>
struct IsDirectContainerPipe<Pipeline<Step, Store>>
    : DirectStepInfo<std::remove_cvref_t<decltype(Step)>> {};

template <class Step>
struct IsToObjectStep : std::false_type {};

template <class Target>
struct IsToObjectStep<decode::detail::ToImpl<Target>>
    : std::bool_constant<IsDirectObject<Target>::value> {};

template <class Pipe>
struct IsDirectObjectPipe : std::false_type {};

template <auto Scan, auto Dec, auto Store>
  requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanObject> &&
           NonOptionalStore<std::remove_cv_t<decltype(Store)>>)
struct IsDirectObjectPipe<Pipeline<Scan, Dec, Store>>
    : IsToObjectStep<std::remove_cvref_t<decltype(Dec)>> {};

template <class Pipe>
inline constexpr bool is_direct_bool_pipe =
    std::same_as<
        Pipe, std::remove_cvref_t<decltype(scan::scalar | decode::typed_boolean | store::assign)>> ||
    std::same_as<Pipe,
                 std::remove_cvref_t<decltype(scan::scalar | decode::typed_boolean | store::once)>>;

template <class Pipe>
struct IsDirectPipe {
  static constexpr bool value = TypedNumScalarPipeInfo<Pipe, true>::value || document_text<Pipe> ||
                                IsOwnedTypedStringPipeline<Pipe>::value ||
                                is_direct_bool_pipe<Pipe> || IsDirectContainerPipe<Pipe>::value ||
                                IsDirectObjectPipe<Pipe>::value;
};

template <class Entry>
consteval auto is_direct_entry() -> bool {
  using E = std::remove_cvref_t<Entry>;
  if constexpr (!ConstKeyEntryT<E>) {
    return false;
  } else {
    if constexpr (requires { E::alias_literals; }) {
      if constexpr (E::alias_literals.size() > 0) return false;
    }
    constexpr auto key = E::key_literal.view();
    if constexpr (string_codec::copyable_prefix<false>(key) != key.size()) {
      return false;
    } else {
      return DirectElement<typename E::value_type>;
    }
  }
}

template <class T>
struct IsDirectObject {
  static consteval auto check() -> bool {
    using U = std::remove_cvref_t<T>;
    if constexpr (!ObjectSchemaT<U>) {
      return false;
    } else {
      using Tuple = decltype(::hosq::detail::as_tuple(std::declval<U&>()));
      if constexpr (std::tuple_size_v<Tuple> == 0 || std::tuple_size_v<Tuple> > kMaxFields) {
        return false;
      } else {
        return []<std::size_t... I>(std::index_sequence<I...>) -> bool {
          return (is_direct_entry<std::tuple_element_t<I, Tuple>>() && ...);
        }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
      }
    }
  }

  static constexpr bool value = check();
};

// Fields that permit omission need no input bit. Other policies can
// still handle a missing field after the direct reader yields to the pipeline.
template <class Fields>
consteval auto required_mask() -> std::uint64_t {
  static_assert(std::tuple_size_v<Fields> <= kMaxFields);
  return []<std::size_t... I>(std::index_sequence<I...>) -> auto {
    return (std::uint64_t{0} | ... |
            (IsOmitAbsentField<std::remove_cvref_t<std::tuple_element_t<I, Fields>>>::value
                 ? std::uint64_t{0}
                 : std::uint64_t{1} << I));
  }(std::make_index_sequence<std::tuple_size_v<Fields>>{});
}

// Speculation must not edit the input before trailing syntax and all
// fields have been accepted. Checkpoints can discard a prefix of this list.
struct PendingText {
  char* body;
  std::size_t size;
  PendingText* previous;
};

inline void defer_text(PendingText*& head, DocumentStorage& storage, const char* first,
                       std::size_t size) {
  auto input = storage.input();
  char* dst = input.data() + (first - input.data());
  head = std::construct_at(storage.slots<PendingText>(1), dst, size, head);
}

template <class T>
inline constexpr bool small_view_element =
    std::is_arithmetic_v<T> || std::same_as<T, std::string_view>;

template <class T, std::size_t N>
inline constexpr bool small_view_element<std::span<T, N>> =
    N == std::dynamic_extent && !std::same_as<T, const double>;

// Stage short child arrays without constructing absent records. Copy only
// the live prefix into the document, or continue in the growable vector.
template <class T>
inline constexpr bool stage_children =
    std::same_as<T, std::string_view> ||
    (ObjectSchemaT<T> && std::is_trivially_copyable_v<T> && sizeof(T) <= 64);

template <class T, class Vec, class Next>
auto read_children(DocumentStorage& storage, std::span<const T>& out, Vec& values, Next next)
    -> bool {
  constexpr std::size_t count = std::same_as<T, std::string_view> ? 16 : 8;
  std::array<std::optional<T>, count> prefix;
  for (std::size_t i = 0; i < count; ++i) {
    bool done = false;
    if (!next(prefix[i].emplace(), done)) return false;
    if (done) {
      auto* data = storage.slots<T>(i + 1);
      for (std::size_t j = 0; j <= i; ++j) std::construct_at(data + j, std::move(prefix[j].value()));
      out = {data, i + 1};
      return true;
    }
  }
  values.reserve(2 * count);
  for (auto& entry : prefix) {
    if (!entry) return false;
    values.push_back(std::move(*entry));
  }
  return true;
}

// Numeric child arrays cannot recurse into a list of spans. Reuse the
// temporary list across siblings, retaining only the populated views.
struct SpanLists {
  std::optional<std::pmr::vector<std::span<const double>>> doubles;

  template <class Item, class Read>
  auto parse(DocumentStorage& storage, std::span<const Item>& out, Read read) -> bool {
    if constexpr (std::same_as<Item, std::span<const double>>) {
      if (!doubles) doubles.emplace(storage.resource());
      doubles->clear();
      if (!read(*doubles)) return false;
      if (!doubles->empty()) {
        auto* data = storage.slots<Item>(doubles->size());
        std::uninitialized_copy_n(doubles->begin(), doubles->size(), data);
        out = {data, doubles->size()};
      }
    } else {
      std::pmr::vector<Item> values(storage.resource());
      if (!read(values)) return false;
      if (!values.empty()) out = storage.keep(std::move(values));
    }
    return true;
  }
};

// Sample a bounded number of bytes, including the middle of the input.
// A separator or a new container usually implies one more node. Quotes
// and uneven records can bias the estimate, so leave room for growth.
template <char Assignment>
inline auto node_capacity(std::string_view input) noexcept -> std::size_t {
  constexpr std::size_t samples = 8, width = 512;
  if (input.size() < 4 * samples * width) return input.size() / 7 + 16;
  const auto stride = input.size() / samples;
  unsigned count = 0;
  for (std::size_t i = 0; i < samples; ++i) {
    const std::string_view block(input.data() + i * stride + (stride - width) / 2, width);
    for (const char c : block) count += (c == ',') | (c == Assignment) | (c == '[') | (c == '{');
  }
  const auto weight = std::clamp<unsigned>(count + count / 8, 64, 1024);
  return (stride / width) * weight + (stride % width) * weight / width + 16;
}

// Estimate capacity only when a numeric array spills its local prefix.
// A bracket in a comment may shorten the hint. It never terminates parsing.
// Bound both the lookahead and the allocation even on malformed input.
inline auto numeric_capacity(const char* start, const char* next, const char* end, std::size_t count)
    -> std::size_t {
  const auto limit = std::min<std::size_t>(end - next, 32768);
  const auto* close = static_cast<const char*>(std::memchr(next, ']', limit));
  if (!close) return count * 2;
  const auto width = static_cast<std::size_t>(next - start);
  const auto extra = static_cast<std::size_t>(close - next) * count / width;
  return std::clamp<std::size_t>(count + extra + extra / 8 + 1, count * 2, 4096);
}

// Estimate from eight complete records, allowing some variation in
// row size. The remaining input may include siblings, so bound the hint.
template <class Vec>
void reserve_rows(Vec& rows, const char* start, const char* p, const char* end,
                  std::size_t byte_limit) {
  const auto consumed = static_cast<std::size_t>(p - start);
  const auto estimate = static_cast<std::size_t>(end - p) / std::max<std::size_t>(1, consumed / 9);
  rows.reserve(std::min<std::size_t>(8 + estimate, byte_limit / sizeof(typename Vec::value_type)));
}

}  // namespace hosq::detail::direct_text
