#pragma once

#include <concepts>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/detail/encode_fwd.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/writer_base.hh"

namespace hosq::detail::record_encode {

template <class T>
concept CompactNumber = (std::integral<T> && !std::same_as<T, bool> && sizeof(T) <= 8) ||
                        std::same_as<T, float> || std::same_as<T, double>;

template <class T>
constexpr bool inline_scalar = std::is_arithmetic_v<T> || std::same_as<T, std::string>;
template <class T>
constexpr bool inline_scalar<std::optional<T>> = inline_scalar<T>;

// Only standard numeric element encoding can bypass the per-element
// writer protocol. Never match an overridden pipeline or input view.
template <class W, class P, bool AllowReal = false>
struct RecordNumbers : std::false_type {};

template <class W, class Step, bool AllowReal>
struct RecordNumberStep : std::false_type {};

template <class W, class E, bool AllowReal>
  requires CompactNumber<typename E::storage_type> &&
           (AllowReal || std::integral<typename E::storage_type>) && DefaultValueElement<W, E>
struct RecordNumberStep<W, encode::detail::TypedArrayImpl<E>, AllowReal> : std::true_type {};

template <class W, class E, bool AllowReal>
  requires IdentityInput<typename E::storage_type>
struct RecordNumberStep<W, encode::detail::TypedOptionalImpl<E>, AllowReal>
    : RecordNumbers<W, typename E::encoder_type, AllowReal> {};

template <class W, auto Step, bool AllowReal>
  requires DefaultPipeline<W, Pipeline<Step>>
struct RecordNumbers<W, Pipeline<Step>, AllowReal>
    : RecordNumberStep<W, std::remove_cv_t<decltype(Step)>, AllowReal> {};

template <class W, class F, bool AllowReal>
concept RecordMember =
    hosq::detail::ConstKeyEntryT<F> && IdentityInput<typename F::value_type::storage_type> &&
    ((ValuePipelineT<typename F::value_type::encoder_type> &&
      DefaultPipeline<W, typename F::value_type::encoder_type> &&
      (inline_scalar<typename F::value_type::storage_type> ||
       (std::same_as<typename WriterTraits<W>::native_record_views, WriterTraits<W>> &&
        std::same_as<typename F::value_type::storage_type, std::string_view>))) ||
     RecordNumbers<W, typename F::value_type::encoder_type, AllowReal>::value);

template <class W, class T, bool AllowReal>
consteval auto is_record() -> bool {
  if constexpr (std::is_aggregate_v<T> && std::is_standard_layout_v<T> &&
                hosq::detail::ObjectSchemaT<T>) {
    using Fields = decltype(hosq::detail::as_tuple(std::declval<T&>()));
    return []<class... F>(std::type_identity<std::tuple<F...>>) -> auto {
      return (RecordMember<W, std::remove_cvref_t<F>, AllowReal> && ...);
    }(std::type_identity<Fields>{});
  }
  return false;
}

// A sole vector of records can use the row writer instead of the general
// object emitter. Each format chooses which number types its rows support.
template <class W, class T, bool AllowReal>
consteval auto is_single_record_array() -> bool {
  if constexpr (ObjectSchemaT<T>) {
    using Fields = decltype(::hosq::detail::as_tuple(std::declval<const T&>()));
    if constexpr (std::tuple_size_v<Fields> == 1) {
      using Entry = std::remove_cvref_t<std::tuple_element_t<0, Fields>>;
      using Storage = typename Entry::value_type::storage_type;
      if constexpr (is_specialization_v<Storage, std::vector>)
        return is_record<W, typename Storage::value_type, AllowReal>();
    }
  }
  return false;
}

}  // namespace hosq::detail::record_encode
