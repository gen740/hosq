#pragma once

#include <concepts>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/encode_fwd.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/pipeline.hh"
#include "hosq/pipeline/encode.hh"

namespace hosq::detail {

using DirectValuePipeline = std::remove_cvref_t<decltype(encode::value)>;

// Shared eligibility check for writers that emit typed objects directly.
// Each writer supplies its literal-key rule and whether it can emit null.
// Only writers that emit a format-specific step may opt into it.
template <class W, auto AcceptKey, bool AllowNull, template <class> class... ExtraSteps>
struct DirectObject {
  template <class T>
  static consteval auto accepts() -> bool {
    using U = std::remove_cvref_t<T>;
    if constexpr (!ObjectSchemaT<U> || !NativeValueEncoder<W>) {
      return false;
    } else {
      using Tuple = decltype(detail::as_tuple(std::declval<const U&>()));
      return []<std::size_t... I>(std::index_sequence<I...>) -> bool {
        return (entry<std::remove_cvref_t<std::tuple_element_t<I, Tuple>>>() && ...);
      }(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
    }
  }

 private:
  template <class E>
  static consteval auto entry() -> bool {
    if constexpr (ConstKeyEntryT<E>) {
      if constexpr (AcceptKey(E::key_literal.view())) return element<typename E::value_type>();
    }
    return false;
  }

  template <class T>
  static consteval auto storage() -> bool {
    using U = std::remove_cvref_t<T>;
    if constexpr (std::same_as<U, std::nullptr_t>)
      return AllowNull;
    else if constexpr (WriterText<U> || std::same_as<U, float> || std::same_as<U, double> ||
                       (std::integral<U> && sizeof(U) <= 8))
      return true;
    else if constexpr (is_specialization_v<U, std::optional>)
      return storage<typename U::value_type>();
    else if constexpr (is_writer_sequence_v<U>) {
      using Item = typename U::value_type;
      if constexpr (std::same_as<Item, bool>)
        return false;
      else
        return storage<Item>();
    } else
      return accepts<U>();
  }

  template <class E>
  static consteval auto element() -> bool {
    using U = std::remove_cvref_t<E>;
    if constexpr (!ElemT<U>) {
      return false;
    } else {
      using Storage = typename U::storage_type;
      using Encoder = typename U::encoder_type;
      if constexpr (!IdentityInput<Storage> || CustomPipeline<W, Encoder, Storage>)
        return false;
      else if constexpr (ValuePipelineT<Encoder>)
        return storage<Storage>();
      else
        return EncoderStep<Encoder>::value;
    }
  }

  template <class Step>
  struct Supported : std::bool_constant<(is_specialization_v<Step, ExtraSteps> || ...)> {};

  template <class E>
  struct Supported<encode::detail::TypedArrayImpl<E>>
      : std::bool_constant<!std::same_as<typename E::storage_type, bool> && element<E>()> {};

  template <class E>
  struct Supported<encode::detail::TypedOptionalImpl<E>> : std::bool_constant<element<E>()> {};

  template <class K, class V>
  struct Supported<encode::detail::TypedMappingImpl<K, V>>
      : std::bool_constant<WriterText<typename K::storage_type> &&
                           WriterText<typename V::storage_type> && DefaultValueElement<W, K> &&
                           DefaultValueElement<W, V>> {};

  template <class Enc>
  struct EncoderStep : std::false_type {};

  template <auto Step>
  struct EncoderStep<Pipeline<Step>> : Supported<std::remove_cvref_t<decltype(Step)>> {};
};

}  // namespace hosq::detail
