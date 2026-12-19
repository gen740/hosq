#pragma once

#include <concepts>
#include <type_traits>

#include "hosq/detail/input_view.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/writer_base.hh"

namespace hosq::ext {

template <WriterConcept W>
struct EncodeValue;

}  // namespace hosq::ext

namespace hosq::encode::detail {

struct ValueImpl;
template <hosq::detail::ElemT E>
struct TypedArrayImpl;
template <hosq::detail::ElemT K, hosq::detail::ElemT V>
struct TypedMappingImpl;
template <hosq::detail::ElemT E>
struct TypedOptionalImpl;

}  // namespace hosq::encode::detail

namespace hosq::detail {

// Check the exact specialization. Inheriting a built-in implementation
// may add overloads and does not authorize bypassing those overloads.
template <class Replacement>
concept BuiltinEncoder = std::same_as<typename Replacement::default_pipeline, Replacement>;

template <class W, class P>
concept DefaultPipeline = BuiltinEncoder<ext::EncodePipeline<W, P>>;

template <class W, class P, class T>
concept CustomPipeline = !DefaultPipeline<W, P> &&
                         requires(const T& v, W& w) { ext::EncodePipeline<W, P>::encode(v, w); };

template <class W>
concept NativeValueEncoder =
    std::same_as<typename ext::EncodeValue<W>::native_adapter, ext::EncodeValue<W>> &&
    std::same_as<typename ext::EncodeValue<W>::native_encoder, ext::EncodeValue<W>>;

template <class P>
struct IsValuePipeline : std::false_type {};

template <auto Step>
  requires std::same_as<std::remove_cvref_t<decltype(Step)>, encode::detail::ValueImpl>
struct IsValuePipeline<Pipeline<Step>> : std::true_type {};

template <class P>
concept ValuePipelineT = IsValuePipeline<P>::value;

template <class W, class E>
concept DefaultValueElement =
    ValuePipelineT<typename E::encoder_type> && IdentityInput<typename E::storage_type> &&
    DefaultPipeline<W, typename E::encoder_type>;

template <class Step>
struct IsReadOnlySemanticEncodeStep : std::false_type {};

template <>
struct IsReadOnlySemanticEncodeStep<encode::detail::ValueImpl> : std::true_type {};

template <ElemT E>
struct IsReadOnlySemanticEncodeStep<encode::detail::TypedArrayImpl<E>> : std::true_type {};

template <ElemT K, ElemT V>
struct IsReadOnlySemanticEncodeStep<encode::detail::TypedMappingImpl<K, V>> : std::true_type {};

template <ElemT E>
struct IsReadOnlySemanticEncodeStep<encode::detail::TypedOptionalImpl<E>> : std::true_type {};

}  // namespace hosq::detail
