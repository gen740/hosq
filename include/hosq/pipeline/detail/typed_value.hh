#pragma once

#include <concepts>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/context.hh"
#include "hosq/detail/native_encode.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/element.hh"
#include "hosq/error.hh"
#include "hosq/pipeline.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/pipeline_util.hh"
#include "hosq/reader_base.hh"
#include "hosq/writer_base.hh"

namespace hosq::detail {

// Decode directly into a newly constructed container slot.
template <ElemT E, ReaderConcept R>
void decode_storage(typename E::storage_type& slot, R& reader, typename R::state_type& state) {
  static_assert(RequiredElemT<E>, "matching pipelines require a variant candidate");
  using Context = DecodeContext<typename E::storage_type, R, TryPhase::first>;
  Context ctx{slot, reader, state};
  // A custom step may produce a match only for this concrete reader.
  static_assert(std::same_as<decltype(invoke_stored_decoder<E>(ctx)), void>,
                "matching pipelines require a variant candidate");
  invoke_stored_decoder<E>(ctx);
}

template <ElemT E, ReaderConcept R>
auto decode_container_into(E& element, R& reader, typename R::state_type& state) -> void {
  DecodeContext<typename E::storage_type, R, TryPhase::first> ctx{element.storage(), reader, state};
  (void)invoke_required_decode(element, ctx);
}

template <ElemT E, ReaderConcept R>
auto decode_container_element(R& reader, typename R::state_type& state) -> typename E::storage_type {
  E element;
  decode_container_into(element, reader, state);
  return std::move(element.storage());
}

template <ElemT E, class Value, WriterConcept W>
auto encode_container_element(const Value& value, W& writer) -> bool {
  if constexpr (std::same_as<typename E::encoder_type,
                             std::remove_cvref_t<decltype(noop_encoder)>>) {
    return encode_error(writer, ErrorCode::unsupported_type,
                        "noop_encoder is reader-only; provide an encoder pipeline");
  } else if constexpr (!std::same_as<std::remove_cvref_t<Value>, typename E::storage_type>) {
    // vector<bool> exposes proxy references rather than bool references.
    const typename E::storage_type materialized(value);
    return encode_container_element<E>(materialized, writer);
  } else {
    // Match Encoder's const-facing interface while permitting mutable custom
    // contexts. Container encoders invoke the Elem pipeline, not storage
    // guessing.
    auto& storage = const_cast<typename E::storage_type&>(value);  // NOLINT
    EncodeContext<typename E::storage_type, W> ctx{storage, writer};
    invoke_stored_encoder<typename E::encoder_type, typename E::decoder_type>(value, ctx);
    return ::hosq::detail::writer_error(writer).is_ok();
  }
}

}  // namespace hosq::detail

namespace hosq::decode::detail {

template <hosq::detail::ElemT E>
struct TypedValueImpl {
  static_assert(hosq::detail::RequiredElemT<E>, "optional values cannot be matching pipelines");

  using result_type = typename E::storage_type;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> result_type {
    return hosq::detail::decode_container_element<E>(ctx.reader(), ctx.reader_state());
  }
};

// These steps can run directly against the enclosing field context. Custom
// steps keep their original Elem storage, scan phase, and write flag.
template <class Step>
concept StorageIndependentStep = std::same_as<typename Step::storage_independent_step, Step>;

template <hosq::detail::RequiredElemT E, auto... Steps>
consteval auto value_decoder(Pipeline<Steps...>) {
  return []<std::size_t... I>(std::index_sequence<I...>) -> auto {
    constexpr auto steps = std::tuple{Steps...};
    using StepsTuple = std::remove_cvref_t<decltype(steps)>;
    using Store = std::tuple_element_t<sizeof...(I), StepsTuple>;
    if constexpr (sizeof...(I) > 0 && std::same_as<Store, store::detail::AssignImpl> &&
                  (StorageIndependentStep<std::tuple_element_t<I, StepsTuple>> && ...))
      return Pipeline<std::get<I>(steps)...>{};
    else
      return step<TypedValueImpl<E>>;
  }(std::make_index_sequence<sizeof...(Steps) - 1>{});
}

}  // namespace hosq::decode::detail

namespace hosq::detail {

// An object field stores its schema once, as the base of its value Elem.
// Optional fields still need an independent engaged/disengaged state.
template <class T, auto Read, auto Store>
  requires(std::same_as<std::remove_cv_t<decltype(Store)>, store::detail::OnceImpl> &&
           is_specialization_v<std::remove_cv_t<decltype(Read)>, decode::detail::TypedValueImpl> &&
           std::is_class_v<T> && std::is_aggregate_v<T> && !std::is_final_v<T> && ObjectSchemaT<T>)
struct ElemStorage<T, Pipeline<Read, Store>> : T {
 protected:
  auto stored() noexcept -> T& { return *this; }

  [[nodiscard]] auto stored() const noexcept -> const T& { return *this; }
};

}  // namespace hosq::detail

namespace hosq::encode::detail {

template <hosq::detail::ElemT E>
struct TypedOptionalImpl {
  using element_type = E;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(const std::optional<typename E::storage_type>& value, Context& ctx) const -> void {
    if (!value) {
      (void)hosq::detail::encode_error(ctx.writer(), ErrorCode::invalid_object_state,
                                       "empty optional is missing and has no value to encode");
      return;
    }
    (void)hosq::detail::encode_container_element<E>(*value, ctx.writer());
  }
};

}  // namespace hosq::encode::detail
