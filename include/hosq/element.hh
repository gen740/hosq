#pragma once

#include <concepts>
#include <type_traits>

#include "hosq/context.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/encode_fwd.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/pipeline_analysis.hh"
#include "hosq/detail/pipeline_analysis_io.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/error.hh"
#include "hosq/pipeline.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/reader_base.hh"
#include "hosq/writer_base.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

namespace detail {

template <class Pipeline, class Context = PipelineDecodeAnalysisContext>
using decoder_analysis_t =
    pipeline_analysis_t<PipelineVerificationMode::at_most_one_storage, Context, void, Pipeline>;

template <auto Decoder>
using elem_storage_t =
    pipeline_storage_t<decoder_analysis_t<std::remove_cvref_t<decltype(Decoder)>>>;

template <class T, class Pipeline>
struct ElemStorage {
 protected:
  auto stored() noexcept -> T& { return value_; }

  [[nodiscard]] auto stored() const noexcept -> const T& { return value_; }

 private:
  [[no_unique_address]] T value_{};
};

template <class Element, class Context>
HOSQ_ALWAYS_INLINE auto invoke_stored_decoder(Context& ctx);

/// Ordinary execution cannot erase the matching effect, even when a concrete
/// reader/context changes a pipeline's terminal from its analysis result.
template <class Element, class Context>
auto invoke_required_decode(Element& element, Context& ctx) -> ErrorState;

template <class Pipeline, class Decoder = void, class T, class Context>
HOSQ_ALWAYS_INLINE auto invoke_stored_encoder(const T& input, Context& ctx);

}  // namespace detail

template <auto Decoder, auto Encoder>
struct Elem {
  static_assert(detail::PipelineObject<decltype(Decoder)>, "Decoder must be a hosq::Pipeline");
  static_assert(detail::PipelineObject<decltype(Encoder)>, "Encoder must be a hosq::Pipeline");
};

/**
 * A single decoded/encoded field backed by a Decoder and Encoder pipeline pair.
 *
 * `storage_type` is derived from the decoder's `storage_type<Input>`
 * declaration.
 *
 * - `decoder_const_invokable<Context>` is `true` when the decoder pipeline
 *   can run with a `const Context&`, i.e. no step requires a mutable Context&.
 * - `encoder_const_invokable<Context>` is `true` when the encoder pipeline
 *   can run with a `const Context&`.
 */
template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
struct Elem<Decoder, Encoder>
    : detail::ElemStorage<detail::elem_storage_t<Decoder>, std::remove_cvref_t<decltype(Decoder)>> {
  using decoder_type = std::remove_cvref_t<decltype(Decoder)>;
  using encoder_type = std::remove_cvref_t<decltype(Encoder)>;

  using decoder_info = detail::decoder_analysis_t<decoder_type>;
  using storage_type = detail::pipeline_storage_t<decoder_info>;
  using decoder_terminal = detail::pipeline_terminal_t<decoder_info>;

  static_assert(!(std::same_as<decoder_terminal, void> &&
                  std::same_as<storage_type, detail::NoStorage>),
                "Decoder pipeline with void terminal must declare a storage_type<Input>; "
                "a no-storage decoder pipeline must have MatchResult terminal");

  using encoder_info =
      detail::pipeline_analysis_t<detail::PipelineVerificationMode::no_storage,
                                  detail::PipelineEncodeAnalysisContext, storage_type, encoder_type>;
  using encoder_terminal = detail::pipeline_terminal_t<encoder_info>;

  static_assert(std::same_as<encoder_terminal, void>,
                "Encoder pipeline must have a void terminal type");

  static_assert(std::same_as<decoder_terminal, void> || detail::MatchResultT<decoder_terminal>,
                "Decoder pipeline must have a terminal type of void or MatchResult");

  /// True when the decoder pipeline can be invoked with `const Context&`.
  template <class Context>
  static constexpr bool decoder_const_invokable =
      decoder_type::template callable_with_const_context<Context, void>();

  /// True when the encoder pipeline can be invoked with `const Context&`.
  template <class Context>
  static constexpr bool encoder_const_invokable =
      encoder_type::template callable_with_const_context<Context, storage_type>();

  Elem() = default;

  [[nodiscard]] auto value() const -> const storage_type&;

  [[nodiscard]] auto value() -> storage_type&;

  [[nodiscard]] auto operator*() -> storage_type&;

  [[nodiscard]] auto operator*() const -> const storage_type&;

  [[nodiscard]] auto operator->() -> storage_type*;

  [[nodiscard]] auto operator->() const -> const storage_type*;

  // Internal storage access used by Decoder to build a context even for
  // no-storage elements such as object keys.
  [[nodiscard]] auto storage() noexcept -> storage_type&;

  [[nodiscard]] auto storage() const noexcept -> const storage_type&;

  template <ReaderConcept R, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto decode(DecodeContext<storage_type, R, Phase>& ctx) {
    return detail::invoke_stored_decoder<Elem>(ctx);
  }

  template <ReaderConcept R, TryPhase Phase>
    requires(decoder_const_invokable<DecodeContext<storage_type, R, Phase>>)
  HOSQ_ALWAYS_INLINE auto decode(const DecodeContext<storage_type, R, Phase>& ctx) {
    return detail::invoke_stored_decoder<Elem>(ctx);
  }

  template <WriterConcept W>
    requires(!encoder_const_invokable<EncodeContext<storage_type, W>>)
  HOSQ_ALWAYS_INLINE auto encode(EncodeContext<storage_type, W>& ctx) const {
    return detail::invoke_stored_encoder<encoder_type, decoder_type>(storage(), ctx);
  }

  template <WriterConcept W>
    requires(encoder_const_invokable<EncodeContext<storage_type, W>>)
  HOSQ_ALWAYS_INLINE auto encode(const EncodeContext<storage_type, W>& ctx) const {
    return detail::invoke_stored_encoder<encoder_type, decoder_type>(storage(), ctx);
  }
};

/**
 * @brief Prevents Elem from being decomposed as an aggregate schema.
 *
 * Elem is itself an aggregate, but semantically it is a leaf field. This
 * overload is intentionally more constrained than the generic aggregate
 * `as_tuple` overload, so `hosq::as_tuple(elem)` selects this overload instead
 * of recursively decomposing Elem's implementation details.
 *
 * The overload is deleted because calling `as_tuple` on an Elem is a misuse of
 * the schema decomposition API.
 */
template <detail::ElemT T>
constexpr auto as_tuple(T&) = delete;
template <detail::ElemT T>
constexpr auto as_tuple(const T&) = delete;

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

// A field and a freshly allocated container slot must select the same
// context overload. Verify the terminal again for this concrete reader.
template <class Element, class Context>
HOSQ_ALWAYS_INLINE auto invoke_stored_decoder(Context& ctx) {
  using Decoder = typename Element::decoder_type;
  using Active =
      std::conditional_t<Element::template decoder_const_invokable<Context>, const Context, Context>;
  using Terminal = pipeline_terminal_t<decoder_analysis_t<Decoder, Active>>;
  static_assert(std::same_as<Terminal, void> || MatchResultT<Terminal>,
                "Decoder pipeline must have a terminal type of void or MatchResult "
                "for this Reader/Context");
  Active& active = ctx;
  return StoredDecoder<Decoder>::invoke(active);
}

template <class Pipe>
inline constexpr bool standard_encoder = false;

template <auto Step>
inline constexpr bool standard_encoder<Pipeline<Step>> =
    IsReadOnlySemanticEncodeStep<std::remove_cv_t<decltype(Step)>>::value || requires {
      requires std::same_as<typename decltype(Step)::variant_encoder,
                            std::remove_cv_t<decltype(Step)>>;
    };

template <class Pipe>
struct StoredEncoder {
  using generic = StoredEncoder;

  template <class T, class Context>
    requires(!require_fast_paths || !standard_encoder<Pipe>)
  static HOSQ_ALWAYS_INLINE auto invoke(const T& input, Context& ctx) {
    return Pipe::invoke(input, ctx);
  }
};

// The built-in single-step encoders borrow their input. Calling the step
// directly avoids copying a complete container into Pipeline::invoke.
template <auto Step>
  requires(use_fast_paths && standard_encoder<Pipeline<Step>>)
struct StoredEncoder<Pipeline<Step>> {
  template <class T, class Context>
  static HOSQ_ALWAYS_INLINE void invoke(const T& input, Context& ctx) {
    Step(input, ctx);
  }
};

template <class Pipeline, class Decoder, class T, class Context>
HOSQ_ALWAYS_INLINE auto invoke_stored_encoder(const T& input, Context& ctx) {
  using W = std::remove_cvref_t<decltype(ctx.writer())>;
  using Replacement = ext::EncodePipeline<W, Pipeline>;
  if constexpr (IdentityInput<T> && (use_fast_paths || !BuiltinEncoder<Replacement>) &&
                requires { Replacement::encode(input, ctx.writer()); })
    return Replacement::encode(input, ctx.writer());
  else if constexpr (IdentityInput<T> && standard_decoder<Decoder>)
    return StoredEncoder<Pipeline>::invoke(input, ctx);
  else
    // Custom fields can mutate their context; preserve the input snapshot.
    return Pipeline::invoke(input, ctx);
}

template <class Element, class Context>
auto invoke_required_decode(Element& element, Context& ctx) -> ErrorState {
  static_assert(std::same_as<decltype(element.decode(ctx)), void>,
                "matching pipelines require a variant candidate");
  auto& reader = ctx.reader();
  auto& state = ctx.reader_state();
  if (const auto error = reader_error(reader, state); error) return error;
  element.decode(ctx);
  return reader_error(reader, state);
}

}  // namespace hosq::detail

namespace hosq {

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::value() const -> const storage_type& {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::value() -> storage_type& {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::operator*() -> storage_type& {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::operator*() const -> const storage_type& {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> &&
           detail::PipelineObject<decltype(Encoder)>
           inline auto Elem<Decoder, Encoder>::operator->() -> storage_type* {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return &storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> &&
           detail::PipelineObject<decltype(Encoder)>
           inline auto Elem<Decoder, Encoder>::operator->() const -> const storage_type* {
  static_assert(!std::same_as<storage_type, detail::NoStorage>,
                "Elem without storage cannot be dereferenced");
  return &storage();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::storage() noexcept -> storage_type& {
  return this->stored();
}

template <auto Decoder, auto Encoder>
  requires detail::PipelineObject<decltype(Decoder)> && detail::PipelineObject<decltype(Encoder)>
inline auto Elem<Decoder, Encoder>::storage() const noexcept -> const storage_type& {
  return this->stored();
}

}  // namespace hosq
