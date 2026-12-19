#pragma once

#include <concepts>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/compiler.hh"
#include "hosq/detail/pipeline_analysis.hh"
#include "hosq/detail/type_traits.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

/**
 * @brief A compile-time pipeline of constexpr action objects applied
 * sequentially.
 *
 * Each step receives the output of the previous step as its input.
 * Steps may return a plain value, a `MatchResult`, or `void`.
 *
 * Plain values are forwarded directly to the next pipeline step.
 * Terminal plain values are preserved as the pipeline result.
 *
 * A `MatchResult` marks candidate control flow. A mismatch short-circuits;
 * a match forwards its payload to subsequent steps. The final result retains
 * `MatchResult<Payload>` or `MatchResult<void>` even after ordinary steps.
 * Plain bool values remain ordinary data and do not control matching.
 *
 * Pipelines do not propagate hard errors through return values.
 * Instead, pipeline steps may report hard errors through the decoding
 * context or reader state. Once a reader enters the error state,
 * subsequent operations are required to remain safe and non-throwing.
 *
 * This allows hot decoding paths to avoid per-step error branching while
 * still preserving rich error information at the top-level decoder API.
 *
 * Supported step signatures are matched left-to-right:
 *
 * - `Fn(input, ctx) -> void`
 * - `Fn(input, ctx) -> MatchResult`
 * - `Fn(input, ctx) -> Out`
 * - `Fn(input) -> void`
 * - `Fn(input) -> MatchResult`
 * - `Fn(input) -> Out`
 *
 * For pipelines without an explicit input value:
 *
 * - `Fn(ctx) -> void`
 * - `Fn(ctx) -> MatchResult`
 * - `Fn(ctx) -> Out`
 * - `Fn() -> void`
 * - `Fn() -> MatchResult`
 * - `Fn() -> Out`
 *
 * **Decoder role** (validated by `analyze_decoder()`):
 * exactly one step across the pipeline must declare `storage_type<Input>`.
 * That type becomes the decoder's storage type; it need not be the terminal
 * step.
 *
 * **Encoder role** (validated by `analyze_encoder()`):
 * no step may declare `storage_type<Input>`.
 *
 * @tparam Fns Pack of constexpr action objects forming the pipeline.
 */
template <auto... Fns>
  requires(sizeof...(Fns) > 0)
struct Pipeline {
  using additional_properties = decltype(std::tuple_cat(
      std::declval<detail::get_additional_property_t<std::remove_cvref_t<decltype(Fns)>>>()...));

  template <class Context, class Input>
  static consteval auto callable_with_const_context() -> bool;

  template <class Context, class Input>
  static consteval auto callable_with_mutable_context() -> bool;

  template <class Input, class Context>
  using info = detail::pipeline_analysis_t<detail::PipelineVerificationMode::none, Context, Input,
                                           Pipeline<Fns...>>;

  template <class Input, class Context>
  using final_output_type = detail::pipeline_terminal_t<info<Input, Context>>;

  /**
   * @brief Invokes this pipeline from an explicit input value.
   *
   * `Context` is deduced together with its cv-qualification (forwarding
   * reference), so this single overload serves both mutable and const
   * contexts: every internal use of `Context&` reference-collapses to
   * `C&` or `const C&` matching the caller's argument. The const/mutable
   * dispatch semantics are identical to having two separate overloads —
   * a step requiring a mutable context is simply not callable when the
   * caller passes a const context.
   *
   * Steps are matched left-to-right by their call signature. Context-aware
   * forms are tried before no-context forms. The return value of each step
   * flows as the input to the next step.
   *
   * Supported step signatures, tried in priority order:
   * - `Fn(input, ctx) -> void`
   * - `Fn(input, ctx) -> MatchResult`
   * - `Fn(input, ctx) -> Out`
   * - `Fn(input) -> void`
   * - `Fn(input) -> MatchResult`
   * - `Fn(input) -> Out`
   *
   * Plain return values are forwarded directly. If a step returns `void`,
   * the next step is invoked without an explicit input value. If a step
   * returns a mismatched `MatchResult`, the pipeline short-circuits with the
   * final result's match type. Otherwise its payload is unwrapped and forwarded.
   * Matching remains represented in the final `MatchResult<Payload/void>`.
   *
   * Pipeline invocation does not propagate hard errors through return values.
   * Steps that encounter hard errors should report them through the context
   * or reader state. The top-level decoder is responsible for checking that
   * error state after pipeline execution.
   *
   * @tparam Input Input value type for the first step.
   * @tparam Context Context type, deduced with cv-qualification.
   * @param input Input value consumed by the first step.
   * @param ctx Pipeline context (mutable or const).
   * @return The final plain value, or `MatchResult<Payload/void>` when any
   *         step performs candidate matching.
   */
  template <class Arg, class Context>
  [[nodiscard]]
  // Steps share the same context as an lvalue, including temporary contexts.
  // NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
  HOSQ_ALWAYS_INLINE static constexpr auto invoke(Arg input, Context&& ctx) {
    using First = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<decltype(Fns)...>>>;
    using Input = detail::step_input_t<Arg, First, Context>;
    constexpr auto run = []<auto FnHead, auto... FnTail>(Input input, Context& ctx)
                             HOSQ_ALWAYS_INLINE_ATTR -> decltype(auto) {
      // A terminal storage step may consume a known constructor directly.
      // A failed attempt falls through without moving or adapting input again.
      if constexpr (detail::use_fast_paths && sizeof...(FnTail) == 1) {
        using Last = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<decltype(FnTail)...>>>;
        if constexpr (requires {
                        {
                          Last::template try_construct<Last, FnHead>(input, ctx)
                        } -> std::same_as<bool>;
                      }) {
          if (Last::template try_construct<Last, FnHead>(input, ctx)) return;
        }
      }
      return invoke_next<FnTail...>(ctx, [&]() HOSQ_ALWAYS_INLINE_ATTR -> decltype(auto) {
        return detail::step_call_t<FnHead, Context, Input>::invoke(ctx, std::move(input));
      });
    };
    return run.template operator()<Fns...>(
        std::move(ext::InputView<Arg>::template get<First>(input, ctx)), ctx);
  }

  /**
   * @brief Invokes this pipeline without an explicit input value.
   *
   * Used when the first step takes no data input. As with the input-taking
   * overload, `Context` is deduced together with its cv-qualification, so
   * this single overload serves both mutable and const contexts.
   *
   * Steps are matched by their call signature; context-aware forms are tried
   * before no-argument forms. The return value of each step flows as the
   * input to the next step.
   *
   * Supported step signatures, tried in priority order:
   * - `Fn(ctx) -> void`
   * - `Fn(ctx) -> MatchResult`
   * - `Fn(ctx) -> Out`
   * - `Fn() -> void`
   * - `Fn() -> MatchResult`
   * - `Fn() -> Out`
   *
   * Plain return values are forwarded directly. If a step returns `void`,
   * the next step is invoked without an explicit input value. If a step
   * returns a mismatched `MatchResult`, the pipeline short-circuits with the
   * final result's match type. Otherwise its payload is unwrapped and forwarded.
   * Matching remains represented in the final `MatchResult<Payload/void>`.
   *
   * Pipeline invocation does not propagate hard errors through return values.
   * Steps that encounter hard errors should report them through the context
   * or reader state. The top-level decoder is responsible for checking that
   * error state after pipeline execution.
   *
   * @tparam Context Context type, deduced with cv-qualification.
   * @param ctx Pipeline context (mutable or const).
   * @return The final plain value, or `MatchResult<Payload/void>` when any
   *         step performs candidate matching.
   */
  template <class Context>
  [[nodiscard]]
  // Steps share the same context as an lvalue, including temporary contexts.
  // NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
  HOSQ_ALWAYS_INLINE static constexpr auto invoke(Context&& ctx) {
    return []<auto FnHead, auto... FnTail>(Context& ctx) HOSQ_ALWAYS_INLINE_ATTR -> decltype(auto) {
      return invoke_next<FnTail...>(ctx, [&]() HOSQ_ALWAYS_INLINE_ATTR -> decltype(auto) {
        return detail::StepCall<FnHead, Context>::invoke(ctx);
      });
    }.template operator()<Fns...>(ctx);
  }

 private:
  // Input adaptation and signature selection happen before this common
  // continuation. It carries no additional owned input value.
  template <auto... Tail, class Context, class F>
  HOSQ_ALWAYS_INLINE static constexpr auto invoke_next(Context& ctx, F&& fn) -> decltype(auto);

  template <class Return, class F>
  HOSQ_ALWAYS_INLINE static constexpr auto invoke_matched_tail(F&& fn) -> Return;
};

/// Convenience variable template that wraps a default-constructed `T` as a
/// single-step `Pipeline<T{}>`.
template <class T>
inline constexpr auto step = []() HOSQ_ALWAYS_INLINE_ATTR -> auto { return Pipeline<T{}>{}; }();

/// Concatenates two pipelines into a single `Pipeline` containing all steps of
/// `Lhs` followed by `Rhs`.
template <auto... Lhs, auto... Rhs>
constexpr auto operator|(Pipeline<Lhs...>, Pipeline<Rhs...>) {
  return Pipeline<Lhs..., Rhs...>{};
}

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <class T>
struct IsPipeline : std::false_type {};

template <auto... Fns>
struct IsPipeline<Pipeline<Fns...>> : std::true_type {};

template <class T>
concept PipelineObject = IsPipeline<std::remove_cvref_t<T>>::value;

}  // namespace hosq::detail

namespace hosq {

template <auto... Fns>
  requires(sizeof...(Fns) > 0)
template <class Context, class Input>
consteval auto Pipeline<Fns...>::callable_with_const_context() -> bool {
  return detail::pipeline_callable_with_const_context_v<Pipeline, Context, Input>;
}

template <auto... Fns>
  requires(sizeof...(Fns) > 0)
template <class Context, class Input>
consteval auto Pipeline<Fns...>::callable_with_mutable_context() -> bool {
  return detail::pipeline_callable_with_mutable_context_v<Pipeline, Context, Input>;
}

template <auto... Fns>
  requires(sizeof...(Fns) > 0)
template <auto... Tail, class Context, class F>
HOSQ_ALWAYS_INLINE constexpr auto Pipeline<Fns...>::invoke_next(Context& ctx, F&& fn)
    -> decltype(auto) {
  using Result = std::invoke_result_t<F>;
  if constexpr (sizeof...(Tail) == 0) {
    if constexpr (detail::MatchResultT<Result>) {
      using Payload = typename std::remove_cvref_t<Result>::value_type;
      if constexpr (std::same_as<Payload, void>) {
        return std::forward<F>(fn)();
      } else {
        using Ordinary = detail::step_input_t<Payload, void, Context>;
        using Return = MatchResult<Ordinary>;
        auto result = std::forward<F>(fn)();
        if (!result) return Return{std::nullopt};
        auto input = std::move(result).value();
        return Return{true, std::move(ext::InputView<Payload>::template get<void>(input, ctx))};
      }
    } else {
      return detail::invoke_terminal(ctx, std::forward<F>(fn));
    }
  } else if constexpr (std::same_as<Result, void>) {
    std::forward<F>(fn)();
    return Pipeline<Tail...>::invoke(ctx);
  } else if constexpr (detail::MatchResultT<Result>) {
    auto result = std::forward<F>(fn)();
    using Payload = typename std::remove_cvref_t<Result>::value_type;
    auto continue_match = [&]() HOSQ_ALWAYS_INLINE_ATTR -> decltype(auto) {
      if constexpr (std::same_as<Payload, void>)
        return Pipeline<Tail...>::invoke(ctx);
      else
        return Pipeline<Tail...>::invoke(std::move(result).value(), ctx);
    };
    using After = std::invoke_result_t<decltype(continue_match)>;
    using Return = MatchResult<detail::pipeline_after_t<After>>;
    if (!result) return Return{std::nullopt};
    return invoke_matched_tail<Return>(continue_match);
  } else {
    return Pipeline<Tail...>::invoke(std::forward<F>(fn)(), ctx);
  }
}

template <auto... Fns>
  requires(sizeof...(Fns) > 0)
template <class Return, class F>
HOSQ_ALWAYS_INLINE constexpr auto Pipeline<Fns...>::invoke_matched_tail(F&& fn) -> Return {
  using After = std::invoke_result_t<F>;
  if constexpr (detail::MatchResultT<After>)
    return std::forward<F>(fn)();
  else if constexpr (std::same_as<After, void>) {
    std::forward<F>(fn)();
    return Return{true};
  } else
    return Return{true, std::forward<F>(fn)()};
}

}  // namespace hosq
