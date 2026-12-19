#pragma once

#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/compiler.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/match_result.hh"

namespace hosq::detail {

enum class PipelineVerificationMode : std::uint8_t {
  none,
  at_most_one_storage,
  no_storage,
};

/// Incomplete type; instantiating it triggers a "duplicate storage_type"
/// static_assert diagnostic.
template <class ExistingStorage, class Head, class Input>
struct DuplicateStorageType;

/// Incomplete type; instantiating it triggers an "unexpected storage_type in
/// encoder" static_assert diagnostic.
template <class Head, class Input>
struct UnexpectedStorageType;

/// Sentinel: no step in the pipeline has declared a `storage_type` yet.
struct NoStorage {};

/// Sentinel returned by callability probes when a step cannot be invoked with
/// the given arguments.
struct NotCallable {};

// Analysis and execution must select the same overload, including the
// cv/ref qualification of the action object. Input is either empty or a
// single already-adapted value. The context is always shared as an lvalue.
template <auto Fn, class Context, class... Input>
struct StepCall {
  static constexpr bool with_context =
      requires { Fn(std::declval<Input>()..., std::declval<Context&>()); };

  // Probe the expression without instantiating the function body. Analysis
  // contexts model the signature and need not implement storage operations.
  using result_type = typename decltype([]() -> auto {
    if constexpr (with_context)
      return std::type_identity<decltype(Fn(std::declval<Input>()..., std::declval<Context&>()))>{};
    else if constexpr (requires { Fn(std::declval<Input>()...); })
      return std::type_identity<decltype(Fn(std::declval<Input>()...))>{};
    else
      return std::type_identity<NotCallable>{};
  }())::type;

  HOSQ_ALWAYS_INLINE static constexpr auto invoke(Context& ctx, Input&&... input) -> result_type {
    static_assert(!std::same_as<result_type, NotCallable>,
                  "Pipeline step must accept its input with or without the context");
    if constexpr (with_context)
      return Fn(std::forward<Input>(input)..., ctx);
    else
      return Fn(std::forward<Input>(input)...);
  }
};

template <auto Fn, class Context, class In>
using step_call_t = std::conditional_t<std::same_as<In, void>, StepCall<Fn, Context>,
                                       StepCall<Fn, Context, std::remove_reference_t<In>>>;

/// Computes the active storage type after a pipeline step.
/// Adopts `Head::storage_type<Input>` when `HasStorage` is true; otherwise
/// forwards `Storage` unchanged.
template <class Head, class Input, class Storage, bool HasStorage>
struct NextStorage {
  using type = Storage;
};

template <class Head, class Input, class Storage>
struct NextStorage<Head, Input, Storage, true> {
  using type = typename Head::template storage_type<Input>;
};

template <class T>
struct PipelineAfter {
  using type = std::remove_cvref_t<T>;
};

template <class T>
struct PipelineAfter<::hosq::MatchResult<T>> {
  using type = typename ::hosq::MatchResult<T>::value_type;
};

template <class T>
using pipeline_after_t = typename PipelineAfter<std::remove_cvref_t<T>>::type;

template <PipelineVerificationMode Mode, class ProbeContext, class Input, class Storage,
          bool UsesMatch, auto FnHead, auto... FnTail>
constexpr auto analyze_pipeline_impl() {
  using Head = std::remove_cvref_t<decltype(FnHead)>;
  using Context = ProbeContext;
  using In = detail::step_input_t<Input, Head, Context>;

  constexpr bool has_storage = requires { typename Head::template storage_type<In>; };

  using NextStorage = typename detail::NextStorage<Head, In, Storage, has_storage>::type;

  if constexpr (Mode == PipelineVerificationMode::no_storage && has_storage) {
    static_assert(sizeof(detail::UnexpectedStorageType<Head, In>) == 0,
                  "Pipeline step must not define storage_type<Input>");
  }
  if constexpr (Mode == PipelineVerificationMode::at_most_one_storage &&
                (has_storage && !std::same_as<Storage, detail::NoStorage>)) {
    static_assert(sizeof(detail::DuplicateStorageType<Storage, Head, In>) == 0,
                  "Pipeline defines storage_type<Input> more than once");
  }

  using Result = typename step_call_t<FnHead, Context, In>::result_type;
  static_assert(!std::same_as<Result, NotCallable>,
                "Pipeline step must accept its input with or without the context");
  constexpr bool uses_match = UsesMatch || MatchResultT<std::remove_cvref_t<Result>>;
  using after_type = pipeline_after_t<Result>;

  if constexpr (sizeof...(FnTail) == 0) {
    using payload_type = detail::step_input_t<after_type, void, Context>;
    using terminal_type = std::conditional_t<uses_match, MatchResult<payload_type>, payload_type>;
    return std::make_tuple(true, std::type_identity<NextStorage>{},
                           std::type_identity<terminal_type>{});
  } else {
    return analyze_pipeline_impl<Mode, ProbeContext, after_type, NextStorage, uses_match,
                                 FnTail...>();
  }
}

template <PipelineVerificationMode V, class ProbeContext, class Start, class T>
struct PipelineAnalysis {
  static_assert(always_false<T>, "pipeline analysis requires hosq::Pipeline<...>");
};

template <PipelineVerificationMode Mode, class ProbeContext, class Start, auto... Fns>
struct PipelineAnalysis<Mode, ProbeContext, Start, Pipeline<Fns...>> {
  using type =
      decltype(analyze_pipeline_impl<Mode, ProbeContext, Start, NoStorage, false, Fns...>());
};

template <PipelineVerificationMode V, class ProbeContext, class Start, class T>
using pipeline_analysis_t =
    typename PipelineAnalysis<V, ProbeContext, Start, std::remove_cvref_t<T>>::type;

template <class Pipeline, class Context, class Input>
struct PipelineCallable {
  static_assert(always_false<Pipeline>, "callability probe requires hosq::Pipeline<...>");
};

template <class Context, class Input, auto FnHead, auto... FnTail>
consteval auto callable_with_context_impl() -> bool {
  using Head = std::remove_cvref_t<decltype(FnHead)>;
  using In = detail::step_input_t<Input, Head, Context>;

  using raw_return_type = typename step_call_t<FnHead, Context, In>::result_type;
  if constexpr (std::same_as<raw_return_type, detail::NotCallable>) {
    return false;
  } else if constexpr (sizeof...(FnTail) == 0) {
    return true;
  } else {
    using After = detail::pipeline_after_t<raw_return_type>;
    return callable_with_context_impl<Context, After, FnTail...>();
  }
}

template <auto... Fns, class Context, class Input>
struct PipelineCallable<hosq::Pipeline<Fns...>, Context, Input>
    : std::bool_constant<callable_with_context_impl<Context, Input, Fns...>()> {};

template <class Pipeline, class Context, class Input>
inline constexpr bool pipeline_callable_with_const_context_v =
    PipelineCallable<std::remove_cvref_t<Pipeline>, const Context, Input>::value;

template <class Pipeline, class Context, class Input>
inline constexpr bool pipeline_callable_with_mutable_context_v =
    PipelineCallable<std::remove_cvref_t<Pipeline>, Context, Input>::value;

template <class Analysis>
using pipeline_storage_t = typename std::tuple_element_t<1, Analysis>::type;

template <class Analysis>
using pipeline_terminal_t = typename std::tuple_element_t<2, Analysis>::type;

}  // namespace hosq::detail
