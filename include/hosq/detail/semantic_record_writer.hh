#pragma once

#include <span>
#include <string_view>
#include <tuple>
#include <utility>

#include "hosq/detail/record_encode.hh"
#include "hosq/detail/semantic_writer.hh"

namespace hosq::detail::semantic_record {

template <class S>
concept RecordStep = std::same_as<S, encode::detail::ValueImpl> || requires {
  typename S::element_type;
  requires std::same_as<S, encode::detail::TypedArrayImpl<typename S::element_type>>;
};

template <class S, class W, class Row>
consteval auto default_record_element() -> bool {
  if constexpr (std::same_as<S, encode::detail::ValueImpl>)
    return true;
  else {
    using E = typename S::element_type;
    return std::same_as<Row, typename E::storage_type> && DefaultValueElement<W, E>;
  }
}

// A bounded writer can stage ordinary object trees without exposing any
// prefix. Require the same native adapter and element steps at every level.
template <class W, class P>
struct TextSequence : std::false_type {};

template <class W, auto Step>
  requires RecordStep<std::remove_cvref_t<decltype(Step)>> &&
           requires { typename std::remove_cvref_t<decltype(Step)>::element_type; }
struct TextSequence<W, Pipeline<Step>>
    : std::bool_constant<
          default_record_element<std::remove_cvref_t<decltype(Step)>, W, std::string_view>()> {};

template <class W, class T, std::size_t Depth>
consteval auto can_stage_object() -> bool;

template <class W, class F, std::size_t Depth>
consteval auto can_stage_field() -> bool {
  if constexpr (!ConstKeyEntryT<F>) {
    return false;
  } else {
    using E = typename F::value_type;
    using P = typename E::encoder_type;
    using V = typename E::storage_type;
    constexpr bool sequence = std::same_as<V, std::span<const std::string_view>>;
    if constexpr (!IdentityInput<V> || !DefaultPipeline<W, P> || (!sequence && !ValuePipelineT<P>)) {
      return false;
    } else if constexpr (sequence) {
      return Depth > 1 && TextSequence<W, P>::value;
    } else if constexpr ((std::integral<V> && sizeof(V) <= 8) || std::same_as<V, std::string_view>) {
      return true;
    } else {
      return can_stage_object<W, V, Depth - 1>();
    }
  }
}

template <class W, class T, std::size_t Depth>
consteval auto can_stage_object() -> bool {
  if constexpr (Depth == 0 || !std::is_aggregate_v<T> || !std::is_standard_layout_v<T> ||
                !ObjectSchemaT<T> || !NativeValueEncoder<W>) {
    return false;
  } else {
    using Fields = decltype(as_tuple(std::declval<const T&>()));
    return []<class... F>(std::type_identity<std::tuple<F...>>) -> bool {
      return sizeof...(F) > 0 && sizeof...(F) <= 16 &&
             (can_stage_field<W, std::remove_cvref_t<F>, Depth>() && ...);
    }(std::type_identity<Fields>{});
  }
}

// Native record batches are allowed only for the default semantic adapter.
template <class W, auto Step, class Row>
concept NativeRows = (record_encode::is_record<W, Row, true>()) &&
                     (default_record_element<std::remove_cvref_t<decltype(Step)>, W, Row>()) &&
                     std::same_as<typename WriterTraits<W>::native_record_traits, WriterTraits<W>> &&
                     NativeValueEncoder<W>;

template <class W, auto Step>
struct EncodeStep : SemanticEncodeStep<W, Step> {
  using ::hosq::detail::SemanticEncodeStep<W, Step>::encode;

  template <class Row>
    requires NativeRows<W, Step, Row> &&
             std::same_as<typename WriterTraits<W>::native_record_views, WriterTraits<W>> &&
             (requires(W& writer, std::span<const Row> rows) { writer.write_records(rows); } ||
              requires(W& writer, std::span<const Row> rows) { writer.reserve_record_output(rows); })
  static void encode(const std::span<const Row>& rows, W& writer) {
    if constexpr (requires { writer.reserve_record_output(rows); }) {
      writer.reserve_record_output(rows);
      SemanticEncodeStep<W, Step>::encode(rows, writer);
    } else {
      if (writer.contains_record_output(rows)) [[unlikely]] {
        SemanticEncodeStep<W, Step>::encode(rows, writer);
        return;
      }
      writer.write_records(rows);
    }
  }

  template <class Row>
    requires NativeRows<W, Step, Row>
  static void encode(const std::vector<Row>& rows, W& writer) {
    const auto values = std::span<const Row>(rows);
    if constexpr (requires { writer.reserve_record_output(values); }) {
      writer.reserve_record_output(values);
      // Reserving alone must not replace the format's ordinary encoding.
      SemanticEncodeStep<W, Step>::encode(rows, writer);
    } else {
      // Take the snapshot before array punctuation can change the source,
      // even on standard libraries without the bounded batch writer.
      if (writer.contains_record_output(values))
        (void)::hosq::detail::encode_native_value(std::vector<Row>(rows), writer);
      else if constexpr (requires { writer.write_records(values); })
        writer.write_records(values);
      else
        SemanticEncodeStep<W, Step>::encode(rows, writer);
    }
  }
};

}  // namespace hosq::detail::semantic_record
