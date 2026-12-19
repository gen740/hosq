#pragma once

#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "hosq/detail/native_encode.hh"
#include "hosq/detail/record_encode.hh"
#include "hosq/pipeline/encode.hh"

namespace hosq::json {

template <auto Config>
class Writer;

namespace compact_detail {

using hosq::detail::DefaultPipeline;
using hosq::detail::IdentityInput;
using hosq::detail::record_encode::CompactNumber;
using hosq::detail::record_encode::RecordNumbers;
using ValuePipeline = std::remove_cv_t<decltype(encode::value)>;

template <class W>
concept NativeAdapter =
    DefaultPipeline<W, ValuePipeline> && std::same_as<typename WriterTraits<W>::compact_writer, W> &&
    hosq::detail::NativeValueEncoder<W>;

template <class W, class Row>
consteval auto is_record() -> bool {
  return hosq::detail::record_encode::is_record<W, Row, NativeAdapter<W>>();
}

// Only exact, single-step standard pipelines specialize stored input.
template <class Step>
struct CompactEncodeStep {};

template <>
struct CompactEncodeStep<encode::detail::ValueImpl> {
  template <class T, NativeAdapter W>
    requires(std::same_as<T, std::string> || std::same_as<T, std::optional<std::string>>)
  static auto encode(const T& input, W& writer) -> void {
    (void)hosq::detail::encode_native_value(input, writer);
  }

  template <CompactNumber T, NativeAdapter W>
  static auto encode(const std::vector<T>& values, W& writer) -> void {
    WriterTraits<W>::write_numbers(writer, std::span<const T>(values));
  }

  template <class Row, NativeAdapter W>
    requires(is_record<W, Row>())
  static auto encode(const std::vector<Row>& rows, W& writer) -> void {
    // A member may itself own the output string. Snapshot before punctuation
    // changes that member, just as by-value pipeline invocation would.
    if (WriterTraits<W>::contains_output(writer, std::span<const Row>(rows)))
      (void)hosq::detail::encode_native_value(std::vector<Row>(rows), writer);
    else
      WriterTraits<W>::write_records(writer, std::span<const Row>(rows));
  }
};

template <class E>
  requires std::same_as<typename E::encoder_type, ValuePipeline> &&
           IdentityInput<typename E::storage_type>
struct CompactEncodeStep<encode::detail::TypedArrayImpl<E>> {
  template <class T, NativeAdapter W>
    requires std::same_as<T, std::vector<typename E::storage_type>> &&
             (CompactNumber<typename E::storage_type> || is_record<W, typename E::storage_type>())
  static auto encode(const T& values, W& writer) -> void {
    CompactEncodeStep<encode::detail::ValueImpl>::encode(values, writer);
  }
};

template <class E>
struct CompactEncodeStep<encode::detail::TypedOptionalImpl<E>> {
  template <class T, NativeAdapter W>
    requires std::same_as<T, std::optional<typename E::storage_type>> &&
             DefaultPipeline<W, typename E::encoder_type> &&
             IdentityInput<typename E::storage_type> &&
             requires(const typename E::storage_type& value, W& w) {
               ext::EncodePipeline<W, typename E::encoder_type>::encode(value, w);
             }
  static auto encode(const T& value, W& writer) -> void {
    if (value)
      ext::EncodePipeline<W, typename E::encoder_type>::encode(*value, writer);
    else
      (void)hosq::detail::encode_error(writer, ErrorCode::invalid_object_state,
                                       "empty optional is missing and has no value to encode");
  }
};

}  // namespace compact_detail
}  // namespace hosq::json

namespace hosq::ext {

template <auto Config, auto Step>
  requires(!json::Writer<Config>::options.pretty)
struct EncodePipeline<json::Writer<Config>, Pipeline<Step>>
    : json::compact_detail::CompactEncodeStep<std::remove_cv_t<decltype(Step)>> {
  using default_pipeline = EncodePipeline;
};

}  // namespace hosq::ext
