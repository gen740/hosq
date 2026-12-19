#pragma once

#include <cstdint>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include "hosq/bytes_view.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/extended_value_types.hh"
#include "hosq/format/json/detail/token_output.hh"
#include "hosq/fwd.hh"
#include "hosq/map.hh"
#include "hosq/mapping_value.hh"
#include "hosq/string_literal.hh"
#include "hosq/value_types.hh"
#include "hosq/writer_base.hh"

namespace hosq::detail {

template <class W>
auto encode_token(W& writer, TokenType type) -> bool {
  (void)writer.write({0, type, 0});
  return ::hosq::detail::writer_error(writer).is_ok();
}

template <class T, class W>
HOSQ_ALWAYS_INLINE auto encode_native_value(const T& value, W& writer) -> bool {
  using V = std::remove_cvref_t<T>;
  if (::hosq::detail::writer_error(writer)) return false;
  if constexpr (::hosq::detail::is_specialization_v<V, std::optional>) {
    if (!value)
      return encode_error(writer, ErrorCode::invalid_object_state,
                          "empty optional is not an encoded value; use nullptr for null");
    return encode_native_value(*value, writer);
  } else if constexpr (::hosq::detail::is_specialization_v<V, std::variant>) {
    if (value.valueless_by_exception())
      return encode_error(writer, ErrorCode::invalid_object_state,
                          "valueless variant cannot be encoded");
    return std::visit([&](const auto& item) -> auto { return encode_native_value(item, writer); },
                      value);
  } else if constexpr (std::same_as<V, std::nullptr_t>) {
    if constexpr (requires { writer.write_null(); })
      return writer.write_null();
    else if constexpr (requires { ::hosq::detail::write_token_scalar(writer, value); })
      return ::hosq::detail::write_token_scalar(writer, value);
  } else if constexpr (std::same_as<V, bool>) {
    if constexpr (requires { writer.write_boolean(value); })
      return writer.write_boolean(value);
    else if constexpr (requires { ::hosq::detail::write_token_scalar(writer, value); })
      return ::hosq::detail::write_token_scalar(writer, value);
  } else if constexpr (is_extended_value<V>) {
    if constexpr (requires { writer.write_semantic(value); }) return writer.write_semantic(value);
    return encode_error(writer, ErrorCode::unsupported_type,
                        "this format has no codec for this semantic type");
  } else if constexpr (std::same_as<V, BytesValue>) {
    const BytesView bytes(::hosq::detail::byte_data(value.value.data()), value.value.size());
    if constexpr (requires { writer.write_binary(bytes, value.subtype); })
      return writer.write_binary(bytes, value.subtype);
    else if constexpr (requires { writer.write_binary(bytes); }) {
      if (value.subtype != 0)
        return encode_error(writer, ErrorCode::unsupported_type,
                            "writer cannot represent BSON binary subtype");
      return writer.write_binary(bytes);
    }
  } else if constexpr (std::integral<V> || std::floating_point<V>) {
    if constexpr (requires { writer.write_number(value); })
      return writer.write_number(value);
    else if constexpr (requires { ::hosq::detail::write_token_scalar(writer, value); })
      return ::hosq::detail::write_token_scalar(writer, value);
  } else if constexpr (std::convertible_to<const T&, std::string_view>) {
    if constexpr (std::is_pointer_v<V>)
      if (!value)
        return encode_error(writer, ErrorCode::invalid_object_state,
                            "null C string; use nullptr for a null value");
    const std::string_view text = value;
    if constexpr (requires { writer.write_string(text); })
      return writer.write_string(text);
    else if constexpr (requires { writer_traits_t<W>::write_string(writer, text); })
      return writer_traits_t<W>::write_string(writer, text);
    else if constexpr (requires { ::hosq::detail::write_token_scalar(writer, text); })
      return ::hosq::detail::write_token_scalar(writer, text);
  } else if constexpr (std::same_as<V, BytesView>) {
    if constexpr (requires { writer.write_binary(value); }) return writer.write_binary(value);
  } else if constexpr (IsMappingValue<V>::value) {
    if (!encode_token(writer, TokenType::ObjectBegin)) return false;
    std::size_t ordinal = 0;
    for (const auto& [key, item] : value.entries()) {
      if (!encode_mapping_member(
              writer, ordinal, [&]() -> auto { return mapping_key_segment(key, ordinal); },
              [&]() -> auto { return encode_native_value(key, writer); },
              [&]() -> auto { return encode_native_value(item, writer); }))
        return false;
      ++ordinal;
    }
    return encode_token(writer, TokenType::ObjectEnd);
  } else if constexpr (::hosq::detail::is_specialization_v<V, Map>) {
    if constexpr (std::ranges::sized_range<decltype(value.keys())> &&
                  std::ranges::sized_range<decltype(value.values())>) {
      if (std::ranges::size(value.keys()) != std::ranges::size(value.values()))
        return encode_error(writer, ErrorCode::size_mismatch, "map key/value lengths differ");
      if (!encode_token(writer, TokenType::ObjectBegin)) return false;
      auto key = std::ranges::begin(value.keys());
      auto item = std::ranges::begin(value.values());
      for (std::size_t ordinal = 0; key != std::ranges::end(value.keys());
           ++key, ++item, ++ordinal) {
        const auto& name = *key;
        if (!encode_mapping_member(
                writer, ordinal, [&]() -> auto { return mapping_key_segment(name, ordinal); },
                [&]() -> auto { return encode_native_value(name, writer); },
                [&]() -> auto { return encode_native_value(*item, writer); }))
          return false;
      }
      return encode_token(writer, TokenType::ObjectEnd);
    } else
      return encode_error(writer, ErrorCode::unsupported_type,
                          "map encoding requires range key/value storages");
  } else if constexpr (requires { hosq_encode_custom_value(value, writer); }) {
    return hosq_encode_custom_value(value, writer);
  } else if constexpr (ElemT<V> || ObjectSchemaT<V> || AsElemTupleT<V>) {
    return Encoder<W>::encode_to_writer(value, writer);
  } else if constexpr (std::ranges::input_range<const V>) {
    if (!encode_token(writer, TokenType::ArrayBegin)) return false;
    std::size_t index = 0;
    for (const auto& item : value) {
      if (!encode_at(
              writer, [&]() -> auto { return PathSegment::element(index); },
              [&]() -> auto { return encode_native_value(item, writer); }))
        return false;
      ++index;
    }
    return encode_token(writer, TokenType::ArrayEnd);
  }
  return encode_error(writer, ErrorCode::unsupported_type,
                      "no encoding for this value type or writer");
}

}  // namespace hosq::detail

namespace hosq::ext {

// Writer-specific value conversion is an optional extension, mirroring the
// reader's scalar conversion extensions without changing WriterConcept.
template <WriterConcept W>
struct EncodeValue {
  using native_adapter = EncodeValue;
  using native_encoder = EncodeValue;

  template <StringLiteral Name>
    requires requires(W& w) { writer_traits_t<W>::template write_key<Name>(w); }
  auto key(W& writer) const -> bool {
    return writer_traits_t<W>::template write_key<Name>(writer);
  }

  template <class T>
  auto operator()(const T& value, W& writer) const -> bool {
    return detail::encode_native_value(value, writer);
  }
};

}  // namespace hosq::ext
