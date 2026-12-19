#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "hosq/detail/conversion/decimal/real.hh"
#include "hosq/detail/conversion/escape_string.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/writer_base.hh"

namespace hosq::detail {

// Legacy JSON writers accept encoded bytes through WriteRequest. This fallback
// leaves encode::number/boolean/string_view and custom pipelines unchanged.
template <class W>
auto encode_json_scalar(W& writer, std::string_view value, bool string) -> bool {
  const auto buffer = writer.write(
      {value.size(), TokenType::Scalar,
       static_cast<std::uint8_t>(string ? JsonTokenContext::string : JsonTokenContext::literal)});
  if (::hosq::detail::writer_error(writer)) return false;
  if (!value.empty()) std::memcpy(buffer.data(), value.data(), value.size());
  return writer.commit(value.size());
}

// A formatted literal is backed by the conversion buffer or a string literal.
template <class W>
auto encode_json_literal(W& writer, std::string_view text) -> bool {
  if constexpr (requires { writer_traits_t<W>::write_literal(writer, text); })
    return writer_traits_t<W>::write_literal(writer, text);
  else
    return encode_json_scalar(writer, text, false);
}

template <class W, class V>
auto encode_json_number(W& writer, const V& value) -> bool {
  if constexpr (std::floating_point<V>) {
    if (!std::isfinite(value))
      return encode_error(writer, ErrorCode::unsupported_type, "JSON has no non-finite numbers");
    if (value < -std::numeric_limits<double>::max() || value > std::numeric_limits<double>::max())
      return encode_error(writer, ErrorCode::out_of_range, "floating value exceeds binary64 range");
    if constexpr (std::numeric_limits<V>::digits > std::numeric_limits<double>::digits)
      if (static_cast<V>(static_cast<double>(value)) != value)
        return encode_error(writer, ErrorCode::out_of_range,
                            "floating value is not representable as binary64");
  }
  // Leave room for the real-number suffix when to_chars emits an integer.
  std::array<char, 130> buffer{};
  const auto result = [&]() -> auto {
    // Common floating schemas decode JSON's numeric value as binary64.
    // Promote float before formatting to retain its exact value there.
    if constexpr (std::floating_point<V>)
      return ::hosq::detail::format_real(buffer.data(), buffer.data() + buffer.size() - 2,
                                         static_cast<double>(value));
    else
      return std::to_chars(buffer.data(), buffer.data() + buffer.size() - 2, value);
  }();
  if (result.ec != std::errc{})
    return encode_error(writer, ErrorCode::conversion_error, "cannot format number");
  return encode_json_literal(writer,
                             {buffer.data(), static_cast<std::size_t>(result.ptr - buffer.data())});
}

template <class W>
auto encode_json_string(W& writer, std::string_view text) -> bool {
  if (invalid_utf8_offset(text) != text.size())
    return encode_error(writer, ErrorCode::invalid_utf8, "string must be valid UTF-8");
  const auto escaped = escaped_string_body(text);
  return encode_json_scalar(writer, escaped, true);
}

// Only legacy writers without a native operation need token serialization.
template <class W, class T>
  requires(writer_traits_t<W>::format == Format::json)
auto write_token_scalar(W& writer, const T& value) -> bool {
  if constexpr (std::same_as<T, std::nullptr_t>)
    return encode_json_literal(writer, "null");
  else if constexpr (std::same_as<T, bool>)
    return encode_json_literal(writer, value ? "true" : "false");
  else if constexpr (std::same_as<T, std::string_view>)
    return encode_json_string(writer, value);
  else
    return encode_json_number(writer, value);
}

}  // namespace hosq::detail
