#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

#include "hosq/detail/compiler.hh"
#include "hosq/error.hh"
#include "hosq/token.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

namespace ext {

// Optional replacement for a complete encoder pipeline on stored input.
template <class W, class Pipeline>
struct EncodePipeline {};

}  // namespace ext

struct WriteRequest {
  std::size_t length;
  TokenType type;
  std::uint8_t context;
};

/// Built-in writers are not thread-safe. Synchronize shared access.
template <class T>
concept WriterConcept = requires(T t, const T ct, const WriteRequest& request, std::size_t written) {
  typename T::output_type;
  typename T::buffer_type;

  { t.write(request) } -> std::same_as<typename T::buffer_type>;
  { t.commit(written) } -> std::same_as<bool>;
  { t.error() } -> std::same_as<Error>;
  { ct.output() } -> std::same_as<typename T::output_type>;
};

namespace detail {

template <class W>
struct WriterErrorAccess {
  static auto get(W& writer) -> ErrorState;
};

template <class W>
HOSQ_ALWAYS_INLINE auto writer_error(W& writer) -> ErrorState;

template <class W>
void report_writer_error(W& writer, ErrorInfo error);

// Children report before their parents as encoding unwinds. Keep that order
// internally so adding a parent never shifts the rest of a deep path.
struct WriterErrorPath {
  ErrorPath reversed;

  [[nodiscard]] auto diagnostic(ErrorInfo info) const -> Error;
};

template <class K>
auto mapping_key_segment(const K& key, std::size_t ordinal) -> PathSegment;

template <class W, class Location>
HOSQ_COLD_NOINLINE auto encode_at_failed(W& writer, Location&& location) -> bool;

}  // namespace detail

/// Encode one child. A failed operation contributes its location as it
/// unwinds. Custom writers may opt in with append_error_parent(PathSegment).
template <class W, class Location, class Operation>
HOSQ_ALWAYS_INLINE auto encode_at(W& writer, Location location, Operation encode) -> bool;

namespace detail {

template <class W, class Location, class Key, class Value>
auto encode_mapping_member(W& writer, std::size_t ordinal, Location value_location, Key encode_key,
                           Value encode_value) -> bool;

}  // namespace detail

template <class W>
struct WriterTraits {
  static constexpr Format format = Format::unknown;
  static constexpr bool is_binary_format = false;
};

template <class W>
using writer_traits_t = WriterTraits<std::remove_cvref_t<W>>;

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <class W>
inline auto WriterErrorAccess<W>::get(W& writer) -> ErrorState {
  return {writer.error().code};
}

template <class W>
HOSQ_ALWAYS_INLINE auto writer_error(W& writer) -> ErrorState {
  return WriterErrorAccess<std::remove_cvref_t<W>>::get(writer);
}

template <class W>
void report_writer_error(W& writer, ErrorInfo error) {
  using Access = WriterErrorAccess<std::remove_cvref_t<W>>;
  if constexpr (requires { Access::report(writer, error); })
    Access::report(writer, error);
  else if constexpr (requires { writer.report_error(static_cast<hosq::Error>(error)); })
    writer.report_error(static_cast<hosq::Error>(error));
  else
    (void)writer.write({0, TokenType::Error, 0});
}

template <class W>
auto encode_error(W& writer, ErrorCode code, std::string_view why) -> bool {
  report_writer_error(writer, {code, writer.output().size(), why});
  return false;
}

inline auto WriterErrorPath::diagnostic(ErrorInfo info) const -> Error {
  return {.code = info.code,
          .offset = info.offset,
          .detail = info.detail,
          .path = ErrorPath(reversed.rbegin(), reversed.rend())};
}

template <class K>
auto mapping_key_segment(const K& key, std::size_t ordinal) -> PathSegment {
  // Inspect only known text storage. Invoking a user conversion again could
  // have side effects or expose a representation the key encoder withheld.
  if constexpr (std::same_as<K, std::string> || std::same_as<K, std::string_view>)
    return PathSegment::key(key, ordinal);
  else
    return PathSegment::key_at(ordinal);
}

template <class W>
auto unreported_write_failure(W& writer) -> ErrorInfo {
  std::size_t offset = 0;
  if constexpr (requires { writer.output().size(); }) offset = writer.output().size();
  return {.code = ErrorCode::write_failed,
          .offset = offset,
          .detail = "encoder returned false without reporting an error"};
}

template <class W>
HOSQ_COLD_NOINLINE auto dump_error(W& writer) -> Error {
  if (auto error = writer.error()) return error;
  return static_cast<Error>(unreported_write_failure(writer));
}

template <class W, class Location>
HOSQ_COLD_NOINLINE auto encode_at_failed(W& writer, Location&& location) -> bool {
  if (!detail::writer_error(writer))
    detail::report_writer_error(writer, unreported_write_failure(writer));
  if constexpr (requires { writer.append_error_parent(std::forward<Location>(location)()); })
    writer.append_error_parent(std::forward<Location>(location)());
  return false;
}

}  // namespace hosq::detail

namespace hosq {

template <class W, class Location, class Operation>
HOSQ_ALWAYS_INLINE auto encode_at(W& writer, Location location, Operation encode) -> bool {
  if (detail::writer_error(writer)) [[unlikely]]
    return false;
  const bool ok = encode();
  if (ok && !detail::writer_error(writer)) [[likely]]
    return true;
  return detail::encode_at_failed(writer, location);
}

}  // namespace hosq

namespace hosq::detail {

template <class W, class Location, class Key, class Value>
auto encode_mapping_member(W& writer, std::size_t ordinal, Location value_location, Key encode_key,
                           Value encode_value) -> bool {
  return encode_at(
             writer, [&]() -> auto { return PathSegment::key_at(ordinal); }, encode_key) &&
         encode_at(writer, value_location, encode_value);
}

}  // namespace hosq::detail
