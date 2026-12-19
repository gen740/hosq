#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/detail/compiler.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/detail/encode_fwd.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/native_encode.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/error.hh"
#include "hosq/mapping_value.hh"
#include "hosq/pipeline/decode.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/detail/typed_value.hh"
#include "hosq/pipeline/encode.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/writer_base.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::decode::detail {

template <hosq::detail::ElemT E>
struct SpanImpl;
template <hosq::detail::ElemT K, hosq::detail::ElemT V>
struct TypedMappingImpl;
template <hosq::detail::ElemT E>
struct TypedOptionalImpl;

}  // namespace hosq::decode::detail

namespace hosq::decode {

/// Value-returning strict container pipelines; append store::assign/once as
/// needed.
template <hosq::detail::ElemT E>
inline constexpr auto array = step<detail::SpanImpl<E>>;
/// Preserve every pair supplied by the reader, including equal decoded keys.
template <hosq::detail::ElemT K, hosq::detail::ElemT V>
inline constexpr auto mapping = step<detail::TypedMappingImpl<K, V>>;
template <hosq::detail::ElemT E>
inline constexpr auto optional = step<detail::TypedOptionalImpl<E>>;

}  // namespace hosq::decode

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <class T, class Context>
auto container_error(Context& ctx, ErrorCode code, std::string_view detail) -> T {
  ::hosq::detail::report_reader_error(
      ctx.reader(), ctx.reader_state(),
      ::hosq::detail::ErrorInfo{code, ctx.reader().current_token(ctx.reader_state()).offset,
                                detail});
  return T{};
}

}  // namespace hosq::detail

namespace hosq::decode::detail {

template <hosq::detail::ElemT E>
struct TypedArrayImpl {
  using storage_independent_step = TypedArrayImpl;
  using typed_producer = TypedArrayImpl;
  static_assert(hosq::detail::RequiredElemT<E>,
                "typed Array elements cannot be matching pipelines; use a "
                "variant candidate");

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> std::vector<typename E::storage_type> {
    using Item = typename E::storage_type;
    using Result = std::vector<Item>;
    using Reader = typename Context::reader_type;
    auto& reader = ctx.reader();
    auto& state = ctx.reader_state();
    Result result{};
    if (::hosq::detail::reader_error(reader, state)) return result;
    if (reader.current_token(state).type != TokenType::ArrayBegin)
      return hosq::detail::container_error<Result>(ctx, ErrorCode::type_mismatch,
                                                   "typed array expected array");
    if constexpr (::hosq::detail::use_fast_paths && requires {
                    ext::DecodeSemanticScalar<Reader>::template try_read_typed_array<E>(
                        reader, state, result);
                  }) {
      if (ext::DecodeSemanticScalar<Reader>::template try_read_typed_array<E>(reader, state, result))
        return result;
    }
    if constexpr (::hosq::detail::use_fast_paths && requires {
                    { ext::DecodeArraySizeHint<Reader, Item>{}(state) } -> std::same_as<std::size_t>;
                  }) {
      result.reserve(ext::DecodeArraySizeHint<Reader, Item>{}(state));
    }
    while (hosq::next_token<Expect::next_element_or_end>(reader, state)) {
      if (reader.current_token(state).type == TokenType::ArrayEnd) break;
      if constexpr (hosq::detail::use_fast_paths && !std::same_as<Item, bool>) {
        auto& slot = result.emplace_back();
        hosq::detail::decode_storage<E>(slot, reader, state);
        if (::hosq::detail::reader_error(reader, state)) {
          result.pop_back();
          break;
        }
      } else {
        auto item = hosq::detail::decode_container_element<E>(reader, state);
        if (::hosq::detail::reader_error(reader, state)) break;
        result.push_back(std::move(item));
      }
    }
    return result;
  }
};

template <hosq::detail::ElemT E>
struct SpanImpl {
  static_assert(hosq::detail::RequiredElemT<E>,
                "typed Array elements cannot be matching pipelines; use a "
                "variant candidate");
  using storage_independent_step = SpanImpl;
  using typed_producer = SpanImpl;
  using Result = std::span<const typename E::storage_type>;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> Result {
    auto* storage = ::hosq::detail::document_storage(ctx.reader_state());
    if (!storage)
      return hosq::detail::container_error<Result>(ctx, ErrorCode::invalid_state,
                                                   "Array requires Document storage");
    using Item = typename E::storage_type;
    using Reader = typename Context::reader_type;
    auto& state = ctx.reader_state();
    auto& reader = ctx.reader();
    // Readers bound the count before reserving a contiguous span. Large
    // reservations do not affect the growth rate of subsequent child arrays.
    if constexpr (::hosq::detail::use_fast_paths && std::is_trivially_destructible_v<Item> &&
                  std::is_default_constructible_v<Item> &&
                  (::hosq::detail::standard_decoder<typename E::decoder_type> ||
                   ::hosq::detail::document_text<typename E::decoder_type> ||
                   (std::is_trivially_copyable_v<Item> &&
                    requires {
                      requires ::hosq::detail::ObjectSchemaT<Item>;
                      requires std::same_as<
                          typename E::decoder_type,
                          std::remove_cvref_t<decltype(scan::object | decode::to<Item> |
                                                       store::assign)>>;
                    })) &&
                  requires { ext::DecodeArraySizeHint<Reader, Item>{}(state); }) {
      // A size hint can be capped or approximate. If it runs out, continue
      // without replaying any element or user-defined transformation.
      if (!::hosq::detail::reader_error(reader, state) &&
          reader.current_token(state).type == TokenType::ArrayBegin) {
        const auto n = ext::DecodeArraySizeHint<Reader, Item>{}(state);
        if (n && n <= (std::size_t{4} * 1024 * 1024) / sizeof(Item)) {
          auto* slots = storage->template slots<Item>(n);
          // Only built-in number and text pipelines can bypass element traversal.
          // A reader must consume the entire array or leave its cursor intact.
          using Input = ext::EntryInput<Reader>;
          if constexpr ((::hosq::detail::TypedNumScalarPipeInfo<typename E::decoder_type>::value ||
                         ::hosq::detail::document_text<typename E::decoder_type>) &&
                        requires {
                          {
                            Input::try_read_array(state, std::span(slots, n))
                          } -> std::same_as<bool>;
                        }) {
            std::uninitialized_default_construct_n(slots, n);
            if (Input::try_read_array(state, std::span(slots, n))) return {slots, n};
          }
          std::size_t used = 0;
          std::vector<Item> overflow;
          while (hosq::next_token<Expect::next_element_or_end>(reader, state)) {
            if (reader.current_token(state).type == TokenType::ArrayEnd) {
              if (overflow.empty()) return {slots, used};
              return storage->keep(std::move(overflow));
            }
            if (used < n) {
              auto* item = std::construct_at(slots + used++);
              hosq::detail::decode_storage<E>(*item, reader, state);
            } else {
              if (overflow.empty())
                overflow.assign(std::make_move_iterator(slots),
                                std::make_move_iterator(slots + used));
              overflow.push_back(hosq::detail::decode_container_element<E>(reader, state));
            }
            if (::hosq::detail::reader_error(reader, state)) return {};
          }
          return {};
        }
      }
    }
    auto values = TypedArrayImpl<E>{}(ctx);
    if (::hosq::detail::reader_error(ctx.reader(), ctx.reader_state())) return {};
    return storage->keep(std::move(values));
  }
};

template <hosq::detail::ElemT K, hosq::detail::ElemT V>
struct TypedMappingImpl {
  using storage_independent_step = TypedMappingImpl;
  using typed_producer = TypedMappingImpl;
  static_assert(hosq::detail::RequiredElemT<K> && hosq::detail::RequiredElemT<V>,
                "typed Mapping keys/values cannot be matching pipelines");
  using result_type = MappingValue<typename K::storage_type, typename V::storage_type>;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> result_type {
    auto& reader = ctx.reader();
    auto& state = ctx.reader_state();
    result_type result;
    if (::hosq::detail::reader_error(reader, state)) return result;
    if (reader.current_token(state).type != TokenType::ObjectBegin)
      return hosq::detail::container_error<result_type>(ctx, ErrorCode::type_mismatch,
                                                        "typed mapping expected object");
    if constexpr (::hosq::detail::use_fast_paths && requires {
                    ext::DecodeSemanticScalar<typename Context::reader_type>::
                        template try_read_typed_mapping<K, V>(reader, state, result);
                  }) {
      if (ext::DecodeSemanticScalar<typename Context::reader_type>::template try_read_typed_mapping<
              K, V>(reader, state, result))
        return result;
    }
    // Decode into a temporary until the store step commits it. A bound
    // empty destination can lend its vector without exposing partial pairs.
    if constexpr (::hosq::detail::use_fast_paths &&
                  ::hosq::detail::document_text<typename K::decoder_type> &&
                  ::hosq::detail::document_text<typename V::decoder_type>) {
      if constexpr (requires {
                      { ctx.value() } -> std::same_as<result_type&>;
                    })
        ::hosq::detail::MappingAccess::take_capacity(ctx.value(), result);
      using Input = ext::EntryInput<typename Context::reader_type>;
      if constexpr (requires { Input::mapping_size_hint(state); }) {
        const auto n = Input::mapping_size_hint(state);
        if (n) result.reserve(std::min<std::size_t>(n, 4096));
      }
      // The reader can validate the two built-in text pipelines together.
      // On a miss, replay from ObjectBegin for the usual error and offset.
      if constexpr (requires { Input::try_read_text_mapping(state, result); }) {
        if (Input::try_read_text_mapping(state, result)) return result;
        result.clear();
      }
    }
    while (hosq::next_token<Expect::next_member_or_end>(reader, state)) {
      if (reader.current_token(state).type == TokenType::ObjectEnd) break;
      auto key = hosq::detail::decode_container_element<K>(reader, state);
      if (::hosq::detail::reader_error(reader, state)) break;
      if (!hosq::next_token<Expect::member_value>(reader, state)) break;
      if constexpr (hosq::detail::use_fast_paths &&
                    hosq::detail::standard_decoder<typename V::decoder_type>) {
        auto& entry = result.emplace_back(std::piecewise_construct,
                                          std::forward_as_tuple(std::move(key)), std::tuple<>{});
        hosq::detail::decode_storage<V>(entry.second, reader, state);
        if (::hosq::detail::reader_error(reader, state)) {
          result.entries().pop_back();
          break;
        }
      } else {
        auto value = hosq::detail::decode_container_element<V>(reader, state);
        if (::hosq::detail::reader_error(reader, state)) break;
        result.emplace_back(std::move(key), std::move(value));
      }
    }
    return result;
  }
};

template <hosq::detail::ElemT E>
struct TypedOptionalImpl {
  using result_type = std::optional<typename TypedValueImpl<E>::result_type>;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> result_type {
    auto result = TypedValueImpl<E>{}(ctx);
    if (::hosq::detail::reader_error(ctx.reader(), ctx.reader_state())) return std::nullopt;
    return result;
  }
};

}  // namespace hosq::decode::detail

namespace hosq::encode::detail {

template <hosq::detail::ElemT E>
struct TypedArrayImpl {
  using element_type = E;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(const auto& value, Context& ctx) const -> void {
    auto& writer = ctx.writer();
    if (!hosq::detail::encode_token(writer, TokenType::ArrayBegin)) return;
    using Traits = writer_traits_t<std::remove_cvref_t<decltype(writer)>>;
    if constexpr (requires { Traits::reserve_elements(writer, value); })
      Traits::reserve_elements(writer, value);
    for (std::size_t i = 0; i < value.size(); ++i)
      if (!hosq::encode_at(
              writer, [&]() -> auto { return PathSegment::element(i); },
              [&]() -> auto { return hosq::detail::encode_container_element<E>(value[i], writer); }))
        return;
    (void)hosq::detail::encode_token(writer, TokenType::ArrayEnd);
  }
};

template <hosq::detail::ElemT K, hosq::detail::ElemT V>
struct TypedMappingImpl {
  using value_type = MappingValue<typename K::storage_type, typename V::storage_type>;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(const value_type& value, Context& ctx) const -> void {
    auto& writer = ctx.writer();
    using W = std::remove_cvref_t<decltype(writer)>;
    using Text = typename K::storage_type;
    if constexpr (::hosq::detail::use_fast_paths &&
                  (std::same_as<Text, std::string> || std::same_as<Text, std::string_view>) &&
                  std::same_as<Text, typename V::storage_type> &&
                  ::hosq::detail::NativeValueEncoder<W> &&
                  ::hosq::detail::DefaultValueElement<W, K> &&
                  ::hosq::detail::DefaultValueElement<W, V> &&
                  requires { writer_traits_t<W>::try_write_string_mapping(writer, value); }) {
      if (writer_traits_t<W>::try_write_string_mapping(writer, value)) return;
    }
    if (!hosq::detail::encode_token(writer, TokenType::ObjectBegin)) return;
    if constexpr (requires { writer_traits_t<W>::reserve_elements(writer, value); })
      writer_traits_t<W>::reserve_elements(writer, value);
    std::size_t ordinal = 0;
    if (!write_members(value, writer, ordinal)) return;
    (void)hosq::detail::encode_token(writer, TokenType::ObjectEnd);
  }

  template <class W>
  static auto write_members(const value_type& value, W& writer, std::size_t& i) -> bool {
    for (const auto& [key, item] : value) {
      if (!hosq::detail::encode_mapping_member(
              writer, i,
              [&]() -> auto {
                return hosq::detail::encoded_key_segment<K, std::remove_cvref_t<decltype(writer)>>(
                    key, i);
              },
              [&]() -> auto { return hosq::detail::encode_container_element<K>(key, writer); },
              [&]() -> auto { return hosq::detail::encode_container_element<V>(item, writer); }))
        return false;
      ++i;
    }
    return true;
  }
};

}  // namespace hosq::encode::detail
