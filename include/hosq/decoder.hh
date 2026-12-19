#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/context.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/error_path.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/element.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/meta_match.hh"
#include "hosq/pipeline/decode.hh"
#include "hosq/pipeline/detail/typed_value.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/reader_base.hh"
#include "hosq/string_literal.hh"
#include "hosq/token.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

struct DecodeOptions {
  // Locate the error in the input with a separate Reader traversal. Successful
  // decoding never collects a path; disabling this skips the diagnostic pass.
  // Readers declaring zero_allocation_reader never build an owning path.
  bool error_path = true;
};

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

class DocumentStorage;

// Small member handlers benefit from forced inlining. Readers with large
// container decoders can leave this decision to the compiler.
template <class R>
inline constexpr bool inline_member_handler = []() -> bool {
  if constexpr (requires { reader_traits_t<R>::inline_member_handler; })
    return reader_traits_t<R>::inline_member_handler;
  return true;
}();

template <class R>
class Decoder {
  static_assert(ReaderConcept<R>, "Decoder requires a ReaderConcept");
};

template <ReaderConcept R>
class Decoder<R> {
 public:
  Decoder(const Decoder&) = delete;
  Decoder(Decoder&&) = delete;
  auto operator=(const Decoder&) -> Decoder& = delete;
  auto operator=(Decoder&&) -> Decoder& = delete;
  Decoder() = default;

  // Document supplies storage for the entire decode, including retries.
  explicit Decoder(detail::DocumentStorage& storage) : storage_(&storage) {}

  ~Decoder() = default;

  using reader_type = R;
  using input_type = typename reader_type::input_type;
  using reader_state_type = typename reader_type::state_type;

  template <class T>
    requires detail::RequiredDecoderAcceptableT<T>
  [[nodiscard]]
  auto decode(T& t, input_type input, DecodeOptions options = {}) -> Error;

  /// Decode one complete document, including validation of the input suffix.
  /// decode() retains its legacy contract for cursor-observing pipelines.
  template <class T>
    requires detail::RequiredDecoderAcceptableT<T>
  [[nodiscard]]
  auto decode_document(T& t, input_type input, DecodeOptions options = {}) -> Error;

  template <detail::ElemT T, TryPhase Phase = TryPhase::normal>
  [[nodiscard]]
  static auto make_decode_context(T& t, R& reader, reader_state_type& state,
                                  detail::WriteFlag flag = {}) {
    return DecodeContext<typename T::storage_type, R, Phase>{t.storage(), reader, state, flag};
  }

  template <class T>
    requires detail::RequiredDecoderAcceptableT<T>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_nested(T& t, reader_type& reader,
                                               reader_state_type& reader_state,
                                               DecodeOptions options = {}) -> Error;

 private:
  using EntryInput = detail::ActiveEntryInput<R>;

  void bind_storage();

  template <class T>
  void prepare_cursor(input_type& input);

  auto finish_document(DecodeOptions options) -> Error;

  template <class T>
  auto decode_prepared(T& t, DecodeOptions options) -> Error;

  template <class>
  friend class Decoder;
  template <class T>
    requires ::hosq::detail::DecoderAcceptableT<T>
  friend struct decode::detail::ToImpl;

  // Nested pipelines use the ordinary traversal. Only the public decoding
  // boundary diagnoses a failure, after all user processing has stopped.
  template <class T>
    requires detail::RequiredDecoderAcceptableT<T>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_value(T& t, reader_type& reader,
                                              reader_state_type& reader_state) -> detail::ErrorState;

  static auto with_error_path(Error error, reader_type& reader, reader_state_type& state,
                              DecodeOptions options) -> Error;

  template <detail::ElemT T>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_impl(T& t, reader_type& reader,
                                             reader_state_type& reader_state) -> detail::ErrorState;

  template <detail::AsElemTupleT T>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_impl(T& t, reader_type& reader,
                                             reader_state_type& reader_state) -> detail::ErrorState;

  template <detail::EntryT T, class ReaderT, class StateT>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto read_entry_key(T& t, ReaderT& reader, StateT& reader_state) -> bool;

  template <bool ColdFallback = false, detail::EntryT T, class ReaderT, class StateT>
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_entry(T& t, ReaderT& reader, StateT& reader_state) -> bool;

  template <detail::AsEntryTupleT T>
    requires(!detail::AsNamedEntryTupleT<T>)
  [[nodiscard]]
  static HOSQ_ALWAYS_INLINE auto decode_impl(T& t, reader_type& reader,
                                             reader_state_type& reader_state) -> detail::ErrorState;

  template <StringLiteral Key>
  static constexpr auto missing_key_message = []() -> auto {
    constexpr std::string_view text = "missing required object member: ";
    std::array<char, text.size() + Key.size()> result{};
    auto pos = std::copy(text.begin(), text.end(), result.begin());
    (void)std::copy(Key.value.begin(), Key.value.end() - 1, pos);
    return result;
  }();

  template <class Tuple, std::size_t N, std::size_t... I>
  static auto check_required_members(const detail::MemberBits<N>& seen, reader_type& reader,
                                     reader_state_type& state, std::index_sequence<I...>)
      -> detail::ErrorState;

  template <std::size_t N>
  struct NamedMemberState {
    std::reference_wrapper<reader_type> reader;
    std::reference_wrapper<reader_state_type> cursor;
    std::reference_wrapper<detail::MemberBits<N>> seen;
  };

  // Keep the callback's type independent of the other fields in the object.
  template <class Field, std::size_t I, std::size_t N>
  struct NamedMemberHandler {
    std::reference_wrapper<Field> field;
    std::reference_wrapper<NamedMemberState<N>> state;

    auto operator()() const -> void
      requires(!inline_member_handler<R>);

    HOSQ_ALWAYS_INLINE auto operator()() const -> void
      requires(inline_member_handler<R>);

   private:
    HOSQ_ALWAYS_INLINE void decode_member() const;
  };

  template <detail::CollectedEntryT F>
  static auto collect_member(F& field, std::string_view key, bool first, reader_type& reader,
                             reader_state_type& state) -> bool {
    if (!hosq::next_token<Expect::member_value>(reader, state)) return false;
    auto item = detail::decode_container_element<typename F::collected_item>(reader, state);
    if (detail::reader_error(reader, state)) return false;
    // Commit only after the value pipeline succeeds.
    if constexpr (detail::IsOmitAbsentField<F>::value) {
      auto& items = *field;
      if (first || !items) items.emplace();
      items->emplace_back(key, std::move(item));
    } else {
      if (first) field->clear();
      field->emplace_back(key, std::move(item));
    }
    return true;
  }

  struct NamedKeyScan {
    DecodeContext<void, R> context;

    auto operator()() const -> std::string_view;
  };

  template <std::size_t I, class Field, std::size_t N, std::size_t... A>
  static auto handlers_for_field_and_aliases(Field& field, NamedMemberState<N>& state,
                                             std::index_sequence<A...>) {
    constexpr auto& aliases = detail::FieldAliases<Field>::literals;
    const NamedMemberHandler<Field, I, N> handler{field, state};
    if constexpr (detail::PatternEntryT<Field>)
      return std::tuple{};
    else
      return std::tuple{meta::make_handler<Field::key_literal>(handler),
                        meta::make_handler<std::get<A>(aliases)>(handler)...};
  }

  template <class Tuple, std::size_t... I>
  [[gnu::noinline]] static auto read_members_with_token_reader(
      Tuple& fields, reader_type& reader, reader_state_type& state,
      detail::MemberBits<sizeof...(I)>& seen, std::index_sequence<I...> index) -> detail::ErrorState;

  template <class Fields>
  static HOSQ_ALWAYS_INLINE auto read_remaining_members(Fields& fields, reader_type& reader,
                                                        reader_state_type& state, std::size_t prefix)
      -> detail::ErrorState;

  template <class Fields>
  [[gnu::noinline]] static auto resume_unordered_members(Fields& fields, reader_type& reader,
                                                         reader_state_type& state,
                                                         std::size_t prefix) -> detail::ErrorState;

  template <detail::AsNamedEntryTupleT T>
  [[nodiscard]] static HOSQ_ALWAYS_INLINE auto decode_impl(T& object, reader_type& reader,
                                                           reader_state_type& state)
      -> detail::ErrorState;

  detail::DocumentStorage* storage_{};
  reader_type reader_{};
  reader_state_type reader_state_{};
};

/// Cursor-level operations for pipelines and backend tests.
template <ReaderConcept R, class T>
  requires detail::RequiredDecoderAcceptableT<T>
[[nodiscard]]
auto decode_into(T& t, typename R::input_type input, DecodeOptions options = {}) -> Error;

/// Strict document convenience wrapper. Unlike decode_into, also requires the
/// reader to reach End after decoding the root value.
template <ReaderConcept R, class T>
  requires detail::RequiredDecoderAcceptableT<T>
[[nodiscard]]
auto parse_value(T& t, typename R::input_type input, DecodeOptions options = {}) -> Error;

template <ReaderConcept R>
template <class T>
  requires detail::RequiredDecoderAcceptableT<T>
auto Decoder<R>::decode(T& t, input_type input, DecodeOptions options) -> Error {
  reader_.reset(reader_state_, input);
  return decode_prepared(t, options);
}

template <ReaderConcept R>
template <class T>
  requires detail::RequiredDecoderAcceptableT<T>
auto Decoder<R>::decode_document(T& t, input_type input, DecodeOptions options) -> Error {
  bind_storage();
  // A successful whole-document specialization also owns suffix validation.
  if constexpr (requires {
                  {
                    EntryInput{}.try_decode_document(reader_, reader_state_, input, t)
                  } -> std::same_as<bool>;
                }) {
    if (EntryInput{}.try_decode_document(reader_, reader_state_, input, t)) return Error::ok();
  }
  prepare_cursor<T>(input);
  if (auto error = decode_prepared(t, options)) return error;
  return finish_document(options);
}

template <ReaderConcept R>
inline void Decoder<R>::bind_storage() {
  if constexpr (requires { reader_state_.document_storage = storage_; })
    reader_state_.document_storage = storage_;
}

template <ReaderConcept R>
template <class T>
void Decoder<R>::prepare_cursor(input_type& input) {
  // A reader may recognize the shape but leave the actual steps to the
  // ordinary pipeline. A declined attempt must start again at the beginning.
  if constexpr (requires {
                  {
                    EntryInput{}.template prepare_document<T>(reader_, reader_state_, input)
                  } -> std::same_as<bool>;
                }) {
    if (EntryInput{}.template prepare_document<T>(reader_, reader_state_, input)) return;
  }
  reader_.reset(reader_state_, input);
}

template <ReaderConcept R>
inline auto Decoder<R>::finish_document(DecodeOptions options) -> Error {
  // Nested decoding stops on the decoded value's last token.
  if (!hosq::next_token<Expect::document_end>(reader_, reader_state_))
    return with_error_path(reader_.error(reader_state_), reader_, reader_state_, options);
  const auto& token = reader_.current_token(reader_state_);
  if (token.type != TokenType::End)
    return Error{ErrorCode::trailing_data, token.offset,
                 "expected end of document after decoded value"};
  return reader_.error(reader_state_);
}

template <ReaderConcept R>
template <class T>
  requires detail::RequiredDecoderAcceptableT<T>
HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_nested(T& t, reader_type& reader,
                                                  reader_state_type& reader_state,
                                                  DecodeOptions options) -> Error {
  if (detail::reader_error(reader, reader_state)) return reader.error(reader_state);
  if (decode_value(t, reader, reader_state)) [[unlikely]]
    return with_error_path(reader.error(reader_state), reader, reader_state, options);
  return Error::ok();
}

template <ReaderConcept R>
template <class T>
auto Decoder<R>::decode_prepared(T& t, DecodeOptions options) -> Error {
  // Both reset and a custom cursor can replace the reader state.
  bind_storage();
  if (detail::reader_error(reader_, reader_state_)) return reader_.error(reader_state_);
  if (!hosq::next_token<ReadPosition::value>(reader_, reader_state_)) [[unlikely]] {
    return with_error_path(reader_.error(reader_state_), reader_, reader_state_, options);
  }
  return decode_nested(t, reader_, reader_state_, options);
}

template <ReaderConcept R>
template <class T>
  requires detail::RequiredDecoderAcceptableT<T>
HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_value(T& t, reader_type& reader,
                                                 reader_state_type& reader_state)
    -> detail::ErrorState {
  if (const auto error = detail::reader_error(reader, reader_state); error) return error;
  if constexpr (requires { requires ext::ReaderDispatch<R>::template use_single_reader<T>; }) {
    return decode_impl(t, reader, reader_state);
  } else {
    return ext::ReaderDispatch<R>{}(
        reader, reader_state, [&](auto* active) HOSQ_ALWAYS_INLINE_ATTR -> auto {
          using Active = std::remove_pointer_t<decltype(active)>;
          if constexpr (std::same_as<Active, R>) {
            return decode_impl(t, *active, reader_state);
          } else {
            return Decoder<Active>::decode_value(t, *active, reader_state);
          }
        });
  }
}

template <ReaderConcept R>
inline auto Decoder<R>::with_error_path(Error error, reader_type& reader, reader_state_type& state,
                                        DecodeOptions options) -> Error {
  constexpr bool builds_path = []() -> auto {
    if constexpr (requires { typename std::bool_constant<R::zero_allocation_reader>; })
      return !R::zero_allocation_reader;
    else
      return true;
  }();
  if constexpr (builds_path && std::default_initializable<R> &&
                std::constructible_from<input_type, std::string_view>) {
    if (error && options.error_path && error.path.empty())
      error.path = detail::locate_error_path<R>(input_type{reader.input(state).as_string_view()},
                                                error.offset);
  }
  return error;
}

template <ReaderConcept R>
template <detail::ElemT T>

HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_impl(T& t, reader_type& reader,
                                                reader_state_type& reader_state)
    -> detail::ErrorState {
  auto ctx = make_decode_context(t, reader, reader_state);
  return detail::invoke_required_decode(t, ctx);
}

template <ReaderConcept R>
template <detail::AsElemTupleT T>

HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_impl(T& t, reader_type& reader,
                                                reader_state_type& reader_state)
    -> detail::ErrorState {
  if (reader.current_token(reader_state).type != TokenType::ArrayBegin) [[unlikely]] {
    return detail::fail_reader(reader, reader_state,
                               detail::ErrorInfo{
                                   .code = ErrorCode::type_mismatch,
                                   .offset = reader.current_token(reader_state).offset,
                                   .detail = "expected array while decoding tuple",
                               });
  }
  std::apply(
      [&](auto&... elem) HOSQ_ALWAYS_INLINE_ATTR -> void {
        ([&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
          if (!hosq::next_token<Expect::next_element_or_end>(reader, reader_state)) [[unlikely]] {
            return false;
          }
          auto ctx = make_decode_context(elem, reader, reader_state);
          (void)detail::invoke_required_decode(elem, ctx);
          // If decode puts the reader into an error state, subsequent
          // next_token() is a noop and the error is reported below.
          return true;
        }() && ...);
      },
      detail::as_tuple(t));
  if (!hosq::next_token<Expect::next_element_or_end>(reader, reader_state)) [[unlikely]] {
    return detail::reader_error(reader, reader_state);
  }
  const auto& tok = reader.current_token(reader_state);
  if (tok.type != TokenType::ArrayEnd) [[unlikely]] {
    return detail::fail_reader(reader, reader_state,
                               detail::ErrorInfo{
                                   .code = ErrorCode::size_mismatch,
                                   .offset = tok.offset,
                                   .detail = "tuple has fewer elements than input array",
                               });
  }
  return detail::ErrorState::ok();
}

template <ReaderConcept R>
template <detail::EntryT T, class ReaderT, class StateT>

HOSQ_ALWAYS_INLINE auto Decoder<R>::read_entry_key(T& t, ReaderT& reader, StateT& reader_state)
    -> bool {
  if (!hosq::next_token<Expect::next_member_or_end>(reader, reader_state)) [[unlikely]] {
    return false;
  }
  if constexpr (detail::ConstKeyEntryT<T>) {
    const DecodeContext<void, ReaderT> key_ctx{reader, reader_state};
    auto scan_key = [&]() -> std::string_view {
      return (scan::scalar | decode::string_view).invoke(key_ctx);
    };
    auto handlers = []() -> auto {
      if constexpr (detail::has_field_aliases_v<T>) {
        using RawT = std::remove_cvref_t<T>;
        constexpr auto& aliases = detail::FieldAliases<RawT>::literals;
        return [&]<std::size_t... A>(std::index_sequence<A...>) -> auto {
          return std::tuple{meta::make_handler<T::key_literal>([]() -> auto {}),
                            meta::make_handler<std::get<A>(aliases)>([]() -> auto {})...};
        }(std::make_index_sequence<detail::FieldAliases<RawT>::count>{});
      } else {
        return std::tuple{meta::make_handler<T::key_literal>([]() -> auto {})};
      }
    }();
    bool matched{};
    if constexpr (requires {
                    reader.match_const_key(reader_state, handlers, scan_key, std::false_type{});
                  }) {
      matched = reader.match_const_key(reader_state, handlers, scan_key, std::false_type{});
    } else {
      matched = meta::match(scan_key(), handlers);
    }
    if (!matched) {
      if (detail::reader_error(reader, reader_state).is_ok()) {
        detail::report_reader_error(
            reader, reader_state,
            detail::ErrorInfo{.code = ErrorCode::unknown_member,
                              .offset = reader.current_token(reader_state).offset,
                              .detail = "expected declared constant key"});
      }
      return false;
    }
    if (!hosq::next_token<ReadPosition::member_value>(reader, reader_state)) [[unlikely]]
      return false;
  } else {
    auto key_ctx =
        make_decode_context(::hosq::detail::EntryAccess::key_elem(t), reader, reader_state);
    if (detail::invoke_required_decode(::hosq::detail::EntryAccess::key_elem(t), key_ctx))
      return false;
    // A positional object can mix pattern fields with arbitrary Entry keys.
    if constexpr (detail::PatternEntryT<T>) {
      if (!detail::FieldAliases<std::remove_cvref_t<T>>::matches(hosq::key(t))) {
        detail::report_reader_error(
            reader, reader_state,
            detail::ErrorInfo{.code = ErrorCode::unknown_member,
                              .offset = reader.current_token(reader_state).offset,
                              .detail = "key does not match field pattern"});
        return false;
      }
    }
    if (!hosq::next_token<Expect::member_value>(reader, reader_state)) [[unlikely]]
      return false;
  }
  return true;
}

template <ReaderConcept R>
template <bool ColdFallback, detail::EntryT T, class ReaderT, class StateT>

HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_entry(T& t, ReaderT& reader, StateT& reader_state)
    -> bool {
  if constexpr (!ColdFallback && detail::ConstKeyEntryT<T> && !detail::has_field_aliases_v<T> &&
                requires {
                  detail::ActiveEntryInput<ReaderT>{}.template decode<T::key_literal>(
                      ::hosq::detail::EntryAccess::value_elem(t), reader, reader_state);
                }) {
    if (detail::ActiveEntryInput<ReaderT>{}.template decode<T::key_literal>(
            ::hosq::detail::EntryAccess::value_elem(t), reader, reader_state))
      return true;
  }
  bool ready = false;
  if constexpr (!ColdFallback && detail::ConstKeyEntryT<T> && !detail::has_field_aliases_v<T>) {
    if constexpr (::hosq::detail::use_fast_paths && requires {
                    reader.template try_read_const_member<T::key_literal>(reader_state);
                  }) {
      ready = reader.template try_read_const_member<T::key_literal>(reader_state);
    }
  }
  if (!ready && !read_entry_key(t, reader, reader_state)) return false;
  auto value_ctx =
      make_decode_context(::hosq::detail::EntryAccess::value_elem(t), reader, reader_state);
  (void)detail::invoke_required_decode(::hosq::detail::EntryAccess::value_elem(t), value_ctx);
  return true;
}

template <ReaderConcept R>
template <detail::AsEntryTupleT T>
  requires(!detail::AsNamedEntryTupleT<T>)

HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_impl(T& t, reader_type& reader,
                                                reader_state_type& reader_state)
    -> detail::ErrorState {
  if (reader.current_token(reader_state).type != TokenType::ObjectBegin) [[unlikely]] {
    return detail::fail_reader(reader, reader_state,
                               detail::ErrorInfo{
                                   .code = ErrorCode::type_mismatch,
                                   .offset = reader.current_token(reader_state).offset,
                                   .detail = "expected object while decoding entry tuple",
                               });
  }
  auto tuple = detail::as_tuple(t);
  auto fallback = [&](auto& entry) -> bool {
    return decode_entry<true>(entry, reader, reader_state);
  };
  if constexpr (!detail::tuple_has_aliases_v<decltype(tuple)> && requires {
                  detail::ActiveEntryInput<reader_type>{}.decode_ordered_entries(
                      tuple, reader, reader_state, fallback);
                }) {
    if (detail::ActiveEntryInput<reader_type>{}.decode_ordered_entries(tuple, reader, reader_state,
                                                                       fallback)) [[likely]] {
      return detail::ErrorState::ok();
    }
  } else {
    [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> void {
      // The && fold evaluates entries left-to-right and stops at the first
      // failed decode. If decode puts the reader into an error state,
      // subsequent next_token() is a noop and the error is reported below.
      (void)(decode_entry(std::get<I>(tuple), reader, reader_state) && ...);
    }(std::make_index_sequence<std::tuple_size_v<std::remove_cvref_t<decltype(tuple)>>>{});
  }
  if (!hosq::next_token<Expect::next_member_or_end>(reader, reader_state)) [[unlikely]] {
    return detail::reader_error(reader, reader_state);
  }
  if (reader.current_token(reader_state).type != TokenType::ObjectEnd) [[unlikely]] {
    return detail::fail_reader(reader, reader_state,
                               detail::ErrorInfo{
                                   .code = ErrorCode::size_mismatch,
                                   .offset = reader.current_token(reader_state).offset,
                                   .detail = "entry tuple has fewer members than input object",
                               });
  }
  return detail::ErrorState::ok();
}

template <ReaderConcept R>
template <class Tuple, std::size_t N, std::size_t... I>
auto Decoder<R>::check_required_members(const detail::MemberBits<N>& seen, reader_type& reader,
                                        reader_state_type& state, std::index_sequence<I...>)
    -> detail::ErrorState {
  std::string_view missing;
  auto present = [&]<std::size_t J>() -> auto {
    using Field = std::remove_cvref_t<std::tuple_element_t<J, Tuple>>;
    if constexpr (detail::IsOptionalField<Field>::value) return true;
    if (seen[J]) return true;
    if constexpr (detail::PatternEntryT<Field>)
      missing = "no key matched required field pattern";
    else {
      constexpr auto& message = missing_key_message<Field::key_literal>;
      missing = {message.data(), message.size()};
    }
    return false;
  };
  const bool all = (present.template operator()<I>() && ...);
  if (all) return detail::ErrorState::ok();
  return detail::fail_reader(reader, state,
                             detail::ErrorInfo{.code = ErrorCode::missing_required,
                                               .offset = reader.current_token(state).offset,
                                               .detail = missing});
}

template <ReaderConcept R>
template <class Field, std::size_t I, std::size_t N>
inline auto Decoder<R>::NamedMemberHandler<Field, I, N>::operator()() const -> void
  requires(!inline_member_handler<R>)
{
  decode_member();
}

template <ReaderConcept R>
template <class Field, std::size_t I, std::size_t N>
HOSQ_ALWAYS_INLINE auto Decoder<R>::NamedMemberHandler<Field, I, N>::operator()() const -> void
  requires(inline_member_handler<R>)
{
  decode_member();
}

template <ReaderConcept R>
template <class Field, std::size_t I, std::size_t N>
HOSQ_ALWAYS_INLINE void Decoder<R>::NamedMemberHandler<Field, I, N>::decode_member() const {
  auto& value = detail::EntryAccess::value_elem(field.get());
  auto& reader = state.get().reader.get();
  auto& cursor = state.get().cursor.get();
  auto& seen = state.get().seen.get();
  if constexpr (requires {
                  detail::ActiveEntryInput<R>{}.decode_named_match(value, reader, cursor);
                }) {
    if (!seen[I] && detail::ActiveEntryInput<R>{}.decode_named_match(value, reader, cursor)) {
      if (!detail::reader_error(reader, cursor)) seen.set(I);
      return;
    }
  }
  if (!hosq::next_token<Expect::member_value>(reader, cursor)) return;
  auto context = make_decode_context(value, reader, cursor, seen.flag(I));
  if (!detail::invoke_required_decode(value, context)) seen.set(I);
}

template <ReaderConcept R>
inline auto Decoder<R>::NamedKeyScan::operator()() const -> std::string_view {
  return (scan::scalar | decode::string_view).invoke(context);
}

template <ReaderConcept R>
template <class Tuple, std::size_t... I>
[[gnu::noinline]] auto Decoder<R>::read_members_with_token_reader(
    Tuple& fields, reader_type& reader, reader_state_type& state,
    detail::MemberBits<sizeof...(I)>& seen, std::index_sequence<I...> index) -> detail::ErrorState {
  NamedMemberState<sizeof...(I)> member_state{reader, state, seen};
  // A single indexed callback can use the field tuple directly. Custom
  // readers with a match_const_key hook retain their original handlers.
  auto handlers = [&]() -> auto {
    if constexpr (!detail::tuple_has_aliases_v<Tuple> &&
                  (detail::ConstKeyEntryT<std::tuple_element_t<I, Tuple>> && ...)) {
      auto single = [&]<std::size_t J, class Field>(Field& field) -> auto {
        return meta::make_handler<Field::key_literal>(
            NamedMemberHandler<Field, J, sizeof...(I)>{field, member_state});
      };
      using Callbacks = std::tuple<decltype(single.template operator()<I>(std::get<I>(fields)))...>;
      if constexpr (
          requires { requires std::same_as<typename R::indexed_member_reader, R>; } ||
          !requires(Callbacks& callbacks, NamedKeyScan scan) {
            reader.match_const_key(state, callbacks, scan, std::false_type{});
          }) {
        auto invoke = [&]<std::size_t J>() HOSQ_ALWAYS_INLINE_ATTR -> void {
          auto& field = std::get<J>(fields);
          NamedMemberHandler<std::remove_cvref_t<decltype(field)>, J, sizeof...(I)>{field,
                                                                                    member_state}();
        };
        return meta::detail::IndexedHandlers<
            decltype(invoke), std::remove_cvref_t<std::tuple_element_t<I, Tuple>>::key_literal...>{
            invoke};
      } else {
        return Callbacks{single.template operator()<I>(std::get<I>(fields))...};
      }
    } else {
      return std::tuple_cat(handlers_for_field_and_aliases<I>(
          std::get<I>(fields), member_state,
          std::make_index_sequence<detail::FieldAliases<
              std::remove_cvref_t<std::tuple_element_t<I, Tuple>>>::count>{})...);
    }
  }();
  NamedKeyScan scan_key{DecodeContext<void, R>{reader, state}};
  for (;;) {
    if (!hosq::next_token<Expect::next_member_or_end>(reader, state))
      return detail::reader_error(reader, state);
    const auto& tok = reader.current_token(state);
    if (tok.type == TokenType::ObjectEnd)
      return check_required_members<Tuple>(seen, reader, state, index);
    const bool matched = [&]() -> auto {
      // All pattern fields use the same key codec. Select it at compile time.
      constexpr std::array<bool, sizeof...(I)> patterns{
          detail::PatternEntryT<std::tuple_element_t<I, Tuple>>...};
      constexpr auto first_pattern = static_cast<std::size_t>(
          std::find(patterns.begin(), patterns.end(), true) - patterns.begin());
      if constexpr (first_pattern < sizeof...(I)) {
        using Pattern = std::remove_cvref_t<std::tuple_element_t<first_pattern, Tuple>>;
        typename Pattern::key_type name;
        auto context = make_decode_context(name, reader, state);
        if (detail::invoke_required_decode(name, context)) return false;
        if constexpr (std::tuple_size_v<decltype(handlers)> != 0)
          if (meta::match(*name, handlers)) return true;
        auto try_pattern = [&]<std::size_t J>() -> bool {
          auto& field = std::get<J>(fields);
          using F = std::remove_cvref_t<decltype(field)>;
          if constexpr (detail::PatternEntryT<F>) {
            if (detail::FieldAliases<F>::matches(*name)) {
              if constexpr (detail::CollectedEntryT<F>) {
                if (collect_member(field, *name, !seen[J], reader, state)) seen.set(J);
              } else {
                if (!seen[J]) hosq::key(field) = *name;
                NamedMemberHandler<F, J, sizeof...(I)>{field, member_state}();
              }
              return true;
            }
          }
          return false;
        };
        return (try_pattern.template operator()<I>() || ...);
      } else if constexpr (requires {
                             reader.match_const_key(state, handlers, scan_key, std::false_type{});
                           })
        return reader.match_const_key(state, handlers, scan_key, std::false_type{});
      else
        return meta::match(scan_key(), handlers);
    }();
    if (const auto error = detail::reader_error(reader, state); error) return error;
    if (!matched)
      return detail::fail_reader(
          reader, state,
          detail::ErrorInfo{.code = ErrorCode::unknown_member,
                            .offset = reader.current_token(state).offset,
                            .detail = "no declared key matches object member"});
  }
}

template <ReaderConcept R>
template <class Fields>
HOSQ_ALWAYS_INLINE auto Decoder<R>::read_remaining_members(Fields& fields, reader_type& reader,
                                                           reader_state_type& state,
                                                           std::size_t prefix)
    -> detail::ErrorState {
  constexpr auto count = std::tuple_size_v<Fields>;
  constexpr auto index = std::make_index_sequence<count>{};
  detail::MemberBits<count> seen;
  for (std::size_t i = 0; i < prefix; ++i) seen.set(i);
  if constexpr (!detail::tuple_has_aliases_v<Fields> && requires {
                  {
                    detail::ActiveEntryInput<R>{}.template decode_projection_members<false>(
                        fields, reader, state, seen)
                  } -> std::same_as<bool>;
                }) {
    if (detail::ActiveEntryInput<R>{}.template decode_projection_members<false>(fields, reader,
                                                                                state, seen))
      return check_required_members<Fields>(seen, reader, state, index);
    if (const auto error = detail::reader_error(reader, state); error) return error;
  }
  return read_members_with_token_reader(fields, reader, state, seen, index);
}

template <ReaderConcept R>
template <class Fields>
[[gnu::noinline]] auto Decoder<R>::resume_unordered_members(Fields& fields, reader_type& reader,
                                                            reader_state_type& state,
                                                            std::size_t prefix)
    -> detail::ErrorState {
  return read_remaining_members(fields, reader, state, prefix);
}

template <ReaderConcept R>
template <detail::AsNamedEntryTupleT T>
HOSQ_ALWAYS_INLINE auto Decoder<R>::decode_impl(T& object, reader_type& reader,
                                                reader_state_type& state) -> detail::ErrorState {
  const auto& tok = reader.current_token(state);
  if (tok.type != TokenType::ObjectBegin) [[unlikely]]
    return detail::fail_reader(reader, state,
                               detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                                                 .offset = tok.offset,
                                                 .detail = "expected object for named fields"});
  auto fields = detail::as_tuple(object);
  using Fields = decltype(fields);
  // Read the declaration-order prefix directly. Dispatch the remaining
  // fields by key on the first mismatch, without revisiting decoded values.
  std::size_t prefix = 0;
  auto stop_at_miss = [](auto&) -> auto { return false; };
  if constexpr (!detail::tuple_has_aliases_v<Fields> && requires {
                  detail::ActiveEntryInput<R>{}.decode_ordered_entries(fields, reader, state,
                                                                       stop_at_miss, &prefix);
                }) {
    if (detail::ActiveEntryInput<R>{}.decode_ordered_entries(fields, reader, state, stop_at_miss,
                                                             &prefix)) [[likely]]
      return detail::ErrorState::ok();
    // Keep the unordered matcher out of the ordered object's hot code.
    return resume_unordered_members(fields, reader, state, prefix);
  } else {
    return read_remaining_members(fields, reader, state, 0);
  }
}

template <ReaderConcept R, class T>
  requires detail::RequiredDecoderAcceptableT<T>
auto decode_into(T& t, typename R::input_type input, DecodeOptions options) -> Error {
  Decoder<R> decoder;
  return decoder.decode(t, input, options);
}

template <ReaderConcept R, class T>
  requires detail::RequiredDecoderAcceptableT<T>
auto parse_value(T& t, typename R::input_type input, DecodeOptions options) -> Error {
  Decoder<R> decoder;
  return decoder.decode_document(t, input, options);
}

}  // namespace hosq::detail
