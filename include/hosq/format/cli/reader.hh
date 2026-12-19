#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "hosq/bytes_view.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/error.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/pipeline/decode.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/string_literal.hh"
#include "hosq/token.hh"
#include "hosq/value_types.hh"
#include "hosq/view.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::cli {

struct ReaderOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace detail {

enum class ValueKind : std::uint8_t {
  Auto = 0,
  Bool,
  String,
  Number,
  Array,
  Object,
};

struct FieldMeta;
template <class Schema>
struct SchemaTraits;

template <class F>
constexpr auto field_short_name() noexcept -> char;

template <class F>
constexpr auto field_is_positional() noexcept -> bool;

template <class F>
constexpr auto field_description() noexcept -> std::string_view;

}  // namespace detail

/// Attach CLI metadata (short option, positional marker, help description) to
/// any hosq Entry/Field while keeping full compatibility with JSON/TOML/YAML.
template <class Entry, char ShortChar = '\0', bool IsPositional = false,
          StringLiteral Description = "">
struct Field : Entry {
  static constexpr char cli_short_name =
      ShortChar != '\0' ? ShortChar : detail::field_short_name<Entry>();
  static constexpr bool cli_is_positional = IsPositional || detail::field_is_positional<Entry>();
  static constexpr std::string_view cli_description =
      Description.view().empty() ? detail::field_description<Entry>() : Description.view();
  using Entry::Entry;
  using Entry::operator=;
};

template <char ShortChar, class Entry>
using Short = Field<Entry, ShortChar, false, "">;

template <class Entry>
using Positional = Field<Entry, '\0', true, "">;

template <StringLiteral Description, class Entry>
using Desc = Field<Entry, '\0', false, Description>;

/// Convert OS argv[1..argc-1] into a shell-quoted std::string that can be
/// assigned to a Document before parse<cli::Reader> without losing
/// spaces, quotes, backslashes, or empty arguments.
inline auto from_argv(int argc, const char* const* argv) -> std::string;

/// Generate a human-readable --help summary directly from a schema struct.
template <class Schema>
auto help(std::string_view program, std::string_view summary = "") -> std::string;

/// Command-line reader implementing ReaderConcept with input_type =
/// std::string_view. Passing Schema enables compile-time bool flag detection,
/// short option aliases (-p / -vj4), typed array coercion, and positional
/// argument routing.
/// Not thread-safe. Use a separate reader and state per thread.
template <class Schema = void, auto Config = ReaderOptions{}>
class BasicReader : public ReaderBase<BasicReader<Schema, Config>> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<ReaderOptions, Config>();

 private:
  static constexpr auto MaxDepth = options.max_depth;
  using C = ::hosq::detail::NativeContext;
  using Traits = detail::SchemaTraits<Schema>;
  using Scalar = std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool>;

  struct Event {
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    Scalar scalar;
    std::size_t pool_offset = 0;
    std::size_t pool_len = 0;
    bool from_pool = false;
  };

  struct ArgTok {
    std::string_view raw;
    std::string decoded;
    std::size_t offset = 0;
    bool quoted = false;

    // Derive the view after tokenization: moving an SSO string can change
    // its address when the argument vector grows.
    [[nodiscard]] auto text() const noexcept -> std::string_view {
      return raw.empty() ? std::string_view(decoded) : raw;
    }
  };

  struct Arguments;

  // Repeated arguments are scalar leaves. They never need a child tree.
  struct ScalarArg {
    std::size_t offset = 0;
    detail::ValueKind hint = detail::ValueKind::Auto;
    std::string_view scalar_text{};
  };

  struct TreeNode : ScalarArg {
    bool is_object = false;
    bool is_array = false;
    bool emitted = false;
    std::vector<std::pair<std::string_view, TreeNode>> members{};
    std::vector<ScalarArg> items{};

    auto get_or_add_member(std::string_view key, std::size_t off) -> std::pair<TreeNode&, bool>;
  };

 public:
  using input_type = std::string_view;

  struct state_type {
    ::hosq::detail::DocumentStorage* document_storage{};
    std::string_view input;
    std::size_t pos = 0;
    bool started = false;
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    Scalar scalar;
    std::uint8_t binary_subtype = 0;
    std::uint8_t scalar_marker = 0;
    mutable ::hosq::detail::ErrorInfo failure = ::hosq::detail::ErrorInfo::ok();
    std::vector<Event> events;
    std::string pool;
    std::size_t cursor = 0;
    std::size_t current = std::numeric_limits<std::size_t>::max();

    struct Checkpoint {
      std::size_t cursor{};
      std::size_t current{};
      Token token{};
      Scalar scalar;
    };

    auto checkpoint() const -> Checkpoint;

    void rollback(Checkpoint c);
  };

  void reset(state_type& s, input_type in) const;

  [[nodiscard]] auto current_token(const state_type& s) const -> const Token&;

  [[nodiscard]] auto input(const state_type& s) const -> BytesView;

  void report_error(const state_type& s, Error e) const;

  void clear_error(const state_type& s) const noexcept;

  [[nodiscard]] auto error(const state_type& s) const -> Error;

  auto read_semantic(const state_type& s, SemanticNumber& output) const -> bool;

  auto read_semantic(const state_type& s, bool& output) const -> bool;

  auto read_semantic(const state_type& s, std::nullptr_t&) const -> bool;

  auto read_string_source(const state_type& s, std::string_view& output) const -> bool;

  auto read_string(const state_type& s, std::string& output) const -> bool;

  auto next_token_impl(state_type& s) const -> bool;

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;

 public:
  static auto current_string(const state_type& s) noexcept -> std::string_view;

 private:
  static auto find_by_key(std::string_view key) noexcept -> const detail::FieldMeta*;

  static auto find_by_short(char c) noexcept -> const detail::FieldMeta*;

  static auto find_positional() noexcept -> const detail::FieldMeta*;

  static auto looks_negative_number(std::string_view sv) noexcept -> bool;

  static auto tokenize(std::string_view in, std::pmr::vector<ArgTok>& out, state_type& s) -> bool;

  static auto assign_path(TreeNode& root, std::string_view key_path, std::string_view value,
                          std::size_t offset, detail::ValueKind kind, detail::ValueKind elem_kind,
                          ::hosq::detail::ErrorInfo& failure) -> bool;

  static void emit_pool_str(state_type& s, std::size_t offset, std::string_view sv);

  static auto parse_number(std::string_view text) -> Scalar;

  static void emit_scalar(const ScalarArg& node, state_type& s);

  static void emit_node(TreeNode& node, state_type& s, std::size_t depth);
};

template <class Schema = void, auto Config = 64>
using Reader = BasicReader<Schema, Config>;

}  // namespace hosq::cli

namespace hosq::detail {

template <class E, char S, bool P, StringLiteral D>
struct IsEntry<cli::Field<E, S, P, D>> : IsEntry<E> {};

template <class E, char S, bool P, StringLiteral D>
struct IsConstKeyEntry<cli::Field<E, S, P, D>> : IsConstKeyEntry<E> {};

template <class E, char S, bool P, StringLiteral D>
struct IsOptionalField<cli::Field<E, S, P, D>> : IsOptionalField<E> {};

template <class E, char S, bool P, StringLiteral D>
struct IsOmitAbsentField<cli::Field<E, S, P, D>> : IsOmitAbsentField<E> {};

template <class E, char S, bool P, StringLiteral D>
struct FieldAliases<cli::Field<E, S, P, D>> : FieldAliases<E> {};

}  // namespace hosq::detail

namespace hosq {

template <class Schema, auto N>
struct ReaderTraits<cli::BasicReader<Schema, N>> {
  using direct_collect_reader = cli::BasicReader<Schema, N>;
  static constexpr Format format = Format::cli;
  static constexpr bool is_binary_format = false;
};

namespace ext {

template <class Schema, auto N>
struct DecodeNumber<cli::BasicReader<Schema, N>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <class Schema, auto N>
struct DecodeBoolean<cli::BasicReader<Schema, N>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <class Schema, auto N>
struct DecodeStringView<cli::BasicReader<Schema, N>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

}  // namespace ext

static_assert(ReaderConcept<cli::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <class Schema, auto N>
struct ReaderErrorAccess<cli::BasicReader<Schema, N>> {
  template <class State>
  static auto get(const cli::BasicReader<Schema, N>&, const State& state) -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const cli::BasicReader<Schema, N>&, const State& state, ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::cli {

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::current_token(const state_type& s) const -> const Token& {
  return s.token;
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::input(const state_type& s) const -> BytesView {
  return BytesView::from_string_view(s.input);
}

template <class Schema, auto Config>
void BasicReader<Schema, Config>::report_error(const state_type& s, Error e) const {
  if (s.failure.is_ok()) s.failure = e;
}

template <class Schema, auto Config>
void BasicReader<Schema, Config>::clear_error(const state_type& s) const noexcept {
  s.failure = ::hosq::detail::ErrorInfo::ok();
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::error(const state_type& s) const -> Error {
  return static_cast<Error>(s.failure);
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::read_semantic(const state_type& s, SemanticNumber& output) const
    -> bool {
  if (s.failure) return false;
  bool numeric = false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::number)) {
    std::visit(
        [&](auto value) -> auto {
          using V = decltype(value);
          if constexpr (std::same_as<V, std::int64_t> || std::same_as<V, std::uint64_t> ||
                        std::same_as<V, double>) {
            output.value = value;
            output.negative_integer = false;
            numeric = true;
          }
        },
        s.scalar);
  }
  if (!numeric)
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected numeric scalar"});
  return numeric;
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::read_semantic(const state_type& s, bool& output) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean)) {
    if (const auto* value = std::get_if<bool>(&s.scalar)) {
      output = *value;
      return true;
    }
  }
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean scalar"});
  return false;
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::read_semantic(const state_type& s, std::nullptr_t&) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::null))
    return true;
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected null"});
  return false;
}

template <class Schema, auto Config>
void BasicReader<Schema, Config>::report_error_info(const state_type& s,
                                                    ::hosq::detail::ErrorInfo error) {
  if (s.failure.is_ok()) s.failure = error;
}

template <class Schema, auto Config>
auto BasicReader<Schema, Config>::fail(state_type& s, ErrorCode code, std::string_view why) -> bool {
  if (s.failure.is_ok()) s.failure = ::hosq::detail::ErrorInfo{code, s.pos, why};
  s.token = {s.pos, 0, TokenType::Error, 0};
  return false;
}

}  // namespace hosq::cli

namespace hosq::ext {

template <class Schema, auto N>
template <class T, class Context>
auto DecodeNumber<cli::BasicReader<Schema, N>>::operator()(const ScalarView&,
                                                           const Context& ctx) const -> T {
  auto& s = ctx.reader_state();
  T out{};
  bool numeric = false;
  bool fits = false;
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::number)) {
    std::visit(
        [&](auto v) -> auto {
          using V = decltype(v);
          if constexpr (std::same_as<V, std::int64_t> || std::same_as<V, std::uint64_t> ||
                        std::same_as<V, double>) {
            numeric = true;
            if constexpr (std::integral<T> && std::integral<V>) {
              fits = std::in_range<T>(v);
            } else if constexpr (std::integral<T>) {
              const double upper = std::ldexp(1.0, std::numeric_limits<T>::digits);
              const double lower = std::is_signed_v<T> ? -upper : 0.0;
              fits = std::isfinite(v) && std::trunc(v) == v && v >= lower && v < upper;
            } else {
              fits = !std::isfinite(static_cast<double>(v)) ||
                     (static_cast<long double>(v) >= -std::numeric_limits<T>::max() &&
                      static_cast<long double>(v) <= std::numeric_limits<T>::max());
            }
            if (fits) out = static_cast<T>(v);
          }
        },
        s.scalar);
  }
  if (!numeric || !fits)
    ::hosq::detail::report_reader_error(
        ctx.reader(), s,
        {numeric ? ErrorCode::out_of_range : ErrorCode::type_mismatch, s.token.offset,
         "expected representable number"});
  return out;
}

template <class Schema, auto N>
template <class Context>
auto DecodeBoolean<cli::BasicReader<Schema, N>>::operator()(const ScalarView&,
                                                            const Context& ctx) const -> bool {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean))
    return std::get<bool>(s.scalar);
  ::hosq::detail::report_reader_error(
      ctx.reader(), s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean"});
  return false;
}

}  // namespace hosq::ext

namespace hosq::cli::detail {

struct FieldMeta {
  std::string_view key;
  std::string_view description;
  char short_name = '\0';
  bool positional = false;
  ValueKind kind = ValueKind::Auto;
  ValueKind elem_kind = ValueKind::Auto;
  std::array<std::string_view, 8> aliases{};
  std::size_t alias_count = 0;
};

template <class T>
struct UnwrapOptional {
  using type = T;
};

template <class T>
struct UnwrapOptional<std::optional<T>> {
  using type = T;
};

template <class Storage>
constexpr auto classify_storage() noexcept -> ValueKind;

template <class Storage>
constexpr auto classify_elem_storage() noexcept -> ValueKind;

template <class Schema>
struct SchemaTraits {
  static constexpr std::size_t count = 0;
  static constexpr std::array<FieldMeta, 1> fields{};
};

template <class Schema>
  requires(::hosq::detail::ObjectSchemaT<Schema>)
struct SchemaTraits<Schema> {
  static constexpr auto make_fields();

  static constexpr std::size_t count =
      std::tuple_size_v<decltype(::hosq::detail::as_tuple(std::declval<Schema&>()))>;
  static constexpr auto fields = make_fields();
};

template <class Storage>
constexpr auto classify_storage() noexcept -> ValueKind {
  using T = typename UnwrapOptional<std::remove_cvref_t<Storage>>::type;
  if constexpr (std::same_as<T, bool>) {
    return ValueKind::Bool;
  } else if constexpr (std::same_as<T, std::string> || std::same_as<T, std::string_view>) {
    return ValueKind::String;
  } else if constexpr (std::integral<T> || std::floating_point<T>) {
    return ValueKind::Number;
  } else if constexpr (::hosq::detail::is_specialization_v<T, std::vector>) {
    return ValueKind::Array;
  } else if constexpr (::hosq::detail::ObjectSchemaT<T>) {
    return ValueKind::Object;
  } else {
    return ValueKind::Auto;
  }
}

template <class Storage>
constexpr auto classify_elem_storage() noexcept -> ValueKind {
  using T = typename UnwrapOptional<std::remove_cvref_t<Storage>>::type;
  if constexpr (::hosq::detail::is_specialization_v<T, std::vector>) {
    return classify_storage<typename T::value_type>();
  } else {
    return ValueKind::Auto;
  }
}

template <class F>
constexpr auto field_short_name() noexcept -> char {
  if constexpr (requires { F::cli_short_name; }) {
    return F::cli_short_name;
  } else {
    return '\0';
  }
}

template <class F>
constexpr auto field_is_positional() noexcept -> bool {
  if constexpr (requires { F::cli_is_positional; }) {
    return F::cli_is_positional;
  } else {
    return false;
  }
}

template <class F>
constexpr auto field_description() noexcept -> std::string_view {
  if constexpr (requires { F::cli_description; }) {
    return F::cli_description;
  } else {
    return {};
  }
}

template <class Schema>
  requires(::hosq::detail::ObjectSchemaT<Schema>)
constexpr auto SchemaTraits<Schema>::make_fields() {
  using Tuple = decltype(::hosq::detail::as_tuple(std::declval<Schema&>()));
  constexpr std::size_t N = std::tuple_size_v<Tuple>;
  std::array<FieldMeta, N == 0 ? 1 : N> out{};
  [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
    ((out[I] = []() -> auto {
       using Raw = std::remove_cvref_t<std::tuple_element_t<I, Tuple>>;
       FieldMeta m{};
       if constexpr (::hosq::detail::ConstKeyEntryT<Raw>) {
         m.key = Raw::key_literal.view();
       }
       m.short_name = field_short_name<Raw>();
       m.positional = field_is_positional<Raw>();
       m.description = field_description<Raw>();
       if constexpr (::hosq::detail::has_field_aliases_v<Raw>) {
         constexpr auto& lits = ::hosq::detail::FieldAliases<Raw>::literals;
         constexpr std::size_t AC = ::hosq::detail::FieldAliases<Raw>::count;
         [&]<std::size_t... A>(std::index_sequence<A...>) -> auto {
           (
               [&]() -> auto {
                 const std::string_view av = std::get<A>(lits).view();
                 if (m.alias_count < m.aliases.size()) {
                   m.aliases[m.alias_count++] = av;
                 }
                 if (m.short_name == '\0' && av.size() == 1) {
                   m.short_name = av[0];
                 }
               }(),
               ...);
         }(std::make_index_sequence<AC>{});
       }
       if constexpr (requires { typename Raw::value_type::storage_type; }) {
         using S = typename Raw::value_type::storage_type;
         m.kind = classify_storage<S>();
         m.elem_kind = classify_elem_storage<S>();
       }
       return m;
     }()),
     ...);
  }(std::make_index_sequence<N>{});
  return out;
}

}  // namespace hosq::cli::detail

namespace hosq::cli {

inline auto from_argv(int argc, const char* const* argv) -> std::string {
  std::string out;
  for (int i = 1; i < argc; ++i) {
    if (i > 1) out.push_back(' ');
    const std::string_view arg = argv[i] ? std::string_view(argv[i]) : "";
    bool needs_quote = arg.empty();
    for (char c : arg) {
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '"' || c == '\'' || c == '\\') {
        needs_quote = true;
        break;
      }
    }
    if (!needs_quote) {
      out.append(arg);
      continue;
    }
    out.push_back('"');
    for (char c : arg) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
    out.push_back('"');
  }
  return out;
}

template <class Schema>
auto help(std::string_view program, std::string_view summary) -> std::string {
  using Traits = detail::SchemaTraits<Schema>;
  std::string out;
  out.append(program);
  if (!summary.empty()) {
    out.append(" - ");
    out.append(summary);
  }
  out.append("\n\nUsage: ");
  out.append(program);
  out.append(" [OPTIONS]");
  for (std::size_t i = 0; i < Traits::count; ++i) {
    const auto& f = Traits::fields[i];
    if (f.positional) {
      out.append(" [");
      out.append(f.key);
      if (f.kind == detail::ValueKind::Array) out.append("...");
      out.push_back(']');
    }
  }
  out.append("\n\nOptions:\n");
  for (std::size_t i = 0; i < Traits::count; ++i) {
    const auto& f = Traits::fields[i];
    if (f.positional || f.key.empty()) continue;
    std::string left = "  ";
    if (f.short_name != '\0') {
      left.push_back('-');
      left.push_back(f.short_name);
      left.append(", ");
    } else {
      left.append("    ");
    }
    left.append("--");
    left.append(f.key);
    if (f.kind == detail::ValueKind::String)
      left.append(" <string>");
    else if (f.kind == detail::ValueKind::Number)
      left.append(" <number>");
    else if (f.kind == detail::ValueKind::Array)
      left.append(" <value>...");
    out.append(left);
    if (!f.description.empty()) {
      if (left.size() < 26)
        out.append(26 - left.size(), ' ');
      else
        out.append("  ");
      out.append(f.description);
    }
    out.push_back('\n');
  }
  return out;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::TreeNode::get_or_add_member(std::string_view key,
                                                                     std::size_t off)
    -> std::pair<TreeNode&, bool> {
  for (auto& [k, v] : members) {
    if (k == key) return {v, false};
  }
  TreeNode child;
  child.offset = off;
  members.emplace_back(key, std::move(child));
  return {members.back().second, true};
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::state_type::checkpoint() const -> Checkpoint {
  return {cursor, current, token, scalar};
}

template <class Schema, auto Config>
inline void BasicReader<Schema, Config>::state_type::rollback(Checkpoint c) {
  cursor = c.cursor;
  current = c.current;
  token = c.token;
  scalar = c.scalar;
}

// Interpret already tokenized arguments. Dotted paths and repeated values
// belong to the tree builder, independent of the option spelling.
template <class Schema, auto Config>
struct BasicReader<Schema, Config>::Arguments {
  using Kind = detail::ValueKind;

  TreeNode root{.is_object = true};
  ::hosq::detail::ErrorInfo failure = ::hosq::detail::ErrorInfo::ok();
  std::span<const ArgTok> remaining;

  auto take() noexcept -> const ArgTok& {
    const auto& arg = remaining.front();
    remaining = remaining.subspan(1);
    return arg;
  }

  auto flag(std::string_view key, std::size_t offset, bool enabled) -> bool {
    return assign_path(root, key, enabled ? "true" : "false", offset, Kind::Bool, Kind::Auto,
                       failure);
  }

  auto value(std::string_view key, const detail::FieldMeta* field, std::string_view text,
             std::size_t offset) -> bool {
    return assign_path(root, key, text, offset, field ? field->kind : Kind::Auto,
                       field ? field->elem_kind : Kind::Auto, failure);
  }

  // An untyped long option may be a flag followed by another option.
  // Short options and known value fields consume the next argument as-is.
  auto next_value(std::string_view key, const detail::FieldMeta* field, std::size_t offset,
                  bool is_short) -> bool {
    const bool infer = !field || field->kind == Kind::Auto;
    if (!remaining.empty()) {
      const auto& next = remaining.front();
      if (!infer || is_short || next.quoted || !next.text().starts_with('-') ||
          looks_negative_number(next.text())) {
        const auto& arg = take();
        return value(key, field, arg.text(), arg.offset);
      }
    }
    if (infer) return flag(key, offset, true);
    failure = {
        .code = ErrorCode::unexpected_eof,
        .offset = offset,
        .detail = is_short ? "missing value for short CLI option" : "missing value for CLI option"};
    return false;
  }

  auto long_option(std::string_view rest, std::size_t offset) -> bool {
    const auto eq = rest.find('=');
    const auto name = rest.substr(0, eq);
    if (eq == std::string_view::npos && name.size() > 3 && name.starts_with("no-")) {
      const auto base = name.substr(3);
      const auto* field = find_by_key(base);
      if (field ? field->kind == Kind::Bool : std::is_void_v<Schema>)
        return flag(base, offset, false);
    }
    const auto* field = find_by_key(name);
    const auto key = field ? field->key : name;
    if (eq != std::string_view::npos) return value(key, field, rest.substr(eq + 1), offset);
    if (field && field->kind == Kind::Bool) return flag(key, offset, true);
    return next_value(key, field, offset, false);
  }

  auto short_options(std::string_view group, std::size_t offset) -> bool {
    // A boolean consumes one character. The first value option consumes
    // the rest of the cluster (-vj4, -vj=4) or the following argument.
    while (!group.empty()) {
      const auto* field = find_by_short(group.front());
      if (!field && !std::is_void_v<Schema>) {
        failure = {.code = ErrorCode::unknown_member,
                   .offset = offset,
                   .detail = "unknown short CLI option"};
        return false;
      }
      const auto key = field ? field->key : group.substr(0, 1);
      group.remove_prefix(1);
      if (field && field->kind == Kind::Bool) {
        if (!flag(key, offset, true)) return false;
        ++offset;
        continue;
      }
      if (group.empty()) return next_value(key, field, offset, true);
      if (group.front() == '=') group.remove_prefix(1);
      return value(key, field, group, offset + 1);
    }
    return true;
  }

  auto parse() -> bool {
    const auto* pos = find_positional();
    bool positional_only = false;
    while (!remaining.empty()) {
      const auto& arg = take();
      const auto text = arg.text();
      if (!positional_only && !arg.quoted && text.size() > 1 && text.front() == '-' &&
          !looks_negative_number(text)) {
        if (text == "--") {
          positional_only = true;
        } else if (text.starts_with("--")) {
          if (!long_option(text.substr(2), arg.offset)) return false;
        } else if (!short_options(text.substr(1), arg.offset + 1)) {
          return false;
        }
      } else if (!assign_path(root, pos ? pos->key : "--", text, arg.offset,
                              pos ? pos->kind : Kind::Array, pos ? pos->elem_kind : Kind::String,
                              failure)) {
        return false;
      }
    }
    return true;
  }
};

template <class Schema, auto Config>
inline void BasicReader<Schema, Config>::reset(state_type& s, input_type in) const {
  s = {};
  s.input = in;
  const auto invalid = options.check_utf8 ? ::hosq::detail::invalid_utf8_offset(in) : in.size();
  if (invalid != in.size()) {
    s.failure = ::hosq::detail::ErrorInfo{
        .code = ErrorCode::invalid_utf8, .offset = invalid, .detail = "invalid CLI UTF-8"};
    return;
  }
  // Keep the common short command line on the stack. Token strings
  // remain stable from the end of tokenization until event emission.
  constexpr std::size_t local_args = 8;
  alignas(ArgTok) std::array<std::byte, sizeof(ArgTok) * local_args> buffer{};
  std::pmr::monotonic_buffer_resource scratch(buffer.data(), buffer.size());
  std::pmr::vector<ArgTok> args(&scratch);
  args.reserve(local_args);
  if (!tokenize(in, args, s)) return;

  Arguments parser{.remaining = args};
  parser.root.members.reserve(std::min<std::size_t>(args.size(), 8));
  if (!parser.parse()) {
    s.failure = parser.failure;
    return;
  }
  // Two boundary events, a key and value per member, and the end
  // marker and scalar items of each top-level array. Dotted paths
  // can still extend the event vector during recursive emission.
  std::size_t count = 2 + 2 * parser.root.members.size();
  for (const auto& member : parser.root.members)
    if (member.second.is_array) count += 1 + member.second.items.size();
  s.events.reserve(count);
  s.pool.reserve(std::min<std::size_t>(in.size(), 256));
  emit_node(parser.root, s, 0);
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::read_string_source(const state_type& s,
                                                            std::string_view& output) const -> bool {
  output = {};
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar || s.token.context != static_cast<std::uint8_t>(C::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  output = current_string(s);
  return true;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::read_string(const state_type& s, std::string& output) const
    -> bool {
  output.clear();
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar || s.token.context != static_cast<std::uint8_t>(C::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  const auto sv = current_string(s);
  output.assign(sv.data(), sv.size());
  return true;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::next_token_impl(state_type& s) const -> bool {
  if (s.failure) return false;
  if (s.cursor >= s.events.size()) {
    s.current = s.events.size();
    s.token = {s.input.size(), 0, TokenType::End, 0};
    s.scalar = {};
    return true;
  }
  s.current = s.cursor++;
  const auto& ev = s.events[s.current];
  s.token = ev.token;
  s.scalar = ev.scalar;
  return true;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::current_string(const state_type& s) noexcept
    -> std::string_view {
  if (s.current < s.events.size() && s.events[s.current].from_pool) {
    const auto& ev = s.events[s.current];
    return {s.pool.data() + ev.pool_offset, ev.pool_len};
  }
  return {s.input.data() + s.token.offset, s.token.length};
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::find_by_key(std::string_view key) noexcept
    -> const detail::FieldMeta* {
  for (std::size_t i = 0; i < Traits::count; ++i) {
    if (Traits::fields[i].key == key) return &Traits::fields[i];
    for (std::size_t a = 0; a < Traits::fields[i].alias_count; ++a) {
      if (Traits::fields[i].aliases[a] == key) return &Traits::fields[i];
    }
  }
  return nullptr;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::find_by_short(char c) noexcept -> const detail::FieldMeta* {
  for (std::size_t i = 0; i < Traits::count; ++i) {
    if (Traits::fields[i].short_name == c) return &Traits::fields[i];
    for (std::size_t a = 0; a < Traits::fields[i].alias_count; ++a) {
      if (Traits::fields[i].aliases[a].size() == 1 && Traits::fields[i].aliases[a][0] == c) {
        return &Traits::fields[i];
      }
    }
  }
  return nullptr;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::find_positional() noexcept -> const detail::FieldMeta* {
  for (std::size_t i = 0; i < Traits::count; ++i) {
    if (Traits::fields[i].positional) return &Traits::fields[i];
  }
  return nullptr;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::looks_negative_number(std::string_view sv) noexcept
    -> bool {
  return sv.size() >= 2 && sv[0] == '-' && ((sv[1] >= '0' && sv[1] <= '9') || sv[1] == '.');
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::tokenize(std::string_view in, std::pmr::vector<ArgTok>& out,
                                                  state_type& s) -> bool {
  auto space = [](char c) noexcept -> bool {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  };
  std::size_t pos = 0;
  while (pos < in.size()) {
    if (space(in[pos])) {
      ++pos;
      continue;
    }
    ArgTok tok;
    tok.offset = pos;
    // Plain arguments borrow the input. Only quotes or escapes require
    // assembling a new string from several pieces.
    while (pos < in.size() && !space(in[pos]) && in[pos] != '"' && in[pos] != '\'' &&
           in[pos] != '\\')
      ++pos;
    const auto prefix = in.substr(tok.offset, pos - tok.offset);
    if (pos == in.size() || space(in[pos])) {
      tok.raw = prefix;
    } else {
      tok.decoded.assign(prefix);
      while (pos < in.size() && !space(in[pos])) {
        const char c = in[pos++];
        if (c != '"' && c != '\'') {
          tok.decoded.push_back(c == '\\' && pos < in.size() ? in[pos++] : c);
          continue;
        }
        tok.quoted = true;
        while (pos < in.size() && in[pos] != c) {
          if (c == '"' && in[pos] == '\\' && pos + 1 < in.size()) ++pos;
          tok.decoded.push_back(in[pos++]);
        }
        if (pos == in.size()) {
          s.failure = {.code = ErrorCode::unexpected_eof,
                       .offset = tok.offset,
                       .detail = c == '"' ? "unterminated double-quoted CLI argument"
                                          : "unterminated single-quoted CLI argument"};
          return false;
        }
        ++pos;
      }
    }
    out.push_back(std::move(tok));
  }
  return true;
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::assign_path(TreeNode& root, std::string_view key_path,
                                                     std::string_view value, std::size_t offset,
                                                     detail::ValueKind kind,
                                                     detail::ValueKind elem_kind,
                                                     ::hosq::detail::ErrorInfo& failure) -> bool {
  TreeNode* cur = &root;
  std::size_t depth = 0;
  while (true) {
    const auto dot = key_path.find('.');
    if (dot == std::string_view::npos) break;
    if (++depth >= MaxDepth) {
      failure = ::hosq::detail::ErrorInfo{.code = ErrorCode::depth_limit_exceeded,
                                          .offset = offset,
                                          .detail = "CLI option depth limit"};
      return false;
    }
    const auto seg = key_path.substr(0, dot);
    cur = &cur->get_or_add_member(seg, offset).first;
    cur->is_object = true;
    key_path.remove_prefix(dot + 1);
  }
  auto [slot, inserted] = cur->get_or_add_member(key_path, offset);
  if (inserted && kind != detail::ValueKind::Array) {
    slot.hint = kind;
    slot.scalar_text = value;
    return true;
  }
  // A repeated scalar promotes the original value to the first element.
  if (!slot.is_array && kind != detail::ValueKind::Array) slot.items.push_back(slot);
  slot.is_array = true;
  slot.items.push_back(ScalarArg{.offset = offset, .hint = elem_kind, .scalar_text = value});
  return true;
}

template <class Schema, auto Config>
inline void BasicReader<Schema, Config>::emit_pool_str(state_type& s, std::size_t offset,
                                                       std::string_view sv) {
  Event ev;
  ev.token = {offset, sv.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::string)};
  ev.pool_offset = s.pool.size();
  ev.pool_len = sv.size();
  ev.from_pool = true;
  s.pool.append(sv);
  s.events.push_back(ev);
}

template <class Schema, auto Config>
inline auto BasicReader<Schema, Config>::parse_number(std::string_view text) -> Scalar {
  if (text.empty()) return {};
  const char first = text.front();
  if ((first < '0' || first > '9') && first != '-' && first != '+') return {};
  if (first == '+') text.remove_prefix(1);
  if (text.empty()) return {};
  const auto* begin = text.data();
  const auto* end = begin + text.size();
  std::int64_t i = 0;
  const auto integer = std::from_chars(begin, end, i);
  if (integer.ec == std::errc{} && integer.ptr == end) return i;
  if (integer.ec == std::errc::result_out_of_range && text.front() != '-') {
    std::uint64_t u = 0;
    const auto wide = std::from_chars(begin, end, u);
    if (wide.ec == std::errc{} && wide.ptr == end) return u;
  }
  double d = 0;
  const auto real = std::from_chars(begin, end, d);
  if (real.ec == std::errc{} && real.ptr == end) return d;
  return {};
}

template <class Schema, auto Config>
inline void BasicReader<Schema, Config>::emit_scalar(const ScalarArg& node, state_type& s) {
  const std::string_view text = node.scalar_text;
  if (node.hint == detail::ValueKind::String) {
    emit_pool_str(s, node.offset, text);
    return;
  }
  if (node.hint == detail::ValueKind::Bool || node.hint == detail::ValueKind::Auto) {
    if (text == "true" || text == "false") {
      Event ev;
      ev.token = {node.offset, text.size(), TokenType::Scalar,
                  static_cast<std::uint8_t>(C::boolean)};
      ev.scalar = (text == "true");
      s.events.push_back(ev);
      return;
    }
    if (node.hint == detail::ValueKind::Bool) {
      emit_pool_str(s, node.offset, text);
      return;
    }
  }
  if (node.hint == detail::ValueKind::Auto && text == "null") {
    Event ev;
    ev.token = {node.offset, text.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::null)};
    s.events.push_back(ev);
    return;
  }
  if (node.hint == detail::ValueKind::Number || node.hint == detail::ValueKind::Auto) {
    auto number = parse_number(text);
    if (!std::holds_alternative<std::monostate>(number)) {
      Event ev;
      ev.token = {node.offset, text.size(), TokenType::Scalar, static_cast<std::uint8_t>(C::number)};
      ev.scalar = number;
      s.events.push_back(ev);
      return;
    }
  }
  emit_pool_str(s, node.offset, text);
}

template <class Schema, auto Config>
inline void BasicReader<Schema, Config>::emit_node(TreeNode& node, state_type& s,
                                                   std::size_t depth) {
  if (node.is_object) {
    s.events.push_back(Event{{node.offset, 0, TokenType::ObjectBegin, 0}, {}});
    if constexpr (!std::is_void_v<Schema>) {
      if (depth == 0) {
        // Emit known schema fields in declaration order first.
        for (std::size_t fi = 0; fi < Traits::count; ++fi) {
          for (auto& [key, child] : node.members) {
            if (!child.emitted && key == Traits::fields[fi].key) {
              child.emitted = true;
              emit_pool_str(s, child.offset, key);
              emit_node(child, s, depth + 1);
              break;
            }
          }
        }
      }
    }
    for (auto& [k, v] : node.members) {
      if (v.emitted) continue;
      emit_pool_str(s, v.offset, k);
      emit_node(v, s, depth + 1);
    }
    s.events.push_back(Event{{node.offset, 0, TokenType::ObjectEnd, 0}, {}});
    return;
  }
  if (node.is_array) {
    s.events.push_back(Event{{node.offset, 0, TokenType::ArrayBegin, 0}, {}});
    for (const auto& item : node.items) emit_scalar(item, s);
    s.events.push_back(Event{{node.offset, 0, TokenType::ArrayEnd, 0}, {}});
    return;
  }
  emit_scalar(node, s);
}

}  // namespace hosq::cli

namespace hosq::ext {

template <class Schema, auto N>
template <class Context>
auto DecodeStringView<cli::BasicReader<Schema, N>>::operator()(const ScalarView&,
                                                               const Context& ctx) const
    -> std::string_view {
  const auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(detail::NativeContext::string))
    return cli::BasicReader<Schema, N>::current_string(s);
  detail::report_reader_error(ctx.reader(), s,
                              {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext
