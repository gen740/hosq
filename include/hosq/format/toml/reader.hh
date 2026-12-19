#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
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
#include "hosq/detail/conversion/number_parse.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/detail/conversion/temporal.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/element.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/format/detail/direct_text_schema.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/format/toml/detail/inline_keys.hh"
#include "hosq/format/toml/string_codec.hh"
#include "hosq/meta_match.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/dom.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/pipeline/string.hh"
#include "hosq/pipeline/typed_containers.hh"
#include "hosq/pipeline/typed_decode.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/value_types.hh"
#include "hosq/view.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::toml {

struct ReaderOptions {
  std::size_t max_depth = 64;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

// TOML 1.0.0. A structural index reconciles dotted keys and out-of-order table
// declarations before exposing the ordinary HOSQ token traversal. Scalar text
// remains a span of the caller's input; no general-purpose value DOM is built.
/// Not thread-safe. Use a separate reader and state per thread.
template <auto Config = ReaderOptions{}>
class Reader : public ReaderBase<Reader<Config>> {
 public:
  static constexpr auto options = ::hosq::detail::option::resolve_options<ReaderOptions, Config>();

 private:
  static constexpr auto MaxDepth = options.max_depth;
  using Scalar = std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool>;
  static constexpr std::size_t absent = std::numeric_limits<std::size_t>::max();
  static constexpr std::size_t kIndexThreshold = 32;
  friend struct ::hosq::ext::DecodeDom<Reader>;

  // Keep the token and wire scalar together across token replay. The payload
  // points into the container or member arena, or is the scalar source offset.
  struct Node {
    Token token{.offset = 0, .length = 0, .type = TokenType::End, .context = 0};
    Scalar scalar;
    std::size_t payload = 0;
    std::size_t next_sibling = absent;
    bool is_member = false;
    // For an owned TOML string, the validated content span can be copied
    // verbatim unless the lexer encountered an escape or CRLF normalization.
    bool verbatim_string = false;
  };

  struct Container {
    std::size_t first_child = absent;
    std::size_t last_child = absent;
    std::size_t child_count = 0;
    // A lazily populated open-addressing index for wide tables.
    std::size_t child_index = absent;
    std::size_t end = 0;
    bool defined = false;
    bool explicit_header = false;
    bool sealed = false;
    bool array_of_tables = false;
  };

  struct Member {
    std::string key;
    std::size_t source{};
    std::size_t value{};
  };

  struct KeyPart {
    Token token{};
    std::string name;
    std::size_t source = 0;
  };

  // Most assignments are a single bare or quoted key. Keep that component
  // inline; only genuinely dotted paths need storage beyond it.
  struct KeyPath {
    KeyPart first{};
    std::vector<KeyPart> rest;
    bool has_first = false;

    void push_back(KeyPart part);

    [[nodiscard]] auto size() const -> std::size_t;

    [[nodiscard]] auto operator[](std::size_t i) const -> const KeyPart&;

    [[nodiscard]] auto back() const -> const KeyPart&;
  };

  struct Event {
    std::size_t node;
    TokenType type;
  };

  enum class FlatPhase : unsigned char {
    root_begin,
    root_key,
    root_value,
    group_value,
    row_begin,
    row_key,
    row_value,
    inline_first,
    inline_tail,
    inline_key,
    inline_member,
    inline_value,
    array_first,
    array_tail,
    root_end,
    done,
  };

  struct FlatCursor {
    FlatPhase phase = FlatPhase::root_begin;
    FlatPhase after_array = FlatPhase::root_key;
    std::size_t value_start = 0;
    std::size_t first_header = 0;
    std::size_t inline_group = absent;
    std::uint64_t seen_root = 0;
    std::uint64_t seen_row = 0;
    bool active = false;
    bool is_key = false;
    bool single_pass = false;
    bool direct_store = false;
    bool next_is_group = false;
    bool verbatim_string = false;
    bool allow_quoted_keys = false;
    bool quoted_key = false;
    // The lookup that set the seen bit also identified the tuple handler.
    // Preserve its original token span independently of the published token.
    std::uint8_t stream_key_index = 64;
    std::size_t stream_key_offset = 0;
    std::size_t stream_key_length = 0;
  };

  using KeyLookup = auto (*)(std::string_view) noexcept -> std::size_t;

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
    std::vector<Node> nodes;
    std::vector<Container> containers;
    std::vector<Member> members;

    auto container(std::size_t node) -> Container&;

    auto container(std::size_t node) const -> const Container&;

    auto member_data(std::size_t node) const -> const Member&;

    std::vector<std::vector<std::size_t>> child_indices;
    std::vector<Event> events;
    std::size_t cursor = 0;
    std::size_t current = absent;
    bool dom_direct = false;
    FlatCursor flat;
    std::span<const std::string_view> stream_root_keys;
    std::span<const std::string_view> stream_row_keys;
    std::string_view stream_collection_key;
    KeyLookup stream_find_root_key = nullptr;
    KeyLookup stream_find_row_key = nullptr;
    std::size_t stream_collection_index = absent;

    struct Checkpoint {
      std::size_t cursor = 0;
      std::size_t current = absent;
      std::size_t pos = 0;
      FlatCursor flat{};
      Token token{};
      Scalar scalar{};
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

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;

  static void scalar_token(state_type& s, std::size_t start, ::hosq::detail::NativeContext context);
  // Preserve TOML syntax error precedence after an early typed error without
  // validating the whole syntax twice on any successful streamed document.
  [[nodiscard]] HOSQ_COLD_NOINLINE auto native_error_on_failed_stream(const state_type& s) const
      -> Error;

 public:
  auto next_token_impl(state_type& s) const -> bool;

  // Preserve the quote kind and multiline syntax for an explicit conversion.
  auto read_string_source(const state_type& s, std::string_view& output) const -> bool;

  // Owned semantic strings resolve escapes and multiline continuations. The
  // borrowed decode::string_view API deliberately retains original raw bytes.
  auto read_string(const state_type& s, std::string& output) const -> bool;

  auto read_semantic(const state_type& s, LocalDateValue& output) const -> bool;

  auto read_semantic(const state_type& s, LocalTimeValue& output) const -> bool;

  auto read_semantic(const state_type& s, LocalDateTimeValue& output) const -> bool;

  auto read_semantic(const state_type& s, OffsetDateTimeValue& output) const -> bool;

  // An Instant is an explicit conversion of an offset date-time. A local
  // wall-clock value does not identify a point on the Unix time line.
  auto read_semantic(const state_type& s, InstantValue& output) const -> bool;

  // Constant schema keys compare decoded names. decode::string_view continues
  // to expose borrowed raw key/value bytes, consistent with the JSON API.
  using indexed_member_reader = Reader;

  template <class Scan, class Deferred, StringLiteral... Keys, class... Fns>
  auto match_const_key(state_type& s, std::tuple<meta::Handler<Keys, Fns>...>& handlers, Scan&&,
                       Deferred) const -> bool {
    return match_schema_key(s, handlers);
  }

  template <class Scan, class Deferred, class Fn, StringLiteral... Keys>
  auto match_const_key(state_type& s, meta::detail::IndexedHandlers<Fn, Keys...>& handlers, Scan&&,
                       Deferred) const -> bool {
    return match_schema_key(s, handlers);
  }

  // Initialize streaming for the supplied flat schema without decoding any
  // values.
  auto prepare_flat_inline_stream(state_type& s, input_type input,
                                  std::span<const std::string_view> root_keys,
                                  std::span<const std::string_view> row_keys,
                                  std::string_view collection_key, bool direct_store = true) const
      -> bool;

  // A small prefix discriminator keeps the existing AoT path (its tables
  // are open to later declarations). Do not scan the named inline array or
  // pre-validate the rest of a candidate stream.
  auto prepare_ordinary_stream(state_type& s, input_type input,
                               std::span<const std::string_view> root_keys,
                               std::span<const std::string_view> row_keys,
                               std::string_view collection_key) const -> bool;

  template <class RootKeys, class RowKeys, bool AllowQuotedKeys = false>
  auto prepare_ordinary_stream(state_type& s, input_type input,
                               std::string_view collection_key) const -> bool;

  // Preflight the full wire before any user type is constructed. This proof
  // covers flat root assignments and one group of flat tables. No
  // scalar nodes or event offsets survive this check. Anything else uses the
  // ordinary parser, even when this is a valid TOML document.
  auto prepare_flat_document(state_type& s, input_type in) const -> bool;

 private:
  template <class Handlers>
  auto match_schema_key(state_type& s, Handlers& handlers) const -> bool;

  static auto finish_flat_preflight(state_type& s, input_type in) -> bool;

  struct FlatKeys;

  template <bool Rows>
  static auto preflight_flat_array(state_type& scan) -> bool;

  static auto preflight_inline_row(state_type& scan) -> bool;

 public:
  [[nodiscard]] auto stream_collection_pending(const state_type& s) const -> bool;

  template <class Result>
  auto try_read_flat_array(state_type& s, Result& out) const -> bool;

 private:
  struct ArrayInteger {
    std::size_t end = absent;
    std::int64_t value = 0;
  };

  // These exceptional grammar paths touch only a private cursor. Passing the
  // active reader state through them would hide the hot loop's scalar state.
  HOSQ_COLD_NOINLINE static auto local_array_integer_slow(std::string_view input, std::size_t start)
      -> ArrayInteger;

  HOSQ_COLD_NOINLINE static auto local_array_whitespace_slow(std::string_view input,
                                                             std::size_t start) -> std::size_t;

  // Match JSON's dynamic typed collect boundary: pointer-local iteration,
  // lexical output references in a visible/inlined helper, and one token
  // publication. TOML keeps its lexical delimiters and nondecimal fallback.
  template <class T>
  static HOSQ_ALWAYS_INLINE auto try_parse_local_typed_integer(const char* first, const char* end,
                                                               std::string_view input, T& out,
                                                               const char*& parsed_end) -> bool;

  static HOSQ_ALWAYS_INLINE auto skip_local_typed_array_space(const char*& p, const char* end,
                                                              std::string_view input) -> bool;

  template <class Result>
  static HOSQ_ALWAYS_INLINE auto read_inline_numbers(state_type& state, Result& out) -> bool;

  template <bool Stream, class Result>
  auto read_flat_array_impl(state_type& s, Result& out) const -> bool;

 public:
  struct InlineKey {
    std::size_t start, value, index;
  };

  template <StringLiteral Key>
  static auto inline_key(state_type& s, InlineKey& out) -> bool;

  template <StringLiteral Key>
  auto try_read_const_member(state_type& s) const -> bool;

  auto try_end_inline_object(state_type& s) const -> bool;

  // Lex, unescape, and construct an exact builtin string field in one pass.
  // Nonmatches leave the cursor untouched and take the normal decoder path.
  template <StringLiteral Key, class Store>
  auto try_read_inline_string(state_type& s, Store&& store) const -> bool;

  template <class Store>
  auto try_read_matched_inline_string(state_type& s, Store&& store) const -> bool;

 private:
  template <class Store>
  static auto try_read_inline_string_value(state_type& s, std::size_t start, Store&& store) -> bool;

 public:
  template <class Store>
  auto try_read_flat_plain_string(state_type& s, Store&& store) const -> bool;

 private:
  static auto flat_key(state_type& s) -> std::string_view;

  static auto flat_assignment(state_type& s) -> std::string_view;

  static auto flat_header(state_type& s) -> std::string_view;

  // Combine the scan and conversion for the bounded subset of plain decimal
  // integers. Unusual integer syntax and all other scalars share parse_leaf.
  template <bool Decode>
  static auto flat_decimal(std::string_view in, std::size_t& position, std::int64_t& out) -> bool;

  // Combine the validation and accumulation of common TOML signed decimals
  // (all 19 significant digits), avoiding the generic scalar classifier for
  // values above 9 digits. Checked delimiter/leading-zero/overflow conditions
  // leave the input position untouched on decline.
  static auto stream_decimal(std::string_view in, std::size_t& pos, std::int64_t& decoded) -> bool;

  // TOML's ordinary decimal floats use the JSON number grammar, with an
  // optional leading '+'. Keep integer tokens distinct, and leave underscores,
  // non-finite spellings, range failures, and diagnostics to parse_leaf.
  static auto plain_real(const char* first, const char* end, double& number, const char*& next)
      -> bool;

  template <bool Decode = true>
  static auto flat_scalar(state_type& s) -> bool;

  // Unsupported syntax after a prefix of sealed lexical members need not
  // re-run the typed prefix. Keep the last emitted token as a boundary,
  // build just the ordinary syntax index on the cold path, and continue at
  // the next event. If indexing reports syntax failure, do not resume.
  HOSQ_COLD_NOINLINE auto resume_indexed_after(state_type& s, Token last) const -> bool;

  template <class Metadata>
  static auto stream_key_lookup(std::string_view key) noexcept -> std::size_t;

  static auto track_stream_key(state_type& s, std::string_view key, bool root) -> bool;

  HOSQ_ALWAYS_INLINE static auto advance_horizontal(std::string_view in, std::size_t pos)
      -> std::size_t;

  // Scan the bare key and its assignment delimiter without publishing
  // intermediate cursor positions or crossing the general whitespace scanner.
  // A nonmatch lets the ordinary reader supply full syntax and diagnostics.
  HOSQ_ALWAYS_INLINE static auto flat_stream_assignment(state_type& s, std::size_t pos, bool root)
      -> bool;

  static auto flat_next(state_type& s) -> bool;

  template <class Value, class Parse>
  auto read_temporal(const state_type& s, Value& output, detail::TemporalKind kind,
                     Parse parse) const -> bool;

  static auto at(const state_type& s, char c) -> bool;

  static auto make_container(state_type& s, TokenType type, std::size_t offset) -> std::size_t;

  static void append_child(state_type& s, std::size_t parent, std::size_t child);

  static auto hash_key(std::string_view name) noexcept -> std::size_t;

  static void index_insert(const state_type& s, std::vector<std::size_t>& idx,
                           std::size_t id) noexcept;

  static void rebuild_index(state_type& s, std::size_t object, std::size_t buckets);

  static auto member(const state_type& s, std::size_t object, std::string_view name) -> std::size_t;

  static auto attach(state_type& s, std::size_t object, const KeyPart& key, std::size_t value)
      -> std::size_t;

  static auto table_child(state_type& s, std::size_t parent, const KeyPart& key, bool dotted)
      -> std::size_t;

  static auto declare_table(state_type& s, const KeyPath& path, bool array, std::size_t start)
      -> std::size_t;

  static auto assignment(state_type& s, std::size_t object, std::size_t depth) -> bool;

  static auto index_events(state_type& s, std::size_t node, std::size_t depth) -> bool;

  static void whitespace(state_type& s, bool lines);

  static auto comment(state_type& s) -> bool;

  static auto line_end(state_type& s) -> bool;

  static auto string(state_type& s, std::string* decoded = nullptr, bool is_key = false,
                     bool* verbatim = nullptr) -> bool;

  static auto key_path(state_type& s, KeyPath& parts) -> bool;

  static auto datetime(std::string_view text) -> bool;

  // Plain decimal integers can use the conversion as their digit check.
  // Leave leading zeroes, underscores, suffixes, and overflows to the
  // ordinary grammar so acceptance and error precedence are unchanged.
  static auto plain_decimal(std::string_view text, std::int64_t& number) -> bool;

  static auto parse_leaf(state_type& s, std::size_t start, bool* verbatim = nullptr) -> bool;

  static auto parse_value(state_type& s, std::size_t depth) -> std::size_t;
};

}  // namespace hosq::toml

namespace hosq {

template <auto N>
struct ReaderTraits<toml::Reader<N>> {
  using direct_collect_reader = toml::Reader<N>;
  static constexpr Format format = Format::toml;
  static constexpr bool is_binary_format = false;
};

namespace detail {

template <auto N>
struct ReaderErrorAccess<toml::Reader<N>> {
  template <class State>
  static auto get(const toml::Reader<N>&, const State& state) -> ErrorState;

  template <class State>
  static void report(const toml::Reader<N>&, const State& state, ErrorInfo error);
};

}  // namespace detail

namespace ext {

template <auto N>
struct DecodeNumber<toml::Reader<N>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <auto N>
struct DecodeBoolean<toml::Reader<N>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <auto N>
struct DecodeStringView<toml::Reader<N>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

// Use the fully validated structural index to avoid a second scalar pipeline
// dispatch for every plain typed integer array element. All other pipelines,
// and input/type/range errors, use the ordinary reader unchanged.
template <auto N>
struct DecodeSemanticScalar<toml::Reader<N>> {
  using Reader = toml::Reader<N>;

  template <class View, class Context, class T>
  auto operator()(const View&, const Context& ctx, T& output) const -> bool;

  template <class T, bool Floating, class Context>
  auto decode_typed_number(const ScalarView&, const Context& ctx, T& out) const -> bool;

  template <class Elem, class Result>
  static auto try_read_typed_array(Reader& reader, typename Reader::state_type& s, Result& out)
      -> bool;
};

template <auto N>
struct DecodeDom<toml::Reader<N>> {
  using Reader = toml::Reader<N>;

  template <class T, TryPhase Phase>
  auto operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, const DecodeContext<T, Reader, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(DecodeContext<T, Reader, Phase>& ctx, std::size_t max_depth = 128) const -> Dom;

 private:
  struct IndexedDom;

  static auto capture(Reader& reader, typename Reader::state_type& s, std::size_t max_depth) -> Dom;
};

template <auto Depth>
struct UnescapeString<toml::Reader<Depth>, Format::toml> {
  template <class Context>
  auto operator()(std::string input, const Context& ctx) const -> std::string;
};

template <class T>
struct TomlFlatCollection;

template <class T>
consteval auto toml_flat_schema() -> bool;

template <auto N>
struct EntryInput<toml::Reader<N>> {
  using Reader = toml::Reader<N>;

  template <class T>
  auto try_decode_document(Reader&, typename Reader::state_type&, std::string_view in, T& out) const
      -> bool;

  template <class T>
    requires(toml_flat_schema<T>())
  auto prepare_document(Reader& reader, typename Reader::state_type& s, std::string_view in) const
      -> bool;

  template <class T>
    requires(::hosq::detail::ElemT<T> && std::same_as<typename T::storage_type, Dom>)
  auto prepare_document(Reader&, typename Reader::state_type& s, std::string_view in) const -> bool;

  template <StringLiteral Key, class Value>
    requires((detail::document_text<typename Value::decoder_type> ||
              detail::IsOwnedTypedStringPipeline<typename Value::decoder_type>::value))
  auto decode(Value& value, Reader& reader, typename Reader::state_type& s) const -> bool;

  // Try the declaration-order prefix of an inline row. A key mismatch leaves
  // that member unread so generic key dispatch can resume without replaying
  // stores.
  template <class... Entries, class Fallback>
    requires((detail::ConstKeyEntryT<Entries> && ...))
  HOSQ_ALWAYS_INLINE auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader& reader,
                                                 typename Reader::state_type& s, Fallback&,
                                                 std::size_t* prefix) const -> bool;

  // The key has already been consumed by the named-member dispatcher.
  template <class Value>
    requires(TomlFlatCollection<typename Value::decoder_type>::value ||
             (detail::document_text<typename Value::decoder_type> ||
              detail::IsOwnedTypedStringPipeline<typename Value::decoder_type>::value))
  auto decode_named_match(Value& value, Reader& reader, typename Reader::state_type& s) const
      -> bool;
};

}  // namespace ext

static_assert(ReaderConcept<toml::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::toml {

namespace reader_impl {

constexpr auto bare_key_char(unsigned char c) noexcept -> bool {
  return ((c | 0x20U) - 'a' <= 'z' - 'a') || (c - 0U - '0' <= 9) || c == '_' || c == '-';
}

constexpr auto scalar_delimiter(char c) noexcept -> bool {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '#' || c == ',' || c == ']' ||
         c == '}';
}

}  // namespace reader_impl

template <auto Config>
auto Reader<Config>::current_token(const state_type& s) const -> const Token& {
  return s.token;
}

template <auto Config>
auto Reader<Config>::input(const state_type& s) const -> BytesView {
  return BytesView::from_string_view(s.input);
}

template <auto Config>
void Reader<Config>::report_error(const state_type& s, Error e) const {
  if (s.failure.is_ok()) s.failure = e;
}

template <auto Config>
void Reader<Config>::clear_error(const state_type& s) const noexcept {
  s.failure = ::hosq::detail::ErrorInfo::ok();
}

template <auto Config>
auto Reader<Config>::read_semantic(const state_type& s, SemanticNumber& output) const -> bool {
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

template <auto Config>
auto Reader<Config>::read_semantic(const state_type& s, bool& output) const -> bool {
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

template <auto Config>
auto Reader<Config>::read_semantic(const state_type& s, std::nullptr_t&) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::null))
    return true;
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected null"});
  return false;
}

template <auto Config>
void Reader<Config>::report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error) {
  if (s.failure.is_ok()) s.failure = error;
}

template <auto Config>
auto Reader<Config>::fail(state_type& s, ErrorCode code, std::string_view why) -> bool {
  if (s.failure.is_ok()) s.failure = ::hosq::detail::ErrorInfo{code, s.pos, why};
  s.token = {s.pos, 0, TokenType::Error, 0};
  return false;
}

template <auto Config>
void Reader<Config>::scalar_token(state_type& s, std::size_t start,
                                  ::hosq::detail::NativeContext context) {
  s.token = {start, s.pos - start, TokenType::Scalar, static_cast<std::uint8_t>(context)};
}

}  // namespace hosq::toml

namespace hosq::ext {

template <auto N>
template <class T, class Context>
auto DecodeNumber<toml::Reader<N>>::operator()(const ScalarView&, const Context& ctx) const -> T {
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

template <auto N>
template <class Context>
auto DecodeBoolean<toml::Reader<N>>::operator()(const ScalarView&, const Context& ctx) const
    -> bool {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean))
    return std::get<bool>(s.scalar);
  ::hosq::detail::report_reader_error(
      ctx.reader(), s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean"});
  return false;
}

template <auto N>
template <class Context>
auto DecodeStringView<toml::Reader<N>>::operator()(const ScalarView&, const Context& ctx) const
    -> std::string_view {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::string))
    return s.input.substr(s.token.offset, s.token.length);
  ::hosq::detail::report_reader_error(ctx.reader(), s,
                                      {ErrorCode::type_mismatch, s.token.offset, "expected string"});
  return {};
}

}  // namespace hosq::ext

namespace hosq::toml {

template <auto Config>
inline void Reader<Config>::KeyPath::push_back(KeyPart part) {
  if (!has_first) {
    first = std::move(part);
    has_first = true;
  } else {
    rest.push_back(std::move(part));
  }
}

template <auto Config>
inline auto Reader<Config>::KeyPath::size() const -> std::size_t {
  return has_first ? rest.size() + 1 : 0;
}

template <auto Config>
inline auto Reader<Config>::KeyPath::operator[](std::size_t i) const -> const KeyPart& {
  return i == 0 ? first : rest[i - 1];
}

template <auto Config>
inline auto Reader<Config>::KeyPath::back() const -> const KeyPart& {
  return rest.empty() ? first : rest.back();
}

template <auto Config>
inline auto Reader<Config>::state_type::container(std::size_t node) -> Container& {
  return containers[nodes[node].payload];
}

template <auto Config>
inline auto Reader<Config>::state_type::container(std::size_t node) const -> const Container& {
  return containers[nodes[node].payload];
}

template <auto Config>
inline auto Reader<Config>::state_type::member_data(std::size_t node) const -> const Member& {
  return members[nodes[node].payload];
}

template <auto Config>
inline auto Reader<Config>::state_type::checkpoint() const -> Checkpoint {
  return {.cursor = cursor,
          .current = current,
          .pos = pos,
          .flat = flat,
          .token = token,
          .scalar = scalar};
}

template <auto Config>
inline void Reader<Config>::state_type::rollback(Checkpoint c) {
  cursor = c.cursor;
  current = c.current;
  pos = c.pos;
  flat = c.flat;
  token = c.token;
  scalar = c.scalar;
}

template <auto Config>
inline void Reader<Config>::reset(state_type& s, input_type in) const {
  s = {};
  s.input = in;
  const auto invalid = options.check_utf8 ? detail::invalid_utf8_offset(in) : in.size();
  if (invalid != in.size()) {
    s.failure = detail::ErrorInfo{
        .code = ErrorCode::invalid_utf8, .offset = invalid, .detail = "invalid TOML UTF-8"};
    return;
  }
  if (MaxDepth == 0) {
    fail(s, ErrorCode::depth_limit_exceeded, "TOML root depth");
    return;
  }
  s.nodes.reserve(in.size() / 16 + 8);
  s.events.reserve(in.size() / 8 + 8);
  make_container(s, TokenType::ObjectBegin, 0);
  s.container(0).defined = true;
  std::size_t table = 0;
  while (true) {
    whitespace(s, true);
    if (s.failure || s.pos == in.size()) break;
    if (at(s, '[')) {
      const auto start = s.pos++;
      const bool array = at(s, '[');
      if (array) ++s.pos;
      KeyPath path;
      if (!key_path(s, path)) return;
      if (!at(s, ']')) {
        fail(s, ErrorCode::unexpected_token, "unclosed TOML table header");
        return;
      }
      ++s.pos;
      if (array) {
        if (!at(s, ']')) {
          fail(s, ErrorCode::unexpected_token, "unclosed TOML array table header");
          return;
        }
        ++s.pos;
      }
      if (!line_end(s)) return;
      table = declare_table(s, path, array, start);
      if (table == absent) return;
    } else if (!assignment(s, table, 1) || !line_end(s))
      return;
  }
  if (s.failure) return;
  s.container(0).end = in.size();
  if (!index_events(s, 0, 1)) return;
  s.token = {0, 0, TokenType::End, 0};
  s.scalar = {};
}

template <auto Config>
inline auto Reader<Config>::error(const state_type& s) const -> Error {
  if (!s.flat.single_pass || !s.failure) return static_cast<Error>(s.failure);
  return native_error_on_failed_stream(s);
}

template <auto Config>
HOSQ_COLD_NOINLINE inline auto Reader<Config>::native_error_on_failed_stream(
    const state_type& s) const -> Error {
  state_type indexed;
  reset(indexed, s.input);
  if (indexed.failure) return static_cast<Error>(indexed.failure);
  return static_cast<Error>(s.failure);
}

template <auto Config>
inline auto Reader<Config>::next_token_impl(state_type& s) const -> bool {
  if (s.failure) return false;
  if (s.dom_direct) {
    if (!s.started) {
      s.started = true;
      s.token = {0, 0, TokenType::ObjectBegin, 0};
      return true;
    }
    const auto in = s.input;
    reset(s, in);
    if (s.failure) return false;
    if (!next_token_impl(s)) return false;
    return next_token_impl(s);
  }
  if (s.flat.active) {
    if (!s.flat.single_pass) return flat_next(s);
    const auto last = s.token;
    if (flat_next(s) && !s.failure) return true;
    return resume_indexed_after(s, last);
  }
  if (s.cursor == s.events.size()) {
    s.current = absent;
    s.token = {s.input.size(), 0, TokenType::End, 0};
    s.scalar = {};
    return true;
  }
  const auto e = s.events[s.cursor++];
  s.current = e.node;
  const auto& node = s.nodes[e.node];
  s.scalar = node.scalar;
  s.token = node.token;
  if (e.type == TokenType::ObjectEnd || e.type == TokenType::ArrayEnd)
    s.token = {s.container(e.node).end, 0, e.type, 0};
  return true;
}

template <auto Config>
inline auto Reader<Config>::read_string_source(const state_type& s, std::string_view& output) const
    -> bool {
  output = {};
  if (s.failure) return false;
  if ((!s.flat.active && s.current == absent) || s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(detail::NativeContext::string)) {
    detail::report_reader_error(*this, s,
                                {ErrorCode::type_mismatch, s.token.offset, "expected TOML string"});
    return false;
  }
  if (s.flat.active && s.flat.is_key) {
    output = s.flat.quoted_key ? s.input.substr(s.flat.value_start, s.flat.stream_key_length + 2)
                               : s.input.substr(s.token.offset, s.token.length);
    return true;
  }
  const auto start = s.flat.active ? s.flat.value_start : [&]() -> std::size_t {
    return s.nodes[s.current].is_member ? s.member_data(s.current).source
                                        : s.nodes[s.current].payload;
  }();
  if (!s.flat.active && s.nodes[s.current].is_member && s.input[start] != '"' &&
      s.input[start] != '\'') {
    output = s.input.substr(s.token.offset, s.token.length);
    return true;
  }
  if (!s.flat.active) {
    // The index owns the canonical span; the published current token can
    // be modified by other pipeline stages. Extra terminal quotes in a
    // multiline value are included in its content span.
    const auto& token = s.nodes[s.current].token;
    const auto prefix = token.offset - start;
    const auto closing = prefix >= 3 ? 3U : 1U;
    output = s.input.substr(start, prefix + token.length + closing);
    return true;
  }
  string_codec::Cursor cursor{s.input, start};
  if (!string_codec::parse(cursor)) {
    detail::report_reader_error(*this, s, cursor.failure);
    return false;
  }
  output = s.input.substr(start, cursor.pos - start);
  return true;
}

template <auto Config>
inline auto Reader<Config>::read_string(const state_type& s, std::string& output) const -> bool {
  output.clear();
  if (s.failure) return false;
  if ((!s.flat.active && s.current == absent) || s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(detail::NativeContext::string)) {
    detail::report_reader_error(*this, s,
                                {ErrorCode::type_mismatch, s.token.offset, "expected TOML string"});
    return false;
  }
  if (s.flat.active && s.flat.is_key) {
    output.assign(s.input.substr(s.token.offset, s.token.length));
    return true;
  }
  if (!s.flat.active && s.nodes[s.current].is_member) {
    output = s.member_data(s.current).key;
    return true;
  }
  if (s.flat.single_pass && s.flat.verbatim_string) {
    output.assign(s.input.substr(s.token.offset, s.token.length));
    return true;
  }
  if (!s.flat.active && s.nodes[s.current].verbatim_string) {
    const auto& token = s.nodes[s.current].token;
    output.assign(s.input.substr(token.offset, token.length));
    return true;
  }
  const auto start = s.flat.active ? s.flat.value_start : s.nodes[s.current].payload;
  string_codec::Cursor cursor{s.input, start};
  if (!string_codec::try_basic_string(cursor, &output) && !string_codec::parse(cursor, &output)) {
    output.clear();
    detail::report_reader_error(*this, s, cursor.failure);
    return false;
  }
  return true;
}

template <auto Config>
inline auto Reader<Config>::read_semantic(const state_type& s, LocalDateValue& output) const
    -> bool {
  return read_temporal(s, output, detail::TemporalKind::date, detail::parse_local_date);
}

template <auto Config>
inline auto Reader<Config>::read_semantic(const state_type& s, LocalTimeValue& output) const
    -> bool {
  return read_temporal(s, output, detail::TemporalKind::time, detail::parse_local_time);
}

template <auto Config>
inline auto Reader<Config>::read_semantic(const state_type& s, LocalDateTimeValue& output) const
    -> bool {
  return read_temporal(s, output, detail::TemporalKind::local_datetime,
                       detail::parse_local_datetime);
}

template <auto Config>
inline auto Reader<Config>::read_semantic(const state_type& s, OffsetDateTimeValue& output) const
    -> bool {
  return read_temporal(s, output, detail::TemporalKind::offset_datetime,
                       detail::parse_offset_datetime);
}

template <auto Config>
inline auto Reader<Config>::read_semantic(const state_type& s, InstantValue& output) const -> bool {
  output = {};
  OffsetDateTimeValue offset;
  if (!read_semantic(s, offset)) return false;
  if (!detail::offset_to_instant(offset, output)) {
    detail::report_reader_error(
        *this, s,
        {ErrorCode::conversion_error, s.token.offset, "TOML date-time cannot identify an Instant"});
    return false;
  }
  return true;
}

template <auto Config>
template <class Handlers>
auto Reader<Config>::match_schema_key(state_type& s, Handlers& handlers) const -> bool {
  using Metadata = typename meta::detail::HandlerKeys<Handlers>::type;
  if (s.flat.active) {
    if (!s.flat.is_key || s.token.type != TokenType::Scalar) return false;
    if (s.flat.stream_key_index < Metadata::keys.size() &&
        s.token.offset == s.flat.stream_key_offset && s.token.length == s.flat.stream_key_length) {
      const auto schema =
          s.flat.phase == FlatPhase::root_value ? s.stream_root_keys : s.stream_row_keys;
      if (schema.size() == Metadata::keys.size() && schema.data() == Metadata::keys.data()) {
        meta::detail::NoCommit commit;
        return meta::detail::invoke_index<Metadata>(
            s.flat.stream_key_index, handlers, commit,
            std::make_index_sequence<Metadata::keys.size()>{});
      }
    }
    return meta::match(s.input.substr(s.token.offset, s.token.length), handlers);
  }
  if (s.current == absent || s.token.type != TokenType::Scalar) return false;
  const auto key = s.nodes[s.current].is_member ? std::string_view{s.member_data(s.current).key}
                                                : std::string_view{};
  return meta::match(key, handlers);
}

template <auto Config>
inline auto Reader<Config>::prepare_flat_inline_stream(state_type& s, input_type input,
                                                       std::span<const std::string_view> root_keys,
                                                       std::span<const std::string_view> row_keys,
                                                       std::string_view collection_key,
                                                       bool direct_store) const -> bool {
  if constexpr (MaxDepth < 4) return false;
  if (root_keys.size() > 64 || row_keys.size() > 64 || collection_key.empty()) return false;
  if (!finish_flat_preflight(s, input)) return false;  // UTF-8, not syntax.
  s.flat.single_pass = true;
  s.flat.direct_store = direct_store;
  s.flat.first_header = absent;
  s.stream_root_keys = root_keys;
  s.stream_row_keys = row_keys;
  s.stream_collection_key = collection_key;
  return true;
}

template <auto Config>
inline auto Reader<Config>::prepare_ordinary_stream(state_type& s, input_type input,
                                                    std::span<const std::string_view> root_keys,
                                                    std::span<const std::string_view> row_keys,
                                                    std::string_view collection_key) const -> bool {
  state_type prefix;
  prefix.input = input.substr(0, 384);
  for (unsigned i = 0; i < 4; ++i) {
    whitespace(prefix, true);
    if (at(prefix, '[') && !flat_header(prefix).empty()) return false;
    const auto key = flat_assignment(prefix);
    if (key.empty() || key == collection_key) break;
    if (!flat_scalar<false>(prefix) || !line_end(prefix)) break;
  }
  return prepare_flat_inline_stream(s, input, root_keys, row_keys, collection_key, false);
}

template <auto Config>
template <class RootKeys, class RowKeys, bool AllowQuotedKeys>
auto Reader<Config>::prepare_ordinary_stream(state_type& s, input_type input,
                                             std::string_view collection_key) const -> bool {
  if (!prepare_ordinary_stream(s, input, RootKeys::keys, RowKeys::keys, collection_key))
    return false;
  s.flat.allow_quoted_keys = AllowQuotedKeys;
  s.stream_find_root_key = stream_key_lookup<RootKeys>;
  s.stream_find_row_key = stream_key_lookup<RowKeys>;
  s.stream_collection_index = stream_key_lookup<RootKeys>(collection_key);
  return true;
}

// The bounded key set applies to one table at a time. Root assignments
// and the first array-of-tables header share the same namespace.
template <auto Config>
struct Reader<Config>::FlatKeys {
  std::array<std::string_view, 16> names{};
  std::size_t count = 0;

  [[nodiscard]] auto contains(std::string_view key) const noexcept -> bool {
    for (std::size_t i = 0; i < count; ++i)
      if (names[i] == key) return true;
    return false;
  }

  auto insert(std::string_view key) noexcept -> bool {
    if (key.empty() || count == names.size() || contains(key)) return false;
    names[count++] = key;
    return true;
  }
};

template <auto Config>
inline auto Reader<Config>::prepare_flat_document(state_type& s, input_type in) const -> bool {
  if constexpr (MaxDepth < 3) return false;
  state_type scan;
  scan.input = in;
  FlatKeys keys;
  std::string_view group;
  std::size_t first_header = absent;
  std::size_t inline_group = absent;
  for (;;) {
    whitespace(scan, true);
    if (scan.failure) return false;
    if (scan.pos == in.size()) break;
    if (at(scan, '[')) {
      if (inline_group != absent) return false;
      const auto start = scan.pos;
      const auto name = flat_header(scan);
      if (name.empty()) return false;
      if (group.empty()) {
        if (keys.contains(name)) return false;
        group = name;
        first_header = start;
      } else if (name != group) {
        return false;
      }
      keys.count = 0;
      continue;
    }

    if (!keys.insert(flat_assignment(scan))) return false;
    if (at(scan, '[')) {
      if (!group.empty() && MaxDepth < 4) return false;
      const auto start = scan.pos++;
      whitespace(scan, true);
      if (at(scan, '{')) {
        // Exactly one row group, either inline or declared with [[headers]].
        if (!group.empty() || inline_group != absent) return false;
        inline_group = start;
        if (!preflight_flat_array<true>(scan)) return false;
      } else if (!preflight_flat_array<false>(scan)) {
        return false;
      }
    } else if (!flat_scalar<false>(scan)) {
      return false;
    }
    if (!line_end(scan)) return false;
  }
  if (first_header == absent && inline_group == absent) return false;
  if (!finish_flat_preflight(s, in)) return false;
  s.flat.first_header = first_header;
  s.flat.inline_group = inline_group;
  return true;
}

template <auto Config>
inline auto Reader<Config>::finish_flat_preflight(state_type& s, input_type in) -> bool {
  if (options.check_utf8 && detail::invalid_utf8_offset(in) != in.size()) return false;
  s = {};
  s.input = in;
  s.flat.active = true;
  return true;
}

template <auto Config>
template <bool Rows>
auto Reader<Config>::preflight_flat_array(state_type& scan) -> bool {
  while (!at(scan, ']')) {
    if constexpr (Rows) {
      if (!preflight_inline_row(scan)) return false;
    } else {
      if (!flat_scalar<false>(scan)) return false;
    }
    whitespace(scan, true);
    if (at(scan, ']')) break;
    if (!at(scan, ',')) return false;
    ++scan.pos;
    whitespace(scan, true);
  }
  ++scan.pos;
  return !scan.failure;
}

template <auto Config>
inline auto Reader<Config>::preflight_inline_row(state_type& scan) -> bool {
  if (!at(scan, '{')) return false;
  ++scan.pos;
  whitespace(scan, false);
  FlatKeys keys;
  while (!at(scan, '}')) {
    if (!keys.insert(flat_assignment(scan))) return false;
    if (at(scan, '[')) {
      if constexpr (MaxDepth < 4) return false;
      ++scan.pos;
      whitespace(scan, true);
      if (!preflight_flat_array<false>(scan)) return false;
    } else if (!flat_scalar<false>(scan)) {
      return false;
    }
    whitespace(scan, false);
    if (at(scan, '}')) break;
    if (!at(scan, ',')) return false;
    ++scan.pos;
    whitespace(scan, false);
    if (at(scan, '}')) return false;
  }
  ++scan.pos;
  return true;
}

template <auto Config>
inline auto Reader<Config>::stream_collection_pending(const state_type& s) const -> bool {
  return s.flat.direct_store && s.flat.next_is_group && s.flat.phase == FlatPhase::root_value &&
         !s.failure && at(s, '[');
}

template <auto Config>
template <class Result>
auto Reader<Config>::try_read_flat_array(state_type& s, Result& out) const -> bool {
  if (s.failure || s.token.type != TokenType::ArrayBegin || s.flat.phase != FlatPhase::array_first)
    return false;
  if (s.flat.single_pass && !s.flat.direct_store && s.flat.after_array == FlatPhase::inline_member &&
      read_inline_numbers(s, out))
    return true;
  if constexpr (std::integral<typename Result::value_type>) {
    if (s.flat.direct_store) return read_flat_array_impl<true>(s, out);
    return read_flat_array_impl<false>(s, out);
  } else {
    return false;
  }
}

template <auto Config>
HOSQ_COLD_NOINLINE inline auto Reader<Config>::local_array_integer_slow(std::string_view input,
                                                                        std::size_t start)
    -> ArrayInteger {
  state_type cursor;
  cursor.input = input;
  cursor.pos = start;
  if (!parse_leaf(cursor, start)) return {};
  const auto* value = std::get_if<std::int64_t>(&cursor.scalar);
  return value == nullptr ? ArrayInteger{} : ArrayInteger{cursor.pos, *value};
}

template <auto Config>
HOSQ_COLD_NOINLINE inline auto Reader<Config>::local_array_whitespace_slow(std::string_view input,
                                                                           std::size_t start)
    -> std::size_t {
  state_type cursor;
  cursor.input = input;
  cursor.pos = start;
  whitespace(cursor, true);
  return cursor.failure ? absent : cursor.pos;
}

template <auto Config>
template <class T>
HOSQ_ALWAYS_INLINE auto Reader<Config>::try_parse_local_typed_integer(const char* first,
                                                                      const char* end,
                                                                      std::string_view input, T& out,
                                                                      const char*& parsed_end)
    -> bool {
  auto p = first;
  const bool negative = *p == '-';
  if (negative || *p == '+') ++p;
  const auto* const digits = p;
  // An int64 accumulator safely covers ten decimal digits. The
  // destination range check still rejects overflow for 32-bit output.
  constexpr auto kLocalDigits = sizeof(T) == 4 ? 10 : 9;
  std::int64_t number = 0;
  while (p < end && static_cast<unsigned>(*p - '0') <= 9 && p - digits < kLocalDigits) {
    number = number * 10 + *p++ - '0';
  }
  if (p != digits && (p - digits == 1 || *digits != '0') &&
      (p == end || reader_impl::scalar_delimiter(*p))) [[likely]] {
    if (negative) number = -number;
    if (!std::in_range<T>(number)) return false;
    out = static_cast<T>(number);
    parsed_end = p;
    return true;
  }
  const auto item = local_array_integer_slow(input, static_cast<std::size_t>(first - input.data()));
  if (item.end == absent || !std::in_range<T>(item.value)) return false;
  out = static_cast<T>(item.value);
  parsed_end = input.data() + item.end;
  return true;
}

template <auto Config>
HOSQ_ALWAYS_INLINE auto Reader<Config>::skip_local_typed_array_space(const char*& p, const char* end,
                                                                     std::string_view input)
    -> bool {
  while (p < end) {
    const char ch = *p;
    if (ch == ' ' || ch == '\t' || ch == '\n') {
      ++p;
    } else if (ch == '#' || ch == '\r') [[unlikely]] {
      const auto pos =
          local_array_whitespace_slow(input, static_cast<std::size_t>(p - input.data()));
      if (pos == absent) return false;
      p = input.data() + pos;
      break;
    } else {
      break;
    }
  }
  return p < end;
}

template <auto Config>
template <class Result>
HOSQ_ALWAYS_INLINE auto Reader<Config>::read_inline_numbers(state_type& state, Result& out) -> bool {
  using T = typename Result::value_type;
  const auto input = state.input;
  const char* p = input.data() + state.pos;
  const char* const end = input.data() + input.size();
  if (!skip_local_typed_array_space(p, end, input)) return false;
  Result parsed;
  std::array<T, 64> block{};
  std::size_t count = 0;
  const auto flush = [&]() -> void {
    parsed.insert(parsed.end(), block.data(), block.data() + count);
    count = 0;
  };
  double number{};
  while (*p != ']') {
    T val{};
    const char* parsed_end = nullptr;
    if constexpr (std::floating_point<T>) {
      if (!plain_real(p, end, number, parsed_end) || !decode::detail::lossless_float(number, val))
        return false;
    } else {
      if (!try_parse_local_typed_integer(p, end, input, val, parsed_end)) return false;
    }
    block[count++] = val;
    if (count == block.size()) flush();
    p = parsed_end;
    if (!skip_local_typed_array_space(p, end, input)) return false;
    if (*p == ']') break;
    if (*p != ',') return false;
    if (!skip_local_typed_array_space(++p, end, input)) return false;
  }
  if (count != 0) flush();
  const auto pos = static_cast<std::size_t>(p - input.data());
  state.pos = pos + 1;
  state.scalar = {};
  state.token = {pos, 0, TokenType::ArrayEnd, 0};
  state.flat.phase = FlatPhase::inline_member;
  out = std::move(parsed);
  return true;
}

template <auto Config>
template <bool Stream, class Result>
auto Reader<Config>::read_flat_array_impl(state_type& s, Result& out) const -> bool {
  using T = typename Result::value_type;
  const auto before = s.checkpoint();
  const auto decline = [&]() -> bool {
    s.rollback(before);
    return false;
  };
  Result parsed;
  std::array<T, 64> block{};
  std::size_t count = 0;
  const auto flush = [&]() -> void {
    parsed.insert(parsed.end(), block.data(), block.data() + count);
    count = 0;
  };
  whitespace(s, true);
  while (!at(s, ']')) {
    if (s.failure || s.pos == s.input.size()) return decline();
    std::int64_t value = 0;
    const bool decimal =
        Stream ? stream_decimal(s.input, s.pos, value) : flat_decimal<true>(s.input, s.pos, value);
    if (!decimal) {
      if (!flat_scalar(s)) return decline();
      const auto* integer = std::get_if<std::int64_t>(&s.scalar);
      if (integer == nullptr) return decline();
      value = *integer;
    }
    if (!std::in_range<T>(value)) return decline();
    block[count++] = static_cast<T>(value);
    if (count == block.size()) flush();
    whitespace(s, true);
    if (at(s, ']')) break;
    if (!at(s, ',')) return decline();
    ++s.pos;
    whitespace(s, true);
  }
  const auto close = s.pos++;
  if (s.flat.after_array != FlatPhase::inline_member && !line_end(s)) return decline();
  if (count != 0) flush();
  s.scalar = {};
  s.token = {close, 0, TokenType::ArrayEnd, 0};
  s.flat.phase = s.flat.after_array;
  out = std::move(parsed);
  return true;
}

template <auto Config>
template <StringLiteral Key>
auto Reader<Config>::inline_key(state_type& s, InlineKey& out) -> bool {
  constexpr auto plain = []() -> auto {
    if (Key.view().empty()) return false;
    for (unsigned char c : Key.view())
      if (!reader_impl::bare_key_char(c)) return false;
    return true;
  }();
  if constexpr (!plain) return false;
  if (!s.flat.single_pass || s.failure || !s.stream_find_row_key ||
      (s.flat.phase != FlatPhase::inline_member && s.flat.phase != FlatPhase::inline_key))
    return false;
  const auto input = s.input;
  auto pos = advance_horizontal(input, s.pos);
  if (s.flat.phase == FlatPhase::inline_member) {
    if (pos == input.size() || input[pos] != ',') return false;
    ++pos;
    pos = advance_horizontal(input, pos);
  }
  constexpr auto key = Key.view();
  const char kq = pos < input.size() ? input[pos] : 0;
  const bool quoted = kq == '"' || kq == '\'';
  if (quoted && !s.flat.allow_quoted_keys) return false;
  if (quoted) ++pos;
  const auto start = pos;
  if (!input.substr(pos).starts_with(key)) return false;
  pos += key.size();
  if (quoted) {
    if (pos == input.size() || input[pos] != kq) return false;
    ++pos;
  }
  pos = advance_horizontal(input, pos);
  if (pos == input.size() || input[pos] != '=') return false;
  ++pos;
  pos = advance_horizontal(input, pos);
  const auto index = s.stream_find_row_key(key);
  if (pos == input.size() || index >= 64 || (s.flat.seen_row & (std::uint64_t{1} << index)))
    return false;
  out = {start, pos, index};
  return true;
}

template <auto Config>
template <StringLiteral Key>
auto Reader<Config>::try_read_const_member(state_type& s) const -> bool {
  InlineKey key{};
  if (!inline_key<Key>(s, key)) return false;
  s.flat.seen_row |= std::uint64_t{1} << key.index;
  s.flat.phase = FlatPhase::inline_value;
  s.pos = key.value;
  s.token = {key.start, Key.view().size(), TokenType::Scalar,
             static_cast<std::uint8_t>(detail::NativeContext::string)};
  (void)next_token_impl(s);
  return true;
}

template <auto Config>
inline auto Reader<Config>::try_end_inline_object(state_type& s) const -> bool {
  if (s.failure || !s.flat.single_pass || s.flat.phase != FlatPhase::inline_member) return false;
  const auto pos = advance_horizontal(s.input, s.pos);
  return pos < s.input.size() && s.input[pos] == '}' && next_token_impl(s);
}

template <auto Config>
template <StringLiteral Key, class Store>
auto Reader<Config>::try_read_inline_string(state_type& s, Store&& store) const -> bool {
  InlineKey key{};
  if (!inline_key<Key>(s, key)) return false;
  if (!try_read_inline_string_value(s, key.value, std::forward<Store>(store))) return false;
  s.flat.seen_row |= std::uint64_t{1} << key.index;
  return true;
}

template <auto Config>
template <class Store>
auto Reader<Config>::try_read_matched_inline_string(state_type& s, Store&& store) const -> bool {
  // Key dispatch has already consumed and checked the member name.
  if (s.failure || !s.flat.single_pass || !s.flat.is_key ||
      s.flat.phase != FlatPhase::inline_value || s.pos >= s.input.size())
    return false;
  return try_read_inline_string_value(s, s.pos, std::forward<Store>(store));
}

template <auto Config>
template <class Store>
auto Reader<Config>::try_read_inline_string_value(state_type& s, std::size_t start, Store&& store)
    -> bool {
  const auto input = s.input;
  if (input[start] != '"' && input[start] != '\'') return false;
  string_codec::Cursor cursor{input, start};
  std::string decoded;
  constexpr bool view = std::invocable<Store, std::string_view>;
  if constexpr (view)
    if (!s.document_storage) return false;
  std::string_view plain;
  if (!string_codec::try_basic_string(cursor, &decoded, view ? &plain : nullptr) &&
      !string_codec::parse(cursor, &decoded))
    return false;
  s.flat.value_start = start;
  s.flat.is_key = false;
  s.flat.quoted_key = false;
  s.flat.verbatim_string = cursor.verbatim;
  s.flat.stream_key_index = 64;
  s.flat.phase = FlatPhase::inline_member;
  s.scalar = {};
  s.pos = cursor.pos;
  s.token = cursor.token;
  s.token.context = static_cast<std::uint8_t>(detail::NativeContext::string);
  if constexpr (view) {
    if (!plain.data()) plain = s.document_storage->keep(std::move(decoded));
    std::forward<Store>(store)(plain);
  } else {
    std::forward<Store>(store)(std::move(decoded));
  }
  return true;
}

template <auto Config>
template <class Store>
auto Reader<Config>::try_read_flat_plain_string(state_type& s, Store&& store) const -> bool {
  const bool root = s.flat.phase == FlatPhase::root_value;
  const bool member = s.flat.phase == FlatPhase::inline_value;
  if (!s.flat.active || s.flat.single_pass ||
      (!root && !member && s.flat.phase != FlatPhase::row_value) || s.pos == s.input.size())
    return false;
  const auto first = s.pos;
  const char quote = s.input[first];
  if (quote != '"' && quote != '\'') return false;
  if (s.input.size() - first >= 3 && s.input[first + 1] == quote && s.input[first + 2] == quote)
    return false;
  const auto last = s.input.find(quote, first + 1);
  if (last == std::string_view::npos) return false;
  const auto plain = s.input.substr(first + 1, last - first - 1);
  if (quote == '"' && plain.find('\\') != std::string_view::npos) return false;

  // The preflight has already checked lexical string and UTF-8 validity.
  s.pos = last + 1;
  s.flat.phase = member ? FlatPhase::inline_member : root ? FlatPhase::root_key : FlatPhase::row_key;
  s.flat.value_start = first;
  s.flat.is_key = false;
  s.scalar = {};
  s.token = {first + 1, plain.size(), TokenType::Scalar,
             static_cast<std::uint8_t>(detail::NativeContext::string)};
  const bool complete = member || line_end(s);
  if (complete) std::forward<Store>(store)(plain);
  return true;
}

template <auto Config>
inline auto Reader<Config>::flat_key(state_type& s) -> std::string_view {
  whitespace(s, false);
  const auto start = s.pos;
  while (s.pos < s.input.size()) {
    if (!reader_impl::bare_key_char(static_cast<unsigned char>(s.input[s.pos]))) break;
    ++s.pos;
  }
  s.token = {start, s.pos - start, TokenType::Scalar,
             static_cast<std::uint8_t>(detail::NativeContext::string)};
  return s.input.substr(start, s.pos - start);
}

template <auto Config>
inline auto Reader<Config>::flat_assignment(state_type& s) -> std::string_view {
  const auto key = flat_key(s);
  if (key.empty()) return {};
  whitespace(s, false);
  if (!at(s, '=')) return {};
  ++s.pos;
  whitespace(s, false);
  return key;
}

template <auto Config>
inline auto Reader<Config>::flat_header(state_type& s) -> std::string_view {
  if (!at(s, '[')) return {};
  ++s.pos;
  if (!at(s, '[')) return {};
  ++s.pos;
  const auto key = flat_key(s);
  whitespace(s, false);
  if (key.empty() || !at(s, ']')) return {};
  ++s.pos;
  if (!at(s, ']')) return {};
  ++s.pos;
  if (!line_end(s)) return {};
  return key;
}

template <auto Config>
template <bool Decode>
auto Reader<Config>::flat_decimal(std::string_view in, std::size_t& position, std::int64_t& out)
    -> bool {
  auto p = position;
  const bool negative{in[p] == '-'};
  if (negative || in[p] == '+') ++p;
  if (p == in.size()) return false;
  const auto start = p;
  if (in[p] < '0' || in[p] > '9') return false;
  std::int64_t value = 0;
  while (p < in.size() && in[p] >= '0' && in[p] <= '9') {
    if (p - start == 9) return false;
    if constexpr (Decode) value = value * 10 + in[p] - '0';
    ++p;
  }
  if ((p < in.size() && !reader_impl::scalar_delimiter(in[p])) ||
      (in[start] == '0' && p - start > 1))
    return false;
  position = p;
  if constexpr (Decode) out = negative ? -value : value;
  return true;
}

template <auto Config>
inline auto Reader<Config>::stream_decimal(std::string_view in, std::size_t& pos,
                                           std::int64_t& decoded) -> bool {
  auto p = pos;
  const bool negative = in[p] == '-';
  if (negative || in[p] == '+') ++p;
  const auto start = p;
  std::uint64_t number = 0;
  while (p < in.size() && p - start < 19 && static_cast<unsigned>(in[p] - '0') <= 9) {
    number = number * 10 + static_cast<unsigned>(in[p] - '0');
    ++p;
  }
  if (p == start || (p - start > 1 && in[start] == '0') ||
      (p < in.size() && !reader_impl::scalar_delimiter(in[p])))
    return false;
  constexpr auto positive_limit =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (number > positive_limit + negative) return false;
  decoded = static_cast<std::int64_t>(negative ? std::uint64_t{} - number : number);
  pos = p;
  return true;
}

template <auto Config>
inline auto Reader<Config>::plain_real(const char* first, const char* end, double& number,
                                       const char*& next) -> bool {
#if HOSQ_USE_FAST_FLOAT
  const char* digits = first;
  if (*digits == '+' || *digits == '-') ++digits;
  const char* mark = digits;
  while (mark != end && static_cast<unsigned>(*mark - '0') <= 9) ++mark;
  if (mark == digits || mark == end || (*mark != '.' && *mark != 'e' && *mark != 'E')) return false;
  if (*first == '+') ++first;
  const auto result = fast_float::from_chars(first, end, number, fast_float::chars_format::json);
  if (result.ec == std::errc{} &&
      (result.ptr == end || reader_impl::scalar_delimiter(*result.ptr))) {
    next = result.ptr;
    return true;
  }
#else
  (void)first;
  (void)end;
  (void)number;
  (void)next;
#endif
  return false;
}

template <auto Config>
template <bool Decode>
auto Reader<Config>::flat_scalar(state_type& s) -> bool {
  if (s.failure || s.pos == s.input.size() || at(s, '[') || at(s, '{')) return false;
  s.scalar = {};
  const auto start = s.pos;
  s.flat.value_start = start;
  std::int64_t value = 0;
  const bool decimal = Decode && s.flat.direct_store ? stream_decimal(s.input, s.pos, value)
                                                     : flat_decimal<Decode>(s.input, s.pos, value);
  if (decimal) {
    if constexpr (Decode) {
      s.scalar = value;
      scalar_token(s, start, detail::NativeContext::number);
    }
    return true;
  }
  if constexpr (Decode) {
    const auto* const data = s.input.data();
    const char* next{};
    double number{};
    if (plain_real(data + start, data + s.input.size(), number, next)) {
      s.pos = static_cast<std::size_t>(next - data);
      s.scalar = number;
      scalar_token(s, start, detail::NativeContext::number);
      return true;
    }
  }
  return parse_leaf(s, start, s.flat.single_pass ? &s.flat.verbatim_string : nullptr);
}

template <auto Config>
HOSQ_COLD_NOINLINE inline auto Reader<Config>::resume_indexed_after(state_type& s, Token last) const
    -> bool {
  state_type indexed;
  reset(indexed, s.input);
  if (indexed.failure) {
    s.failure = indexed.failure;
    return false;
  }
  // The root always is the first indexed event. An implicit parent table
  // can share its synthetic byte offset, so it is not a coordinate search.
  const bool before_root_fields = last.type == TokenType::ObjectBegin && last.offset == 0;
  std::size_t boundary = before_root_fields ? 1 : absent;
  while (!before_root_fields && next_token_impl(indexed)) {
    const auto token = indexed.token;
    if (token.type == TokenType::End) break;
    if (token.offset != last.offset || token.length != last.length || token.type != last.type ||
        token.context != last.context)
      continue;
    if (boundary != absent)
      return fail(s, ErrorCode::unsupported_feature, "ambiguous flat inline continuation boundary");
    boundary = indexed.cursor;
  }
  if (boundary == absent)
    return fail(s, ErrorCode::unsupported_feature, "flat inline continuation boundary not found");
  indexed.cursor = boundary;
  // A previously taken flat checkpoint may be restored after continuation.
  // The compact grammar metadata belongs to the borrowed input, not to the
  // current traversal representation.
  indexed.stream_root_keys = s.stream_root_keys;
  indexed.stream_row_keys = s.stream_row_keys;
  indexed.stream_collection_key = s.stream_collection_key;
  indexed.stream_find_root_key = s.stream_find_root_key;
  indexed.stream_find_row_key = s.stream_find_row_key;
  indexed.stream_collection_index = s.stream_collection_index;
  s = std::move(indexed);
  return next_token_impl(s);
}

template <auto Config>
template <class Metadata>
auto Reader<Config>::stream_key_lookup(std::string_view key) noexcept -> std::size_t {
  return meta::detail::find_index<-1, Metadata, 0, Metadata::keys.size()>(key);
}

template <auto Config>
inline auto Reader<Config>::track_stream_key(state_type& s, std::string_view key, bool root)
    -> bool {
  const auto lookup = root ? s.stream_find_root_key : s.stream_find_row_key;
  std::size_t index{};
  if (lookup != nullptr) {
    index = lookup(key);
  } else {
    // Key lists may be supplied at runtime.
    const auto keys = root ? s.stream_root_keys : s.stream_row_keys;
    const auto found = std::ranges::find(keys, key);
    index = found == keys.end() ? absent : found - keys.begin();
  }
  if (index == absent) return fail(s, ErrorCode::unknown_member, "unknown TOML stream key");
  auto& seen = root ? s.flat.seen_root : s.flat.seen_row;
  const auto bit = std::uint64_t{1} << index;
  if ((seen & bit) != 0) return fail(s, ErrorCode::duplicate_member, "duplicate TOML key");
  seen |= bit;
  if (lookup != nullptr) {
    s.flat.stream_key_index = static_cast<std::uint8_t>(index);
    s.flat.stream_key_offset = s.token.offset;
    s.flat.stream_key_length = s.token.length;
  }
  if (root)
    s.flat.next_is_group =
        lookup != nullptr ? index == s.stream_collection_index : key == s.stream_collection_key;
  return true;
}

template <auto Config>
HOSQ_ALWAYS_INLINE auto Reader<Config>::advance_horizontal(std::string_view in, std::size_t pos)
    -> std::size_t {
  while (pos < in.size() && (in[pos] == ' ' || in[pos] == '\t')) ++pos;
  return pos;
}

template <auto Config>
HOSQ_ALWAYS_INLINE auto Reader<Config>::flat_stream_assignment(state_type& s, std::size_t pos,
                                                               bool root) -> bool {
  const auto in = s.input;
  auto start = advance_horizontal(in, pos);
  const auto quote =
      s.flat.allow_quoted_keys && start < in.size() && (in[start] == '"' || in[start] == '\'')
          ? in[start++]
          : '\0';
  auto end = start;
  while (end < in.size() && reader_impl::bare_key_char(static_cast<unsigned char>(in[end]))) ++end;
  if (end == start || (quote && (end == in.size() || in[end] != quote))) return false;
  pos = advance_horizontal(in, end + (quote != 0));
  if (pos == in.size() || in[pos] != '=') return false;
  s.pos = advance_horizontal(in, pos + 1);
  s.flat.quoted_key = quote != 0;
  s.flat.value_start = start - (quote != 0);
  s.flat.stream_key_length = end - start;
  s.token = {start, end - start, TokenType::Scalar,
             static_cast<std::uint8_t>(detail::NativeContext::string)};
  return track_stream_key(s, in.substr(start, end - start), root);
}

template <auto Config>
inline auto Reader<Config>::flat_next(state_type& s) -> bool {
  const auto emit = [&](std::size_t offset, TokenType type, FlatPhase next) -> bool {
    s.token = {offset, 0, type, 0};
    s.flat.phase = next;
    return true;
  };
  s.scalar = {};
  s.flat.is_key = false;
  s.flat.quoted_key = false;
  s.flat.verbatim_string = false;
  s.flat.stream_key_index = 64;
  switch (s.flat.phase) {
    case FlatPhase::root_begin:
      return emit(0, TokenType::ObjectBegin, FlatPhase::root_key);
    case FlatPhase::root_key:
    case FlatPhase::row_key: {
      const bool root = s.flat.phase == FlatPhase::root_key;
      whitespace(s, true);
      if (root && (s.flat.single_pass || s.flat.inline_group != absent) && s.pos == s.input.size())
        return emit(s.pos, TokenType::ObjectEnd, FlatPhase::done);
      if (root && s.pos == s.flat.first_header) {
        const auto before = s.pos;
        if (flat_header(s).empty()) return false;
        s.pos = before;
        s.flat.phase = FlatPhase::group_value;
      } else if (!root && (at(s, '[') || s.pos == s.input.size())) {
        return emit(s.input.size(), TokenType::ObjectEnd, FlatPhase::row_begin);
      } else {
        if (s.flat.single_pass) {
          if (!flat_stream_assignment(s, s.pos, root)) return false;
        } else if (flat_assignment(s).empty()) {
          return false;
        }
        s.flat.phase = root ? FlatPhase::root_value : FlatPhase::row_value;
      }
      s.flat.is_key = true;
      return true;
    }
    case FlatPhase::root_value:
    case FlatPhase::row_value:
    case FlatPhase::inline_value: {
      const bool root = s.flat.phase == FlatPhase::root_value;
      const bool member = s.flat.phase == FlatPhase::inline_value;
      const auto next = member ? FlatPhase::inline_member
                        : root ? FlatPhase::root_key
                               : FlatPhase::row_key;
      if (at(s, '[')) {
        if (root && (s.pos == s.flat.inline_group || (s.flat.single_pass && s.flat.next_is_group)))
          return emit(s.pos++, TokenType::ArrayBegin, FlatPhase::inline_first);
        s.flat.after_array = next;
        return emit(s.pos++, TokenType::ArrayBegin, FlatPhase::array_first);
      }
      s.flat.phase = next;
      return flat_scalar(s) && (member || line_end(s));
    }
    case FlatPhase::group_value:
      return emit(s.pos, TokenType::ArrayBegin, FlatPhase::row_begin);
    case FlatPhase::row_begin: {
      whitespace(s, true);
      if (s.pos == s.input.size()) return emit(s.pos, TokenType::ArrayEnd, FlatPhase::root_end);
      const auto start = s.pos;
      if (flat_header(s).empty()) return false;
      return emit(start, TokenType::ObjectBegin, FlatPhase::row_key);
    }
    case FlatPhase::inline_first:
    case FlatPhase::inline_tail:
    case FlatPhase::array_first:
    case FlatPhase::array_tail: {
      const auto phase = s.flat.phase;
      const bool rows = phase == FlatPhase::inline_first || phase == FlatPhase::inline_tail;
      const bool tail = phase == FlatPhase::inline_tail || phase == FlatPhase::array_tail;
      whitespace(s, true);
      if (tail && !at(s, ']')) {
        if (!at(s, ',')) return false;
        ++s.pos;
        whitespace(s, true);
      }
      if (at(s, ']')) {
        const auto close = s.pos++;
        const auto next = rows ? FlatPhase::root_key : s.flat.after_array;
        return (next == FlatPhase::inline_member || line_end(s)) &&
               emit(close, TokenType::ArrayEnd, next);
      }
      if (!rows) {
        s.flat.phase = FlatPhase::array_tail;
        return flat_scalar(s);
      }
      if (!at(s, '{')) return false;
      s.flat.seen_row = 0;
      return emit(s.pos++, TokenType::ObjectBegin, FlatPhase::inline_key);
    }
    case FlatPhase::inline_key:
    case FlatPhase::inline_member: {
      const auto in = s.input;
      auto pos = advance_horizontal(in, s.pos);
      if (pos == in.size()) return false;
      if (in[pos] == '}') {
        s.pos = pos + 1;
        return emit(pos, TokenType::ObjectEnd, FlatPhase::inline_tail);
      }
      if (s.flat.phase == FlatPhase::inline_member) {
        if (in[pos] != ',') return false;
        ++pos;
      }
      if (s.flat.single_pass) {
        if (!flat_stream_assignment(s, pos, false)) return false;
      } else {
        s.pos = pos;
        if (flat_assignment(s).empty()) return false;
      }
      s.flat.phase = FlatPhase::inline_value;
      s.flat.is_key = true;
      return true;
    }
    case FlatPhase::root_end:
      return emit(s.input.size(), TokenType::ObjectEnd, FlatPhase::done);
    case FlatPhase::done:
      return emit(s.input.size(), TokenType::End, FlatPhase::done);
  }
  return false;
}

template <auto Config>
template <class Value, class Parse>
auto Reader<Config>::read_temporal(const state_type& s, Value& output, detail::TemporalKind kind,
                                   Parse parse) const -> bool {
  output = {};
  if (s.failure) return false;
  if ((!s.flat.active && s.current == absent) || s.token.type != TokenType::Scalar ||
      s.token.context != static_cast<std::uint8_t>(detail::NativeContext::datetime)) {
    detail::report_reader_error(
        *this, s, {ErrorCode::type_mismatch, s.token.offset, "expected native TOML date/time"});
    return false;
  }
  if ((!s.flat.active && s.current >= s.nodes.size()) || s.token.offset > s.input.size() ||
      s.token.length > s.input.size() - s.token.offset) {
    detail::report_reader_error(
        *this, s, {ErrorCode::invalid_state, s.token.offset, "invalid TOML date/time token span"});
    return false;
  }
  const auto text = s.input.substr(s.token.offset, s.token.length);
  if (detail::classify_temporal(text) != kind) {
    detail::report_reader_error(
        *this, s,
        {ErrorCode::type_mismatch, s.token.offset, "TOML date/time category does not match schema"});
    return false;
  }
  Value parsed;
  if (!parse(text, parsed)) {
    detail::report_reader_error(*this, s,
                                {ErrorCode::conversion_error, s.token.offset,
                                 "TOML date/time is not representable without loss"});
    return false;
  }
  output = parsed;
  return true;
}

template <auto Config>
inline auto Reader<Config>::at(const state_type& s, char c) -> bool {
  return s.pos < s.input.size() && s.input[s.pos] == c;
}

template <auto Config>
inline auto Reader<Config>::make_container(state_type& s, TokenType type, std::size_t offset)
    -> std::size_t {
  Node node;
  node.token = {offset, 0, type, 0};
  node.payload = s.containers.size();
  s.containers.emplace_back().end = s.input.size();
  s.nodes.push_back(node);
  return s.nodes.size() - 1;
}

template <auto Config>
inline void Reader<Config>::append_child(state_type& s, std::size_t parent, std::size_t child) {
  auto& p = s.container(parent);
  if (p.last_child == absent)
    p.first_child = child;
  else
    s.nodes[p.last_child].next_sibling = child;
  p.last_child = child;
  ++p.child_count;
}

template <auto Config>
inline auto Reader<Config>::hash_key(std::string_view name) noexcept -> std::size_t {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : name) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return static_cast<std::size_t>(h);
}

template <auto Config>
inline void Reader<Config>::index_insert(const state_type& s, std::vector<std::size_t>& idx,
                                         std::size_t id) noexcept {
  const std::size_t mask = idx.size() - 1;
  std::size_t slot = hash_key(s.member_data(id).key) & mask;
  while (idx[slot] != absent) slot = (slot + 1) & mask;
  idx[slot] = id;
}

template <auto Config>
inline void Reader<Config>::rebuild_index(state_type& s, std::size_t object, std::size_t buckets) {
  auto& table = s.container(object);
  if (table.child_index == absent) {
    table.child_index = s.child_indices.size();
    s.child_indices.emplace_back();
  }
  auto& idx = s.child_indices[table.child_index];
  idx.assign(buckets, absent);
  for (auto id = table.first_child; id != absent; id = s.nodes[id].next_sibling)
    index_insert(s, idx, id);
}

template <auto Config>
inline auto Reader<Config>::member(const state_type& s, std::size_t object, std::string_view name)
    -> std::size_t {
  const auto& node = s.container(object);
  if (node.child_index != absent) {
    const auto& idx = s.child_indices[node.child_index];
    const std::size_t mask = idx.size() - 1;
    std::size_t slot = hash_key(name) & mask;
    while (true) {
      const auto key = idx[slot];
      if (key == absent) return absent;
      if (s.member_data(key).key == name) return key;
      slot = (slot + 1) & mask;
    }
  }
  for (auto key = node.first_child; key != absent; key = s.nodes[key].next_sibling)
    if (s.member_data(key).key == name) return key;
  return absent;
}

template <auto Config>
inline auto Reader<Config>::attach(state_type& s, std::size_t object, const KeyPart& key,
                                   std::size_t value) -> std::size_t {
  Node node;
  node.token = key.token;
  node.payload = s.members.size();
  node.is_member = true;
  s.members.push_back({key.name, key.source, value});
  const auto id = s.nodes.size();
  s.nodes.push_back(node);
  append_child(s, object, id);
  const auto& obj = s.container(object);
  if (obj.child_index != absent) {
    auto& idx = s.child_indices[obj.child_index];
    if (obj.child_count * 2 > idx.size()) {
      rebuild_index(s, object, idx.size() * 2);
    } else {
      index_insert(s, idx, id);
    }
  } else if (obj.child_count >= kIndexThreshold) {
    rebuild_index(s, object, kIndexThreshold * 2);
  }
  return id;
}

template <auto Config>
inline auto Reader<Config>::table_child(state_type& s, std::size_t parent, const KeyPart& key,
                                        bool dotted) -> std::size_t {
  if (s.container(parent).sealed) {
    fail(s, ErrorCode::duplicate_member, "cannot extend inline TOML table");
    return absent;
  }
  const auto k = member(s, parent, key.name);
  if (k == absent) {
    const auto child = make_container(s, TokenType::ObjectBegin, key.token.offset);
    s.container(child).defined = dotted;
    attach(s, parent, key, child);
    return child;
  }
  auto child = s.member_data(k).value;
  if (!dotted && s.nodes[child].token.type == TokenType::ArrayBegin &&
      s.container(child).array_of_tables)
    child = s.container(child).last_child;
  if (s.nodes[child].token.type != TokenType::ObjectBegin || s.container(child).sealed) {
    fail(s, ErrorCode::duplicate_member, "TOML table conflicts with existing value");
    return absent;
  }
  if (dotted && s.container(child).explicit_header) {
    fail(s, ErrorCode::duplicate_member, "dotted key cannot extend explicitly declared TOML table");
    return absent;
  }
  if (dotted) s.container(child).defined = true;
  return child;
}

template <auto Config>
inline auto Reader<Config>::declare_table(state_type& s, const KeyPath& path, bool array,
                                          std::size_t start) -> std::size_t {
  std::size_t parent = 0;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    parent = table_child(s, parent, path[i], false);
    if (parent == absent) return absent;
  }
  if (s.container(parent).sealed) {
    fail(s, ErrorCode::duplicate_member, "cannot extend inline TOML table");
    return absent;
  }
  const auto& last = path.back();
  const auto key = member(s, parent, last.name);
  std::size_t value{};
  if (key == absent) {
    value = make_container(s, array ? TokenType::ArrayBegin : TokenType::ObjectBegin, start);
    attach(s, parent, last, value);
    s.container(value).array_of_tables = array;
  } else {
    value = s.member_data(key).value;
    if (array) {
      if (s.nodes[value].token.type != TokenType::ArrayBegin ||
          !s.container(value).array_of_tables) {
        fail(s, ErrorCode::duplicate_member, "array table conflicts with TOML value");
        return absent;
      }
    } else if (s.nodes[value].token.type != TokenType::ObjectBegin || s.container(value).defined ||
               s.container(value).sealed) {
      fail(s, ErrorCode::duplicate_member, "duplicate TOML table");
      return absent;
    }
  }
  if (array) {
    const auto child = make_container(s, TokenType::ObjectBegin, start);
    s.container(child).defined = true;
    s.container(child).explicit_header = true;
    append_child(s, value, child);
    return child;
  }
  s.container(value).defined = true;
  s.container(value).explicit_header = true;
  return value;
}

template <auto Config>
inline auto Reader<Config>::assignment(state_type& s, std::size_t object, std::size_t depth)
    -> bool {
  KeyPath path;
  if (!key_path(s, path)) return false;
  if (!at(s, '=')) return fail(s, ErrorCode::unexpected_token, "expected TOML equals");
  ++s.pos;
  whitespace(s, false);
  const auto value = parse_value(s, depth + 1);
  if (value == absent) return false;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    object = table_child(s, object, path[i], true);
    if (object == absent) return false;
  }
  if (s.container(object).sealed || member(s, object, path.back().name) != absent)
    return fail(s, ErrorCode::duplicate_member, "duplicate TOML key");
  attach(s, object, path.back(), value);
  return true;
}

template <auto Config>
inline auto Reader<Config>::index_events(state_type& s, std::size_t node, std::size_t depth)
    -> bool {
  const auto type = s.nodes[node].token.type;
  const bool object = type == TokenType::ObjectBegin;
  const bool container = object || type == TokenType::ArrayBegin;
  if (container && depth > MaxDepth)
    return fail(s, ErrorCode::depth_limit_exceeded, "TOML container depth");
  s.events.push_back({node, type});
  if (!container) return true;
  for (auto child = s.container(node).first_child; child != absent;
       child = s.nodes[child].next_sibling) {
    if (object) {
      s.events.push_back({child, TokenType::Scalar});
      if (!index_events(s, s.member_data(child).value, depth + 1)) return false;
    } else if (!index_events(s, child, depth + 1))
      return false;
  }
  s.events.push_back({node, object ? TokenType::ObjectEnd : TokenType::ArrayEnd});
  return true;
}

template <auto Config>
inline void Reader<Config>::whitespace(state_type& s, bool lines) {
  while (s.pos < s.input.size()) {
    const char c = s.input[s.pos];
    if (c == ' ' || c == '\t' || (lines && c == '\n'))
      ++s.pos;
    else if (lines && c == '\r') {
      ++s.pos;
      if (!at(s, '\n')) {
        fail(s, ErrorCode::invalid_token, "bare TOML carriage return");
        return;
      }
      ++s.pos;
    } else if (lines && c == '#') {
      if (!comment(s)) return;
    } else
      break;
  }
}

template <auto Config>
inline auto Reader<Config>::comment(state_type& s) -> bool {
  while (s.pos < s.input.size() && !at(s, '\n') && !at(s, '\r')) {
    const auto b = static_cast<unsigned char>(s.input[s.pos++]);
    if ((b < 0x20 && b != '\t') || b == 0x7f)
      return fail(s, ErrorCode::invalid_token, "control byte in TOML comment");
  }
  return true;
}

template <auto Config>
inline auto Reader<Config>::line_end(state_type& s) -> bool {
  whitespace(s, false);
  if (at(s, '#') && !comment(s)) return false;
  if (s.pos == s.input.size()) return true;
  if (at(s, '\r')) {
    ++s.pos;
    if (!at(s, '\n')) return fail(s, ErrorCode::invalid_token, "bare TOML carriage return");
  }
  if (!at(s, '\n')) return fail(s, ErrorCode::unexpected_token, "expected TOML line end");
  ++s.pos;
  return true;
}

template <auto Config>
inline auto Reader<Config>::string(state_type& s, std::string* decoded, bool is_key, bool* verbatim)
    -> bool {
  string_codec::Cursor cursor{s.input, s.pos};
  const bool valid = string_codec::try_basic_string(cursor, decoded) ||
                     string_codec::parse(cursor, decoded, is_key);
  s.pos = cursor.pos;
  if (!valid) return fail(s, cursor.failure.code, cursor.failure.detail);
  if (verbatim != nullptr) *verbatim = cursor.verbatim;
  s.token = cursor.token;
  s.token.context = static_cast<std::uint8_t>(detail::NativeContext::string);
  return true;
}

template <auto Config>
inline auto Reader<Config>::key_path(state_type& s, KeyPath& parts) -> bool {
  for (;;) {
    whitespace(s, false);
    if (s.failure) return false;
    KeyPart part;
    part.source = s.pos;
    if (at(s, '"') || at(s, '\'')) {
      if (!string(s, &part.name, true)) return false;
      part.token = s.token;
    } else {
      const auto start = s.pos;
      while (s.pos < s.input.size() &&
             reader_impl::bare_key_char(static_cast<unsigned char>(s.input[s.pos])))
        ++s.pos;
      if (start == s.pos) return fail(s, ErrorCode::invalid_token, "invalid TOML key");
      part.token = {start, s.pos - start, TokenType::Scalar,
                    static_cast<std::uint8_t>(detail::NativeContext::string)};
      part.name = s.input.substr(start, s.pos - start);
    }
    parts.push_back(std::move(part));
    whitespace(s, false);
    if (!at(s, '.')) return true;
    ++s.pos;
  }
}

namespace reader_impl {

inline auto number_form(std::string_view text) -> int {
  std::size_t pos = 0;
  auto digit = [](char c, int base) -> auto {
    int value = -1;
    if (c >= '0' && c <= '9')
      value = c - '0';
    else if (c >= 'a' && c <= 'f')
      value = c - 'a' + 10;
    else if (c >= 'A' && c <= 'F')
      value = c - 'A' + 10;
    return value >= 0 && value < base;
  };
  auto digits = [&](int base) -> auto {
    if (pos >= text.size() || !digit(text[pos], base)) return false;
    ++pos;
    while (pos < text.size()) {
      if (digit(text[pos], base))
        ++pos;
      else if (text[pos] == '_') {
        ++pos;
        if (pos >= text.size() || !digit(text[pos], base)) return false;
        ++pos;
      } else
        break;
    }
    return true;
  };
  if (text.size() >= 2 && text[0] == '0') {
    const int base = text[1] == 'x' ? 16 : text[1] == 'o' ? 8 : text[1] == 'b' ? 2 : 0;
    if (base) {
      pos = 2;
      return digits(base) && pos == text.size() ? base : 0;
    }
  }
  if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
  if (pos >= text.size()) return 0;
  if (text[pos] == '0')
    ++pos;
  else if (!digits(10))
    return 0;
  if (pos == text.size()) return 10;
  bool floating = false;
  if (text[pos] == '.') {
    ++pos;
    floating = true;
    if (!digits(10)) return 0;
  }
  if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
    ++pos;
    floating = true;
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
    if (!digits(10)) return 0;
  }
  return floating && pos == text.size() ? -10 : 0;
}

// Share the full lexical rules for grouped digits, non-decimal integers
// and special values between the indexed reader and direct DOM capture.
template <class Scalar, class Fail>
inline auto parse_number_literal(std::string_view raw, Scalar& out, Fail fail) -> bool {
  const int form = number_form(raw);
  // Even a 63-bit binary integer with separators fits in this buffer.
  std::array<char, 128> digits_buf{};
  std::string clean_buf;
  std::string_view clean = raw;
  if (raw.find('_') != std::string_view::npos) {
    auto* dst = digits_buf.data();
    if (raw.size() > digits_buf.size()) {
      clean_buf.resize(raw.size());
      dst = clean_buf.data();
    }
    std::size_t n = 0;
    for (char c : raw)
      if (c != '_') dst[n++] = c;
    clean = {dst, n};
  }
  if (form > 0) {
    std::string_view digits = clean;
    if (form != 10)
      digits.remove_prefix(2);
    else if (!digits.empty() && digits[0] == '+')
      digits.remove_prefix(1);
    std::int64_t number = 0;
    const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), number, form);
    if (result.ec == std::errc::result_out_of_range) {
      fail(ErrorCode::out_of_range, "TOML integer exceeds int64");
      return false;
    }
    if (result.ec != std::errc{} || result.ptr != digits.data() + digits.size()) {
      fail(ErrorCode::invalid_number, "invalid TOML integer");
      return false;
    }
    out = number;
  } else if (raw == "inf" || raw == "+inf" || raw == "-inf" || raw == "nan" || raw == "+nan" ||
             raw == "-nan") {
    out = raw.ends_with("nan") ? std::numeric_limits<double>::quiet_NaN()
                               : (raw.front() == '-' ? -std::numeric_limits<double>::infinity()
                                                     : std::numeric_limits<double>::infinity());
  } else if (form == -10) {
    std::string_view digits = clean;
    if (digits[0] == '+') digits.remove_prefix(1);
    double number = 0;
    const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), number);
    if (result.ec == std::errc::result_out_of_range) {
      fail(ErrorCode::out_of_range, "TOML float out of range");
      return false;
    }
    if (result.ec != std::errc{} || result.ptr != digits.data() + digits.size()) {
      fail(ErrorCode::invalid_number, "invalid TOML float");
      return false;
    }
    out = number;
  } else {
    fail(ErrorCode::invalid_number, "invalid TOML value");
    return false;
  }
  return true;
}

}  // namespace reader_impl

template <auto Config>
inline auto Reader<Config>::datetime(std::string_view text) -> bool {
  auto digits = [&](std::size_t pos, std::size_t n) -> int {
    if (pos > text.size() || n > text.size() - pos) return -1;
    int value = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const char c = text[pos + i];
      if (c < '0' || c > '9') return -1;
      value = value * 10 + c - '0';
    }
    return value;
  };
  std::size_t pos = 0;
  const bool date = text.size() >= 10 && text[4] == '-' && text[7] == '-';
  if (date) {
    const int year = digits(0, 4), month = digits(5, 2), day = digits(8, 2);
    if (year < 0 || month < 1 || month > 12 || day < 1) return false;
    constexpr std::array<int, 12> days = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    if (day > days[month - 1] + (month == 2 && leap)) return false;
    if (text.size() == 10) return true;
    if (text[10] != 'T' && text[10] != 't' && text[10] != ' ') return false;
    pos = 11;
  }
  if (text.size() - pos < 8 || text[pos + 2] != ':' || text[pos + 5] != ':') return false;
  const int hour = digits(pos, 2), minute = digits(pos + 3, 2), second = digits(pos + 6, 2);
  if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 60) return false;
  pos += 8;
  if (pos < text.size() && text[pos] == '.') {
    ++pos;
    const auto start = pos;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
    if (pos == start) return false;
  }
  if (pos == text.size()) return true;
  if (!date) return false;
  if (text[pos] == 'Z' || text[pos] == 'z') return pos + 1 == text.size();
  if ((text[pos] != '+' && text[pos] != '-') || text.size() - pos != 6 || text[pos + 3] != ':')
    return false;
  const int offset_hour = digits(pos + 1, 2), offset_minute = digits(pos + 4, 2);
  return offset_hour >= 0 && offset_hour <= 23 && offset_minute >= 0 && offset_minute <= 59;
}

template <auto Config>
inline auto Reader<Config>::plain_decimal(std::string_view text, std::int64_t& number) -> bool {
  if (text.empty()) return false;
  auto digits = text;
  if (text[0] == '+' || text[0] == '-') digits.remove_prefix(1);
  if (digits.empty() || digits[0] < '0' || digits[0] > '9' ||
      (digits[0] == '0' && digits.size() != 1))
    return false;
  if (text[0] == '+') text.remove_prefix(1);
  const auto* first = text.data();
  const auto* end = first + text.size();
  const auto result = std::from_chars(first, end, number);
  return result.ec == std::errc{} && result.ptr == end;
}

template <auto Config>
inline auto Reader<Config>::parse_leaf(state_type& s, std::size_t start, bool* verbatim) -> bool {
  using C = detail::NativeContext;
  if (at(s, '"') || at(s, '\'')) {
    if (!string(s, nullptr, false, verbatim)) return false;
  } else {
    while (s.pos < s.input.size() && !reader_impl::scalar_delimiter(s.input[s.pos])) ++s.pos;
    auto raw = s.input.substr(start, s.pos - start);
    // RFC 3339 permits a single space between a full date and its time.
    if (raw.size() == 10 && raw[4] == '-' && raw[7] == '-' && at(s, ' ') &&
        s.input.size() - s.pos >= 9 && s.input[s.pos + 3] == ':') {
      ++s.pos;
      while (s.pos < s.input.size() && !reader_impl::scalar_delimiter(s.input[s.pos])) ++s.pos;
      raw = s.input.substr(start, s.pos - start);
    }
    std::int64_t decimal = 0;
    if (plain_decimal(raw, decimal)) {
      s.scalar = decimal;
      scalar_token(s, start, C::number);
    } else if (raw == "true" || raw == "false") {
      s.scalar = raw == "true";
      scalar_token(s, start, C::boolean);
    } else if ((raw.size() >= 10 && raw[4] == '-' && raw[7] == '-') ||
               raw.find(':') != std::string_view::npos) {
      if (!datetime(raw)) {
        fail(s, ErrorCode::invalid_token, "invalid TOML date/time");
        return false;
      }
      scalar_token(s, start, C::datetime);
    } else {
      if (!reader_impl::parse_number_literal(
              raw, s.scalar,
              [&](ErrorCode code, std::string_view why) -> void { fail(s, code, why); }))
        return false;
      scalar_token(s, start, C::number);
    }
  }
  return true;
}

template <auto Config>
inline auto Reader<Config>::parse_value(state_type& s, std::size_t depth) -> std::size_t {
  whitespace(s, false);
  s.scalar = {};
  if (s.pos == s.input.size()) {
    fail(s, ErrorCode::unexpected_eof, "missing TOML value");
    return absent;
  }
  const auto start = s.pos;
  if (at(s, '[') || at(s, '{')) {
    if (depth > MaxDepth) {
      fail(s, ErrorCode::depth_limit_exceeded, "TOML container depth");
      return absent;
    }
    const bool array = at(s, '[');
    const char close = array ? ']' : '}';
    ++s.pos;
    const auto node =
        make_container(s, array ? TokenType::ArrayBegin : TokenType::ObjectBegin, start);
    whitespace(s, array);
    if (s.failure) return absent;
    while (!at(s, close)) {
      if (array) {
        const auto child = parse_value(s, depth + 1);
        if (child == absent) return absent;
        append_child(s, node, child);
      } else if (!assignment(s, node, depth))
        return absent;
      whitespace(s, array);
      if (s.failure) return absent;
      if (at(s, close)) break;
      if (!at(s, ',')) {
        fail(s, ErrorCode::unexpected_token, "expected TOML comma");
        return absent;
      }
      ++s.pos;
      whitespace(s, array);
      if (s.failure) return absent;
      if (!array && at(s, close)) {
        fail(s, ErrorCode::unexpected_token, "inline table trailing comma");
        return absent;
      }
    }
    s.container(node).end = s.pos++;
    if (!array)
      for (std::size_t i = node; i < s.nodes.size(); ++i)
        if (s.nodes[i].token.type == TokenType::ObjectBegin) s.container(i).sealed = true;
    return node;
  }
  bool verbatim = false;
  if (!parse_leaf(s, start, &verbatim)) return absent;
  Node node;
  node.verbatim_string = verbatim;
  node.token = s.token;
  node.scalar = s.scalar;
  node.payload = start;
  s.nodes.push_back(std::move(node));
  return s.nodes.size() - 1;
}

}  // namespace hosq::toml

namespace hosq::detail {

template <auto N>
template <class State>
auto ReaderErrorAccess<toml::Reader<N>>::get(const toml::Reader<N>&, const State& state)
    -> ErrorState {
  return {state.failure.code};
}

template <auto N>
template <class State>
void ReaderErrorAccess<toml::Reader<N>>::report(const toml::Reader<N>&, const State& state,
                                                ErrorInfo error) {
  if (state.failure.is_ok()) state.failure = error;
}

}  // namespace hosq::detail

namespace hosq::ext {

template <auto N>
template <class View, class Context, class T>
auto DecodeSemanticScalar<toml::Reader<N>>::operator()(const View&, const Context& ctx,
                                                       T& output) const -> bool {
  if constexpr (requires { ctx.reader().read_semantic(ctx.reader_state(), output); }) {
    return ctx.reader().read_semantic(ctx.reader_state(), output);
  } else if constexpr (std::same_as<T, std::string>) {
    return ctx.reader().read_string(ctx.reader_state(), output);
  } else {
    detail::report_reader_error(
        ctx.reader(), ctx.reader_state(),
        {ErrorCode::unsupported_type, ctx.reader().current_token(ctx.reader_state()).offset,
         "this format has no codec for this scalar type"});
    return false;
  }
}

template <auto N>
template <class T, bool Floating, class Context>
auto DecodeSemanticScalar<toml::Reader<N>>::decode_typed_number(const ScalarView&,
                                                                const Context& ctx, T& out) const
    -> bool {
  if constexpr (!Floating) {
    const auto& s = ctx.reader_state();
    if (s.failure || !s.flat.active || s.token.type != TokenType::Scalar ||
        s.token.context != static_cast<std::uint8_t>(detail::NativeContext::number))
      return false;
    const auto* value = std::get_if<std::int64_t>(&s.scalar);
    if (value == nullptr || !std::in_range<T>(*value)) return false;
    out = static_cast<T>(*value);
    return true;
  } else {
    const auto& s = ctx.reader_state();
    if (s.failure || !s.flat.active || s.token.type != TokenType::Scalar ||
        s.token.context != static_cast<std::uint8_t>(detail::NativeContext::number))
      return false;
    const auto* value = std::get_if<double>(&s.scalar);
    return value && decode::detail::lossless_float(*value, out);
  }
}

template <auto N>
template <class Elem, class Result>
auto DecodeSemanticScalar<toml::Reader<N>>::try_read_typed_array(Reader& reader,
                                                                 typename Reader::state_type& s,
                                                                 Result& out) -> bool {
  using Info = detail::TypedNumScalarPipeInfo<typename Elem::decoder_type>;
  if constexpr (Info::value) {
    using T = typename Info::elem_type;
    if (s.flat.active) return reader.try_read_flat_array(s, out);
    if constexpr (!Info::floating) {
      if (s.failure || s.current >= s.nodes.size() || s.token.type != TokenType::ArrayBegin)
        return false;
      const auto& node = s.container(s.current);
      Result parsed;
      parsed.reserve(node.child_count);
      constexpr auto end = std::numeric_limits<std::size_t>::max();
      for (auto id = node.first_child; id != end; id = s.nodes[id].next_sibling) {
        const auto* number = std::get_if<std::int64_t>(&s.nodes[id].scalar);
        if (number == nullptr || !std::in_range<T>(*number)) return false;
        parsed.push_back(static_cast<T>(*number));
      }
      // Scalar children occupy exactly one event each. Leave the cursor on
      // the closing token, as the generic element loop would.
      s.cursor += node.child_count;
      (void)reader.next_token(s);
      out = std::move(parsed);
      return true;
    }
  }
  return false;
}

// Opt in only constant unordered fields with exact built-in value pipelines.
// In particular, cursor-observing callbacks never see the replay state.
template <class T>
struct TomlFlatCollection : std::false_type {};

template <auto Scan, auto Collect, auto Store>
struct TomlFlatCollection<Pipeline<Scan, Collect, Store>> {
  static constexpr bool preflight_table_arrays = true;

  template <class C>
  struct CollectInfo : std::false_type {};

  template <auto P>
  struct CollectInfo<decode::detail::CollectImpl<P>> {
    using C = decode::detail::CollectImpl<P>;
    using row = typename C::container_type::value_type;
    static constexpr bool value = []() -> bool {
      if constexpr (detail::AsNamedEntryTupleT<row>)
        return std::same_as<typename C::pipeline_type,
                            std::remove_cvref_t<decltype(scan::object | decode::to<row>)>>;
      return false;
    }();
  };

  using info = CollectInfo<std::remove_cvref_t<decltype(Collect)>>;
  static constexpr bool value =
      std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanArray> &&
      std::same_as<std::remove_cvref_t<decltype(Store)>, store::detail::AssignImpl> && info::value;
};

// Recognize an array of projected rows and leave the store to the field.
template <auto Array, auto Store>
struct TomlFlatCollection<Pipeline<Array, Store>> {
  static constexpr bool preflight_table_arrays = false;

  template <class>
  struct TypedInfo : std::false_type {};

  template <class E>
  struct TypedInfo<decode::detail::TypedArrayImpl<E>> {
    using row = typename E::storage_type;
    static constexpr bool value = []() -> auto {
      if constexpr (detail::ObjectSchemaT<row>)
        return std::same_as<
            typename E::decoder_type,
            std::remove_cvref_t<decltype(scan::object | decode::to<row> | store::assign)>>;
      else
        return false;
    }();
  };

  template <class E>
  struct TypedInfo<decode::detail::SpanImpl<E>> : TypedInfo<decode::detail::TypedArrayImpl<E>> {};

  using info = TypedInfo<std::remove_cvref_t<decltype(Array)>>;
  static constexpr bool value =
      info::value && std::same_as<std::remove_cvref_t<decltype(Store)>, store::detail::OnceImpl>;
};

template <class Pipe>
inline constexpr bool toml_flat_builtin =
    detail::document_text<Pipe> || detail::DocumentArray<Pipe>::value ||
    detail::IsOwnedTypedStringPipeline<Pipe>::value ||
    detail::TypedNumArrayPipelineInfo<Pipe>::value || detail::TypedNumScalarPipeInfo<Pipe>::value ||
    std::same_as<
        Pipe, std::remove_cvref_t<decltype(scan::scalar | decode::typed_boolean | store::once)>> ||
    std::same_as<Pipe, std::remove_cvref_t<decltype(scan::scalar | decode::detail::number<double> |
                                                    store::assign)>>;

template <class Pipe>
struct TomlFlatOnce : std::false_type {};

template <auto S, auto N>
struct TomlFlatOnce<Pipeline<S, N, store::detail::OnceImpl{}>>
    : std::bool_constant<
          detail::TypedNumScalarPipeInfo<Pipeline<S, N, store::detail::AssignImpl{}>>::value> {};

template <class Field, bool Root>
consteval auto toml_flat_field() -> bool {
  using E = std::remove_cvref_t<Field>;
  if constexpr (detail::ConstKeyEntryT<E> && !detail::has_field_aliases_v<E>) {
    using P = typename E::value_type::decoder_type;
    if constexpr (Root && TomlFlatCollection<P>::value) {
      using Row = typename TomlFlatCollection<P>::info::row;
      using Tuple = decltype(detail::as_tuple(std::declval<Row&>()));
      return []<class... RowField>(std::tuple<RowField...>*) -> bool {
        return (toml_flat_field<RowField, false>() && ...);
      }(static_cast<Tuple*>(nullptr));
    }
    return toml_flat_builtin<P> || TomlFlatOnce<P>::value;
  }
  return false;
}

template <class Field>
consteval auto toml_flat_collection_field() -> bool {
  using E = std::remove_cvref_t<Field>;
  if constexpr (detail::ConstKeyEntryT<E>) {
    return TomlFlatCollection<typename E::value_type::decoder_type>::value;
  }
  return false;
}

template <class T>
consteval auto toml_flat_schema() -> bool {
  if constexpr (detail::ObjectSchemaT<T>) {
    using Tuple = decltype(detail::as_tuple(std::declval<T&>()));
    return []<class... Field>(std::tuple<Field...>*) -> bool {
      return (toml_flat_collection_field<Field>() || ...) && (toml_flat_field<Field, true>() && ...);
    }(static_cast<Tuple*>(nullptr));
  }
  return false;
}

namespace toml_direct_detail {

// Only a schema with a single table array fits the streaming cursor.
// Its root and row key masks are independent and each has 64 bits.
template <class Tuple>
struct StreamFields;

template <class... Field>
struct StreamFields<std::tuple<Field...>> {
  using keys = meta::detail::KeyMetadata<std::remove_cvref_t<Field>::key_literal...>;
  static constexpr bool fits = sizeof...(Field) <= 64;
  static constexpr std::array<bool, sizeof...(Field)> groups{toml_flat_collection_field<Field>()...};
};

}  // namespace toml_direct_detail

template <auto N>
template <class T>
  requires(toml_flat_schema<T>())
auto EntryInput<toml::Reader<N>>::prepare_document(Reader& reader, typename Reader::state_type& s,
                                                   std::string_view in) const -> bool {
  using Fields = decltype(detail::as_tuple(std::declval<T&>()));
  using Root = toml_direct_detail::StreamFields<Fields>;
  constexpr auto& groups = Root::groups;
  if constexpr (!Root::fits || std::count(groups.begin(), groups.end(), true) != 1) {
    return false;
  } else {
    constexpr auto index = std::find(groups.begin(), groups.end(), true) - groups.begin();
    using Field = std::remove_cvref_t<std::tuple_element_t<index, Fields>>;
    using Collection = TomlFlatCollection<typename Field::value_type::decoder_type>;
    using Row = typename Collection::info::row;
    using RowFields =
        toml_direct_detail::StreamFields<decltype(detail::as_tuple(std::declval<Row&>()))>;
    if constexpr (RowFields::fits) {
      using RootKeys = typename Root::keys;
      using RowKeys = typename RowFields::keys;
      if (reader.template prepare_ordinary_stream<RootKeys, RowKeys, true>(
              s, in, Field::key_literal.view()))
        return true;
      if constexpr (Collection::preflight_table_arrays) return reader.prepare_flat_document(s, in);
    }
    return false;
  }
}

template <auto N>
template <StringLiteral Key, class Value>
  requires((detail::document_text<typename Value::decoder_type> ||
            detail::IsOwnedTypedStringPipeline<typename Value::decoder_type>::value))
auto EntryInput<toml::Reader<N>>::decode(Value& value, Reader& reader,
                                         typename Reader::state_type& s) const -> bool {
  if constexpr (detail::document_text<typename Value::decoder_type>) {
    if (!s.document_storage) return false;
    return reader.template try_read_inline_string<Key>(
        s, [&](std::string_view text) -> void { value.value() = text; });
  } else
    return reader.template try_read_inline_string<Key>(
        s, [&](std::string&& decoded) -> auto { value.value() = std::move(decoded); });
}

template <auto N>
template <class... Entries, class Fallback>
  requires((detail::ConstKeyEntryT<Entries> && ...))
HOSQ_ALWAYS_INLINE auto EntryInput<toml::Reader<N>>::decode_ordered_entries(
    std::tuple<Entries&...>& entries, Reader& reader, typename Reader::state_type& s, Fallback&,
    std::size_t* prefix) const -> bool {
  auto read_next_declared_member = [&]<class Field>(Field& field) HOSQ_ALWAYS_INLINE_ATTR -> bool {
    constexpr auto key = Field::key_literal;
    auto& value = detail::EntryAccess::value_elem(field);
    bool handled = false;
    if constexpr (requires { this->template decode<Field::key_literal>(value, reader, s); })
      handled = this->template decode<Field::key_literal>(value, reader, s);
    if (!handled) {
      if (!reader.template try_read_const_member<key>(s)) return false;
      auto ctx = ::hosq::detail::Decoder<Reader>::make_decode_context(value, reader, s);
      (void)detail::invoke_required_decode(value, ctx);
    }
    if (s.failure) return false;
    ++*prefix;
    return true;
  };
  return std::apply(
             [&](auto&... fields) -> auto { return (read_next_declared_member(fields) && ...); },
             entries) &&
         reader.try_end_inline_object(s);
}

template <auto N>
template <class Value>
  requires(TomlFlatCollection<typename Value::decoder_type>::value ||
           (detail::document_text<typename Value::decoder_type> ||
            detail::IsOwnedTypedStringPipeline<typename Value::decoder_type>::value))
auto EntryInput<toml::Reader<N>>::decode_named_match(Value& value, Reader& reader,
                                                     typename Reader::state_type& s) const -> bool {
  if constexpr (TomlFlatCollection<typename Value::decoder_type>::value &&
                requires { value.value().clear(); }) {
    if (reader.stream_collection_pending(s)) {
      if (!reader.next_token(s)) return true;
      auto& rows = value.value();
      rows.clear();
      while (reader.next_token(s)) {
        if (s.token.type == TokenType::ArrayEnd) return true;
        auto& row = rows.emplace_back();
        const auto error =
            ::hosq::detail::Decoder<Reader>::decode_nested(row, reader, s, {.error_path = false});
        if (error) {
          if (!s.failure) reader.report_error(s, error);
          return true;
        }
      }
      return true;
    }
  }
  if constexpr (detail::document_text<typename Value::decoder_type>) {
    if (!s.document_storage) return false;
    if (reader.try_read_matched_inline_string(
            s, [&](std::string_view text) -> void { value.value() = text; }))
      return true;
    return reader.try_read_flat_plain_string(
        s, [&](std::string_view plain) -> void { value.value() = plain; });
  } else if constexpr (detail::IsOwnedTypedStringPipeline<typename Value::decoder_type>::value) {
    if (reader.try_read_matched_inline_string(
            s, [&](std::string&& decoded) -> void { value.value() = std::move(decoded); }))
      return true;
    return reader.try_read_flat_plain_string(
        s, [&](std::string_view plain) -> void { value.value().assign(plain); });
  }
  return false;
}

template <auto Depth>
template <class Context>
auto UnescapeString<toml::Reader<Depth>, Format::toml>::operator()(std::string input,
                                                                   const Context& ctx) const
    -> std::string {
  // Bare keys already consist of their semantic bytes.
  if (input.empty() || (input.front() != '"' && input.front() != '\'')) return input;
  std::string output;
  toml::string_codec::Cursor cursor{.input = input};
  if (!toml::string_codec::parse(cursor, &output) || cursor.pos != input.size()) {
    detail::report_reader_error(
        ctx.reader(), ctx.reader_state(),
        {ErrorCode::invalid_escape, ctx.reader().current_token(ctx.reader_state()).offset,
         "invalid TOML string representation"});
    return {};
  }
  return output;
}

template <auto N>
template <class T>
  requires(::hosq::detail::ElemT<T> && std::same_as<typename T::storage_type, Dom>)
auto EntryInput<toml::Reader<N>>::prepare_document(Reader&, typename Reader::state_type& s,
                                                   std::string_view in) const -> bool {
  s = {};
  s.input = in;
  s.dom_direct = true;
  return true;
}

template <auto N>
template <class T, TryPhase Phase>
auto DecodeDom<toml::Reader<N>>::operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx,
                                            std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <auto N>
template <class T, TryPhase Phase>
auto DecodeDom<toml::Reader<N>>::operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx,
                                            std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <auto N>
template <class T, TryPhase Phase>
auto DecodeDom<toml::Reader<N>>::operator()(const ScalarView&, DecodeContext<T, Reader, Phase>& ctx,
                                            std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <auto N>
template <class T, TryPhase Phase>
auto DecodeDom<toml::Reader<N>>::operator()(const ScalarView&,
                                            const DecodeContext<T, Reader, Phase>& ctx,
                                            std::size_t max_depth) const -> Dom {
  auto& reader = const_cast<Reader&>(ctx.reader());
  auto& s = const_cast<typename Reader::state_type&>(ctx.reader_state());
  return capture(reader, s, max_depth);
}

template <auto N>
template <class T, TryPhase Phase>
auto DecodeDom<toml::Reader<N>>::operator()(DecodeContext<T, Reader, Phase>& ctx,
                                            std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

namespace toml_direct_detail {

using ::hosq::detail::DomData;
using ::hosq::detail::kDomNullIdx;
using ::hosq::detail::push_dom_leaf;
using toml::reader_impl::bare_key_char;
using toml::reader_impl::scalar_delimiter;

// The direct DOM and typed readers accept the same separators. DOM input
// has already passed the configured UTF-8 check. Typed reads defer comments
// containing non-ASCII bytes to the validating reader.
template <bool CheckUtf8>
struct Cursor {
  const char* p;
  const char* end;

  explicit Cursor(std::string_view in) noexcept : p(in.data()), end(p + in.size()) {}

  HOSQ_ALWAYS_INLINE auto consume(char c) noexcept -> bool {
    if (p == end || *p != c) return false;
    ++p;
    return true;
  }

  HOSQ_ALWAYS_INLINE void skip_hspace() noexcept {
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
  }

  auto skip_comment() noexcept -> bool {
    ++p;
    while (p < end && *p != '\n' && *p != '\r') {
      const auto b = static_cast<unsigned char>(*p++);
      if ((b < 0x20 && b != '\t') || b == 0x7f || (CheckUtf8 && b >= 0x80)) return false;
    }
    return true;
  }

  auto skip_ws_and_comments() noexcept -> bool {
    while (p < end) {
      const char c = *p;
      if (c == ' ' || c == '\t' || c == '\n') {
        ++p;
      } else if (c == '\r') {
        ++p;
        if (!consume('\n')) return false;
      } else if (c == '#') {
        if (!skip_comment()) return false;
      } else {
        break;
      }
    }
    return true;
  }

  auto skip_line_end() noexcept -> bool {
    skip_hspace();
    if (p < end && *p == '#' && !skip_comment()) return false;
    if (p == end) return true;
    consume('\r');
    return consume('\n');
  }

  HOSQ_ALWAYS_INLINE auto scan_bare_key(std::string_view& out) noexcept -> bool {
    const char* const start = p;
    while (p < end && bare_key_char(static_cast<unsigned char>(*p))) ++p;
    if (start == p) return false;
    out = std::string_view(start, static_cast<std::size_t>(p - start));
    return true;
  }

  ::hosq::detail::direct_text::PendingText* pending{};

  void commit_text() const noexcept {
    for (auto* item = pending; item; item = item->previous) {
      auto* dst = item->body;
      ::hosq::detail::string_codec::compact_short_escapes(dst, item->size);
    }
  }

  // Keep keys verbatim for comparison. Only values in the document's
  // exclusive input can defer compaction. Other escapes use the full codec.
  HOSQ_ALWAYS_INLINE auto scan_basic(std::string_view& out,
                                     ::hosq::detail::DocumentStorage* storage = nullptr,
                                     bool* escaped = nullptr) -> bool {
    if (!consume('"')) return false;
    const char* const body = p;
    p = ::hosq::detail::string_codec::quoted_stop<CheckUtf8>(body, end);
    if (!p) return false;
    if (p < end && *p == '"') {
      out = {body, static_cast<std::size_t>(p - body)};
      ++p;
      return true;
    }
    return scan_basic_tail(out, body, storage, escaped);
  }

  auto scan_basic_tail(std::string_view& out, const char* body,
                       ::hosq::detail::DocumentStorage* storage, bool* escaped) -> bool {
    const char* first = nullptr;
    std::size_t escapes = 0;
    while (p < end) {
      if (*p == '"') {
        if (first && escaped)
          *escaped = true;
        else if (first)
          ::hosq::detail::direct_text::defer_text(pending, *storage, first,
                                                  static_cast<std::size_t>(p - first) - escapes);
        out = {body, static_cast<std::size_t>(p - body) - escapes};
        ++p;
        return true;
      }
      if (*p == '\\') {
        if (!storage || end - p < 2 || !toml::string_codec::short_escape(p[1])) return false;
        if (!first) first = p;
        ++escapes;
        p += 2;
      } else if (*p == '\t') {
        ++p;
      } else {
        return false;
      }
      p = ::hosq::detail::string_codec::quoted_stop<CheckUtf8>(p, end);
      if (!p) return false;
    }
    return false;
  }

  HOSQ_ALWAYS_INLINE auto consume_equals() noexcept -> bool {
    if (end - p >= 3 && std::memcmp(p, " = ", 3) == 0) {
      p += 3;
      if (p == end || (*p != ' ' && *p != '\t')) return true;
      skip_hspace();
      return true;
    }
    skip_hspace();
    if (!consume('=')) return false;
    skip_hspace();
    return true;
  }

  HOSQ_ALWAYS_INLINE auto parse_bool(bool& out) noexcept -> bool {
    if (end - p >= 4 && std::memcmp(p, "true", 4) == 0 && (p + 4 == end || scalar_delimiter(p[4]))) {
      out = true;
      p += 4;
      return true;
    }
    if (end - p >= 5 && std::memcmp(p, "false", 5) == 0 &&
        (p + 5 == end || scalar_delimiter(p[5]))) {
      out = false;
      p += 5;
      return true;
    }
    return false;
  }

  template <bool StopAtTable = false, class Entry>
  HOSQ_ALWAYS_INLINE auto parse_root_entries(Entry entry) -> bool {
    for (;;) {
      if (!skip_ws_and_comments()) return false;
      if (p == end) return true;
      if (*p == '[') return StopAtTable;
      if (!entry() || !skip_line_end()) return false;
    }
  }

  // The caller handles empty collections before reserving any storage.
  // Only arrays allow comments, line breaks and a trailing comma.
  HOSQ_ALWAYS_INLINE auto array_separator(bool& done) noexcept -> bool {
    // Most values end exactly at the separator. Only enter the trivia
    // scanner when comments, line breaks or extra whitespace are possible.
    if (p == end) return false;
    if (*p != ',' && *p != ']' && !skip_ws_and_comments()) return false;
    if (consume(']')) {
      done = true;
      return true;
    }
    if (!consume(',')) return false;
    consume(' ');
    if (p != end && (static_cast<unsigned char>(*p) <= ' ' || *p == '#') && !skip_ws_and_comments())
      return false;
    done = consume(']');
    return true;
  }

  template <class Element>
  HOSQ_ALWAYS_INLINE auto parse_array_elements(Element element) -> bool {
    bool done = false;
    while (!done) {
      if (!element() || !array_separator(done)) return false;
    }
    return true;
  }

  template <class Entry>
  HOSQ_ALWAYS_INLINE auto parse_inline_entries(Entry entry) -> bool {
    for (;;) {
      if (!entry()) return false;
      if (p != end && *p != ',' && *p != '}') skip_hspace();
      if (!consume(',')) return consume('}');
      consume(' ');
      if (p != end && (*p == ' ' || *p == '\t')) skip_hspace();
    }
  }
};

// Both TOML capture paths append in preorder. A table's first child is
// its first key, while its last child is the value following the last key.
// Keep indices across appends because the node buffer may grow.
struct DomContainer {
  std::uint32_t index;
  std::uint32_t count = 0;
  std::uint32_t last = kDomNullIdx;

  DomContainer(DomData& data, DomKind kind) : index(static_cast<std::uint32_t>(data.nodes.size())) {
    data.nodes.push_back({.kind = kind});
  }

  void begin_value(const DomData& data) noexcept {
    last = static_cast<std::uint32_t>(data.nodes.size());
    ++count;
  }

  void finish(DomData& data) const noexcept {
    auto& node = data.nodes[index];
    node.count = count;
    node.set_children(count ? index + 1 : kDomNullIdx, last);
    if (count) data.nodes[last].next_sibling = kDomNullIdx;
    node.next_sibling = index ? static_cast<std::uint32_t>(data.nodes.size()) : kDomNullIdx;
  }
};

inline auto append_datetime(DomData& data, std::string_view text) -> bool {
  using namespace ::hosq::detail;
  auto append = [&](DomKind kind, const auto& value) -> bool {
    const auto off = data.append_bytes(&value, sizeof(value));
    push_dom_leaf(data, kind, 0, sizeof(value), off);
    return true;
  };
  if (text.size() >= 3 && text[2] == ':') {
    LocalTimeValue time;
    return parse_local_time(text, time) && append(DomKind::LocalTime, time);
  }
  if (text.size() == 10) {
    LocalDateValue date;
    return parse_local_date(text, date) && append(DomKind::LocalDate, date);
  }
  LocalDateTimeValue local;
  if (parse_local_datetime(text, local)) return append(DomKind::LocalDateTime, local);
  OffsetDateTimeValue offset;
  return parse_offset_datetime(text, offset) && append(DomKind::OffsetDateTime, offset);
}

struct DomParser : Cursor<false> {
  std::string_view input;
  std::size_t max_depth;
  DomData data;
  ::hosq::detail::DocumentStorage* storage{};

  std::size_t first_escape = std::string_view::npos;

  // The DOM already records the offset and decoded size. Mark each
  // escaped value on its node until the whole table has been accepted.
  void commit_strings() noexcept {
    for (auto i = first_escape; i < data.nodes.size(); ++i) {
      auto& node = data.nodes[i];
      if (node.kind != DomKind::String || node.aux != ::hosq::detail::kDomDeferredString) continue;
      auto* dst = data.wire.external.data() + node.offset();
      ::hosq::detail::string_codec::compact_short_escapes(dst, node.count);
      node.aux = 0;
    }
  }

  DomParser(std::string_view in, std::size_t depth) : Cursor(in), input(in), max_depth(depth) {}

  // Normalized dates and decoded text share the byte arena. Move only
  // live strings, leaving the original input intact for an indexed retry.
  auto own_strings(const char* start) -> bool {
    if (data.wire.external.empty()) return true;
    data.arena.reserve(first_escape == std::string_view::npos ? static_cast<std::size_t>(end - start)
                                                              : input.size());
    for (auto& node : data.nodes) {
      if (node.kind != DomKind::String) continue;
      const auto offset = data.arena.size();
      if (node.aux == ::hosq::detail::kDomDeferredString) {
        toml::string_codec::Cursor cur{.input = input, .pos = node.offset() - 1};
        if (!toml::string_codec::try_basic_string(cur, data.arena)) return false;
        node.aux = 0;
      } else {
        data.arena.append(input.data() + node.offset(), node.count);
      }
      node.set_offset(offset);
    }
    first_escape = std::string_view::npos;
    data.wire.external = {};
    return true;
  }

  HOSQ_ALWAYS_INLINE auto parse_string(bool key = false) -> bool {
    const auto* const start = p;
    if (*p == '"' && !data.wire.external.empty()) {
      std::string_view text;
      bool escaped = false;
      // A third quote after an empty span starts a multiline string.
      if (scan_basic(text, key ? nullptr : storage, &escaped) &&
          (!text.empty() || p == end || *p != '"')) {
        if (escaped) first_escape = std::min<std::size_t>(first_escape, data.nodes.size());
        const auto off = ::hosq::detail::capture_slice(data, text.data(), text.size());
        push_dom_leaf(data, DomKind::String, escaped ? ::hosq::detail::kDomDeferredString : 0,
                      static_cast<std::uint32_t>(text.size()), off);
        return true;
      }
    }
    return parse_long_string(start, key);
  }

  [[gnu::noinline]] auto parse_long_string(const char* start, bool key) -> bool {
    const auto pos = static_cast<std::size_t>(start - input.data());
    toml::string_codec::Cursor cur{.input = input, .pos = pos};
    if (!data.wire.external.empty()) {
      if (!toml::string_codec::parse(cur, nullptr, key)) return false;
      if (cur.verbatim) {
        p = input.data() + cur.pos;
        push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(cur.token.length),
                      cur.token.offset);
        return true;
      }
      if (!own_strings(start)) return false;
      cur.pos = pos;
    }
    const auto offset = data.arena.size();
    if (!toml::string_codec::try_basic_string(cur, data.arena) &&
        !toml::string_codec::parse(cur, &data.arena, key))
      return false;
    p = input.data() + cur.pos;
    push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(data.arena.size() - offset),
                  offset);
    return true;
  }

  auto parse_key() -> bool {
    if (p < end && (*p == '"' || *p == '\'')) return parse_string(true);
    std::string_view key;
    if (!scan_bare_key(key)) return false;
    const auto off = ::hosq::detail::capture_slice(data, key.data(), key.size());
    push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(key.size()), off);
    return true;
  }

  auto parse_float_tail(const char* start) -> bool {
    // std::from_chars accepts a bare decimal point. TOML requires a digit
    // after it. Let conversion locate the end of the fraction and exponent.
    if (*p == '.' && (end - p < 2 || static_cast<unsigned>(p[1] - '0') > 9)) return false;
    double d{};
    const auto res =
        ::hosq::detail::number_from_chars<double, true>(start + (*start == '+'), end, d);
    if (res.ec != std::errc{} || res.ptr <= p || (res.ptr < end && !scalar_delimiter(*res.ptr)))
      return false;
    p = res.ptr;
    push_dom_leaf(data, DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
    return true;
  }

  auto parse_special_float(bool negative) -> bool {
    if (end - p < 3 || (end - p > 3 && !scalar_delimiter(p[3]))) return false;
    double d{};
    if (std::memcmp(p, "inf", 3) == 0)
      d = negative ? -std::numeric_limits<double>::infinity()
                   : std::numeric_limits<double>::infinity();
    else if (std::memcmp(p, "nan", 3) == 0)
      d = std::numeric_limits<double>::quiet_NaN();
    else
      return false;
    p += 3;
    push_dom_leaf(data, DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
    return true;
  }

  HOSQ_ALWAYS_INLINE auto parse_number() -> bool {
    const char* const start = p;
    const bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    if (p == end) return false;
    if (*p == 'i' || *p == 'n') return parse_special_float(neg);
    if (static_cast<unsigned char>(*p - '0') > 9) return false;
    const char* digits = p;
    std::uint64_t acc = static_cast<unsigned char>(*p++ - '0');
    if (acc != 0) {
      while (p < end) {
        const unsigned d = static_cast<unsigned char>(*p - '0');
        if (d > 9) break;
        acc = acc * 10 + d;
        ++p;
      }
    }
    // All 19-digit magnitudes fit in uint64_t. Longer runs may wrap, but
    // only a float can use them and it reads the original token.
    if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) return parse_float_tail(start);
    if (p - digits > 19 || (p < end && !scalar_delimiter(*p))) return false;
    constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (acc > limit + neg) return false;
    push_dom_leaf(data, DomKind::Int64, 0, 0, neg ? 0ULL - acc : acc);
    return true;
  }

  [[gnu::noinline]] auto parse_literal(const char* start) -> bool {
    p = start;
    while (p != end && !scalar_delimiter(*p)) ++p;
    const bool date = p - start == 10 && start[4] == '-' && start[7] == '-';
    if (date && end - p >= 9 && p[0] == ' ' && p[3] == ':') {
      ++p;
      while (p != end && !scalar_delimiter(*p)) ++p;
    }
    const std::string_view text(start, static_cast<std::size_t>(p - start));
    if ((text.size() >= 10 && text[4] == '-' && text[7] == '-') ||
        (text.size() >= 3 && text[2] == ':'))
      return own_strings(start) && append_datetime(data, text);
    std::variant<std::int64_t, double> number;
    if (!toml::reader_impl::parse_number_literal(text, number,
                                                 [](ErrorCode, std::string_view) -> void {}))
      return false;
    if (const auto* i = std::get_if<std::int64_t>(&number))
      push_dom_leaf(data, DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(*i));
    else
      push_dom_leaf(data, DomKind::Double, 0, 0,
                    std::bit_cast<std::uint64_t>(std::get<double>(number)));
    return true;
  }

  auto parse_array(std::size_t depth) -> bool {
    ++p;
    DomContainer array(data, DomKind::Array);
    if (!skip_ws_and_comments()) return false;
    bool done = consume(']');
    // A string prefix needs no numeric or container dispatch. The shared
    // separator handles comments, trailing commas and the first mixed item.
    while (!done && p != end && *p == '"') {
      array.begin_value(data);
      if (!parse_string() || !array_separator(done)) return false;
    }
    auto element = [&]() -> bool {
      array.begin_value(data);
      return parse_value(depth + 1);
    };
    if (!done && !parse_array_elements(element)) return false;
    array.finish(data);
    return true;
  }

  // Keys in the direct reader are always strings. Before the table closes,
  // each completed value links to the next key, skipping its whole subtree.
  static constexpr std::uint32_t small_table = 8;

  auto insert_small_key(std::uint64_t& seen, std::uint32_t first, std::uint32_t key) const -> bool {
    const auto name = data.string_at(data.nodes[key]);
    const unsigned tail = name.empty() ? 0u : static_cast<unsigned char>(name.back());
    const auto bit = std::uint64_t{1} << ((name.size() * 13 + tail) & 63);
    if (seen & bit) {
      for (auto i = first; i < key; i = data.nodes[i + 1].next_sibling)
        if (data.string_at(data.nodes[i]) == name) return false;
    }
    seen |= bit;
    return true;
  }

  // Check wide tables once their final size is known. No parent scratch
  // is live during a child check, even for deeply nested inline tables.
  [[gnu::noinline]] auto distinct_wide_keys(const DomContainer& table) -> bool {
    constexpr auto width = sizeof(std::uint32_t);
    const auto count = static_cast<std::size_t>(table.count);
    const auto slots = std::bit_ceil(count + count / 2);
    auto check = [&](char* bytes) -> bool {
      // Zero is empty since a key always follows its table. Use memcpy for
      // unaligned indices and compare actual names on hash collisions.
      for (auto key = table.index + 1; key != kDomNullIdx; key = data.nodes[key + 1].next_sibling) {
        const auto name = data.string_at(data.nodes[key]);
        auto slot = std::hash<std::string_view>{}(name) & (slots - 1);
        for (;;) {
          std::uint32_t previous = 0;
          std::memcpy(&previous, bytes + slot * width, width);
          if (!previous) break;
          if (data.string_at(data.nodes[previous]) == name) return false;
          slot = (slot + 1) & (slots - 1);
        }
        std::memcpy(bytes + slot * width, &key, width);
      }
      return true;
    };
    if (slots <= 128) {
      std::array<char, 128 * width> local{};
      return check(local.data());
    }
    // An owning capture may already have live text in the byte arena.
    const auto start = data.arena.size();
    if (slots > (data.arena.max_size() - start) / width) return false;
    data.arena.resize(start + slots * width);
    const bool distinct = check(data.arena.data() + start);
    data.arena.resize(start);
    return distinct;
  }

  auto parse_table(std::size_t depth, bool section = false) -> bool {
    DomContainer table(data, DomKind::Object);
    std::uint64_t seen = 0;
    auto entry = [&]() -> bool {
      const auto key = static_cast<std::uint32_t>(data.nodes.size());
      if (!parse_key() || !consume_equals()) return false;
      if (table.count < small_table && !insert_small_key(seen, table.index + 1, key)) return false;
      table.begin_value(data);
      return parse_value(depth + 1);
    };
    if (depth == 0 || section) {
      if (!parse_root_entries<true>(entry)) return false;
      // Simple sections are already in preorder. Dotted paths and reopened
      // tables still need the structural index to resolve their parent.
      while (!section && p != end) {
        if (max_depth <= 1 || !consume('[')) return false;
        const bool array = consume('[');
        skip_hspace();
        const auto key = static_cast<std::uint32_t>(data.nodes.size());
        if (!parse_key()) return false;
        skip_hspace();
        if (!consume(']') || (array && !consume(']')) || !skip_line_end()) return false;
        if (table.count < small_table && !insert_small_key(seen, table.index + 1, key)) return false;
        table.begin_value(data);
        if (!array) {
          if (!parse_table(1, true)) return false;
          continue;
        }
        if (max_depth <= 2) return false;
        DomContainer rows(data, DomKind::Array);
        for (;;) {
          rows.begin_value(data);
          if (!parse_table(2, true)) return false;
          const auto* header = p;
          if (end - p < 2 || p[0] != '[' || p[1] != '[') break;
          p += 2;
          skip_hspace();
          std::string_view name;
          if (!scan_bare_key(name) || name != data.string_at(data.nodes[key])) {
            p = header;
            break;
          }
          skip_hspace();
          if (!consume(']') || !consume(']') || !skip_line_end()) return false;
        }
        rows.finish(data);
      }
    } else {
      ++p;
      skip_hspace();
      if (!consume('}') && !parse_inline_entries(entry)) return false;
    }
    table.finish(data);
    return table.count <= small_table || distinct_wide_keys(table);
  }

  HOSQ_ALWAYS_INLINE auto parse_value(std::size_t depth) -> bool {
    if (p == end) return false;
    if (*p == '"') return parse_string();
    switch (*p) {
      case '\'':
        return parse_string();
      case '[':
        return depth < max_depth && parse_array(depth);
      case '{':
        return depth < max_depth && parse_table(depth);
      case 't':
      case 'f': {
        bool value{};
        if (!parse_bool(value)) return false;
        push_dom_leaf(data, DomKind::Bool, static_cast<std::uint8_t>(value), 0, 0);
        return true;
      }
      default: {
        const auto* start = p;
        return parse_number() || parse_literal(start);
      }
    }
  }
};

template <class Reader>
auto try_direct_dom(const typename Reader::state_type& s, std::size_t max_depth) -> Dom {
  const auto in = s.input;
  max_depth = std::min(max_depth, Reader::options.max_depth);
  if (max_depth == 0) return {};
  if (Reader::options.check_utf8 && ::hosq::detail::invalid_utf8_offset(in) != in.size()) return {};

  DomParser parser(in, max_depth);
  auto& data = parser.data;
  parser.storage = s.document_storage;
  const bool direct = parser.storage && parser.storage->input().data() == in.data() &&
                      parser.storage->input().size() == in.size();
  ::hosq::detail::prepare_dom_capture(data, s, direct);
  // External input leaves the byte arena free for key checks. Carry its
  // capacity across reset(), including intervening reads of smaller tables.
  if (!data.wire.external.empty()) {
    auto& previous = ::hosq::detail::DomInternalAccess::storage(*parser.storage->destination());
    data.arena.swap(previous.arena);
  }
  if (in.size() >= 64) {
    if (!data.nodes.capacity()) {
      const bool sparse = in.size() >= 65536 && !std::memchr(in.data() + 512, ',', 512) &&
                          !std::memchr(in.data() + 512, '=', 512);
      data.nodes.reserve(sparse ? in.size() / 64 + 16
                                : ::hosq::detail::direct_text::node_capacity<'='>(in));
    }
    if (data.wire.external.empty()) data.arena.reserve(in.size() / 2);
  }
  if (!parser.parse_table(0)) {
    // Let the indexed reader reuse the unpublished slab on a syntax miss.
    if (direct && parser.storage->destination()) {
      data.nodes.clear();
      data.arena.clear();
      auto& previous = ::hosq::detail::DomInternalAccess::storage(*parser.storage->destination());
      previous.take_nodes(data);
      previous.arena.swap(data.arena);
    }
    return {};
  }
  parser.commit_strings();
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace toml_direct_detail

// A validated structural index already contains resolved tables and numbers.
// Traverse it without moving the event cursor until the entire capture succeeds.
template <auto N>
struct DecodeDom<toml::Reader<N>>::IndexedDom {
  using State = typename Reader::state_type;
  std::size_t max_depth{};
  ::hosq::detail::DomData data{};
  std::string scratch{};

  void append_string(std::string_view text) {
    const auto off = data.append_bytes(text.data(), text.size());
    ::hosq::detail::push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(text.size()),
                                  off);
  }

  auto append_scalar(const State& s, const typename Reader::Node& node) -> bool {
    using C = ::hosq::detail::NativeContext;
    using ::hosq::detail::push_dom_leaf;
    switch (static_cast<C>(node.token.context)) {
      case C::boolean:
        push_dom_leaf(data, DomKind::Bool, static_cast<std::uint8_t>(std::get<bool>(node.scalar)), 0,
                      0);
        return true;
      case C::number:
        if (const auto* i = std::get_if<std::int64_t>(&node.scalar)) {
          push_dom_leaf(data, DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(*i));
          return true;
        }
        if (const auto* d = std::get_if<double>(&node.scalar)) {
          push_dom_leaf(data, DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(*d));
          return true;
        }
        return false;
      case C::datetime:
        return toml_direct_detail::append_datetime(
            data, s.input.substr(node.token.offset, node.token.length));
      case C::string: {
        if (node.verbatim_string) {
          append_string(s.input.substr(node.token.offset, node.token.length));
          return true;
        }
        scratch.clear();
        toml::string_codec::Cursor cursor{s.input, node.payload};
        if (!toml::string_codec::try_basic_string(cursor, &scratch) &&
            !toml::string_codec::parse(cursor, &scratch))
          return false;
        append_string(scratch);
        return true;
      }
      default:
        return false;
    }
  }

  auto append(const State& s, std::size_t index, std::size_t depth) -> bool {
    const auto& node = s.nodes[index];
    const bool object = node.token.type == TokenType::ObjectBegin;
    if (!object && node.token.type != TokenType::ArrayBegin) return append_scalar(s, node);
    if (depth >= max_depth) return false;

    toml_direct_detail::DomContainer container(data, object ? DomKind::Object : DomKind::Array);
    for (auto child = s.container(index).first_child; child != Reader::absent;
         child = s.nodes[child].next_sibling) {
      auto value = child;
      if (object) {
        const auto& member = s.member_data(child);
        append_string(member.key);
        value = member.value;
      }
      container.begin_value(data);
      if (!append(s, value, depth + 1)) return false;
    }
    container.finish(data);
    return true;
  }

  static void consume_container(State& s) {
    // index_events records each container twice, with the same node on
    // both events. Its only remaining occurrence is the matching close.
    if (s.current == 0 && !s.events.empty()) s.cursor = s.events.size() - 1;
    while (s.cursor < s.events.size()) {
      const auto ev = s.events[s.cursor++];
      if (ev.node != s.current) continue;
      s.token = {s.container(s.current).end, 0, ev.type, 0};
      return;
    }
  }

  auto build(const State& s) -> Dom {
    ::hosq::detail::prepare_dom_capture(data, s);
    if (s.nodes.size() >= 16) {
      data.nodes.reserve(s.nodes.size() + 16);
      data.arena.reserve(s.input.size() / 2);
    }
    if (!append(s, s.current, 0)) return {};
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  }
};

template <auto N>
auto DecodeDom<toml::Reader<N>>::capture(Reader& reader, typename Reader::state_type& s,
                                         std::size_t max_depth) -> Dom {
  if (s.failure) return {};

  if (s.dom_direct) {
    if (auto dom = toml_direct_detail::try_direct_dom<Reader>(s, max_depth); !dom.empty()) {
      s.dom_direct = false;
      s.cursor = 0;
      s.events.clear();
      s.token = {s.input.size(), 0, TokenType::ObjectEnd, 0};
      return dom;
    }
    // The indexed reader owns diagnostics. Reset clears its state, so
    // restore the document binding to reuse any donated node storage.
    auto* storage = s.document_storage;
    reader.reset(s, s.input);
    s.document_storage = storage;
    if (s.failure || !reader.next_token(s)) return {};
  }

  const bool container =
      s.token.type == TokenType::ObjectBegin || s.token.type == TokenType::ArrayBegin;
  if (container && !s.flat.active && s.current != Reader::absent && max_depth != 0) {
    auto dom = IndexedDom{.max_depth = max_depth}.build(s);
    if (!dom.empty()) {
      IndexedDom::consume_container(s);
      return dom;
    }
  }

  ::hosq::detail::DomData data;
  ::hosq::detail::prepare_dom_capture(data, s);
  std::string scratch;
  if (!::hosq::detail::append_dom_value(data, reader, s, 0, max_depth, scratch)) return {};
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

namespace toml_direct_detail {

using ::hosq::detail::direct_text::is_direct_bool_pipe;
using ::hosq::detail::direct_text::IsDirectContainerPipe;
using ::hosq::detail::direct_text::IsDirectObject;

template <std::size_t MaxDepth, bool Flat>
struct DirectParser : Cursor<true> {
  ::hosq::detail::DocumentStorage* storage;
  ::hosq::detail::DocumentStorage* writable{};
  ::hosq::detail::direct_text::SpanLists lists{};

  DirectParser(std::string_view in, ::hosq::detail::DocumentStorage* doc)
      : Cursor(in), storage(doc) {
    if (doc && doc->input().data() == in.data() && doc->input().size() == in.size()) writable = doc;
  }

  HOSQ_ALWAYS_INLINE auto scan_assignment(std::string_view& key) -> bool {
    if (p == end) return false;
    if (!(*p == '"' ? scan_basic(key) : scan_bare_key(key))) return false;
    return consume_equals();
  }

  template <std::integral T>
  HOSQ_ALWAYS_INLINE auto parse_int(T& out) noexcept -> bool {
    if (p >= end) return false;
    const char* cur = p;
    bool neg = false;
    if (*cur == '-') {
      if constexpr (!std::is_signed_v<T>) return false;
      neg = true;
      ++cur;
    } else if (*cur == '+') {
      ++cur;
    }
    if (cur >= end) return false;
    const unsigned first = static_cast<unsigned char>(*cur) - '0';
    if (first > 9) return false;
    std::uint64_t acc = first;
    ++cur;
    if (first == 0) {
      if (cur < end && !scalar_delimiter(*cur)) return false;
    } else {
      std::size_t digits = 1;
      while (cur < end) {
        const unsigned d = static_cast<unsigned char>(*cur) - '0';
        if (d > 9) break;
        if (digits >= 19) return false;
        acc = acc * 10 + d;
        ++digits;
        ++cur;
      }
      if (cur < end && !scalar_delimiter(*cur)) return false;
    }
    if constexpr (std::is_signed_v<T>) {
      if (neg) {
        const auto max_mag = static_cast<std::uint64_t>(std::numeric_limits<T>::max()) + 1ULL;
        if (acc > max_mag) return false;
        out = acc == max_mag ? std::numeric_limits<T>::min()
                             : static_cast<T>(-static_cast<std::int64_t>(acc));
      } else {
        if (acc > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) return false;
        out = static_cast<T>(acc);
      }
    } else {
      if ((Flat && acc > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) ||
          acc > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
        return false;
      out = static_cast<T>(acc);
    }
    p = cur;
    return true;
  }

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto parse_float(T& out) noexcept -> bool {
    if (p >= end) return false;
    const char* cur = p;
    if (*cur == '+') {
      ++cur;
      if (cur >= end || *cur == '-') return false;
    }
    if constexpr (Flat) {
      // An integer token must go through the flat reader's integer range and
      // category checks, even when from_chars could convert it to double.
      const char* mark = cur + (*cur == '-');
      while (mark != end && static_cast<unsigned>(*mark - '0') <= 9) ++mark;
      if (mark == end || (*mark != '.' && *mark != 'e' && *mark != 'E')) return false;
    }
    double d = 0.0;
#if HOSQ_USE_FAST_FLOAT
    const auto res = fast_float::from_chars(cur, end, d, fast_float::chars_format::json);
#else
    const char* chk = cur;
    if (*chk == '-') ++chk;
    if (chk >= end || static_cast<unsigned char>(*chk) - '0' > 9u) return false;
    if (*chk == '0' && chk + 1 < end && static_cast<unsigned char>(chk[1]) - '0' <= 9u) return false;
    const auto res = ::hosq::detail::number_from_chars<double, true>(cur, end, d);
    if (res.ptr > cur && res.ptr[-1] == '.') return false;
#endif
    if (res.ec != std::errc{} || !std::isfinite(d) || (res.ptr < end && !scalar_delimiter(*res.ptr)))
        [[unlikely]]
      return false;
    if (!decode::detail::lossless_float(d, out)) [[unlikely]]
      return false;
    p = res.ptr;
    return true;
  }

  template <class Pipe, class Storage>
  auto parse_elem_storage(Storage& out, std::size_t depth) -> bool {
    if constexpr (detail::TypedNumScalarPipeInfo<Pipe, true>::value) {
      using Info = detail::TypedNumScalarPipeInfo<Pipe, true>;
      if constexpr (Info::floating)
        return parse_float(out);
      else
        return parse_int(out);
    } else if constexpr (detail::document_text<Pipe>) {
      return storage && scan_basic(out, writable);
    } else if constexpr (detail::IsOwnedTypedStringPipeline<Pipe>::value) {
      std::string_view sv;
      if (!scan_basic(sv)) return false;
      out.assign(sv.data(), sv.size());
      return true;
    } else if constexpr (is_direct_bool_pipe<Pipe>) {
      return parse_bool(out);
    } else if constexpr (::hosq::detail::ObjectSchemaT<Storage>) {
      return parse_object<false>(out, depth);
    } else if constexpr (IsDirectContainerPipe<Pipe>::value) {
      using Info = IsDirectContainerPipe<Pipe>;
      using Kind = typename Info::kind;
      if constexpr (::hosq::detail::is_specialization_v<Kind, decode::detail::TypedArrayImpl>) {
        return parse_array<typename Info::elem_type>(out, depth);
      } else if constexpr (::hosq::detail::is_specialization_v<Kind, decode::detail::SpanImpl>) {
        if (!storage) return false;
        return lists.parse(*storage, out, [&](auto& values) HOSQ_ALWAYS_INLINE_ATTR -> bool {
          return parse_array<typename Info::elem_type>(values, depth, &out);
        });
      } else if constexpr (::hosq::detail::is_specialization_v<Kind,
                                                               decode::detail::TypedMappingImpl>) {
        return parse_string_mapping(out, depth);
      } else if constexpr (::hosq::detail::is_specialization_v<Kind,
                                                               decode::detail::TypedOptionalImpl>) {
        using Inner = typename Info::elem_type;
        typename Inner::storage_type val{};
        if (!parse_elem_storage<typename Inner::decoder_type>(val, depth)) return false;
        out = std::move(val);
        return true;
      } else if constexpr (::hosq::detail::is_specialization_v<Kind,
                                                               decode::detail::TypedValueImpl>) {
        using Inner = typename Info::elem_type;
        return parse_elem_storage<typename Inner::decoder_type>(out, depth);
      } else {
        return false;
      }
    } else {
      return false;
    }
  }

  template <class Elem, class Vec>
  auto parse_array(Vec& out, std::size_t depth,
                   std::span<const typename Vec::value_type>* view = nullptr) -> bool {
    if (depth >= MaxDepth || !consume('[')) return false;
    if (p != end && (static_cast<unsigned char>(*p) <= ' ' || *p == '#') && !skip_ws_and_comments())
      return false;
    if (consume(']')) {
      if (view) *view = {};
      return true;
    }
    using Item = typename Vec::value_type;
    using Pipe = typename Elem::decoder_type;
    const char* start = p;
    if constexpr (::hosq::detail::direct_text::stage_children<Item>) {
      if (view && (depth > 1 || std::same_as<Item, std::string_view>)) {
        auto next = [&](Item& item, bool& done) -> bool {
          return parse_elem_storage<Pipe>(item, depth + 1) && array_separator(done);
        };
        if (!::hosq::detail::direct_text::read_children(*storage, *view, out, next)) return false;
        if (out.empty()) return true;
      }
    } else if constexpr (::hosq::detail::direct_text::small_view_element<Item>) {
      // Short views need no independent allocation. If the array
      // grows, transfer its prefix once and continue from the same cursor.
      if (view) {
        std::array<Item, std::is_arithmetic_v<Item> ? 8 : 4> prefix{};
        for (std::size_t i = 0; i < prefix.size(); ++i) {
          bool done = false;
          if (!parse_elem_storage<Pipe>(prefix[i], depth + 1) || !array_separator(done))
            return false;
          if (done) {
            auto* data = storage->slots<Item>(i + 1);
            std::uninitialized_copy_n(prefix.data(), i + 1, data);
            *view = {data, i + 1};
            return true;
          }
        }
        if constexpr (std::is_arithmetic_v<Item>)
          out.reserve(::hosq::detail::direct_text::numeric_capacity(start, p, end, prefix.size()));
        else
          out.reserve(2 * prefix.size());
        out.insert(out.end(), prefix.begin(), prefix.end());
      }
    }
    out.reserve(8);
    return parse_array_elements([&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      if constexpr (::hosq::detail::ObjectSchemaT<Item>) {
        if (depth == 1 && out.size() == 8)
          ::hosq::detail::direct_text::reserve_rows(out, start, p, end, 4 * 1024 * 1024);
      }
      return parse_elem_storage<Pipe>(out.emplace_back(), depth + 1);
    });
  }

  template <class Text>
  auto parse_string_mapping(MappingValue<Text, Text>& out, std::size_t depth) -> bool {
    if (depth >= MaxDepth || !consume('{')) return false;
    skip_hspace();
    if (consume('}')) return true;
    const auto remaining = static_cast<std::size_t>(end - p);
    out.reserve(std::clamp<std::size_t>(remaining / 28, 8, 128));
    auto entry = [&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      std::string_view key, value;
      if (!scan_assignment(key) || !scan_basic(value)) return false;
      if constexpr (std::same_as<Text, std::string_view>)
        if (!storage) return false;
      out.entries().emplace_back(key, value);
      return true;
    };
    return parse_inline_entries(entry) && ::hosq::toml::fast_doc_detail::distinct_inline_keys(out);
  }

  template <bool Root, class Obj>
  auto parse_object(Obj& obj, std::size_t depth) -> bool {
    auto fields = ::hosq::detail::as_tuple(obj);
    constexpr auto required = ::hosq::detail::direct_text::required_mask<decltype(fields)>();
    std::uint64_t seen = 0;
    bool parsed = false;
    auto make = [&]<std::size_t I>() -> auto {
      using Field = std::remove_cvref_t<decltype(std::get<I>(fields))>;
      return meta::make_handler<Field::key_literal>([&]() HOSQ_ALWAYS_INLINE_ATTR -> void {
        constexpr auto bit = std::uint64_t{1} << I;
        if ((seen & bit) || !consume_equals()) return;
        seen |= bit;
        parsed = parse_elem_storage<typename Field::value_type::decoder_type>(*std::get<I>(fields),
                                                                              depth + 1);
      });
    };
    auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
      return std::tuple{make.template operator()<I>()...};
    }(std::make_index_sequence<std::tuple_size_v<decltype(fields)>>{});
    auto entry = [&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      parsed = false;
      if (consume('"')) {
        const std::string_view tail{p, static_cast<std::size_t>(end - p)};
        return meta::match_terminated<'"'>(tail, handlers,
                                           [&](std::size_t n) -> void { p += n + 1; }) &&
               parsed;
      }
      std::string_view key;
      return scan_bare_key(key) && meta::match(key, handlers) && parsed;
    };
    if constexpr (Root) {
      if (!parse_root_entries(entry)) return false;
    } else {
      if (depth >= MaxDepth || !consume('{')) return false;
      skip_hspace();
      if (!consume('}') && !parse_inline_entries(entry)) return false;
    }
    return (seen & required) == required;
  }
};

}  // namespace toml_direct_detail

template <auto N>
template <class T>
auto EntryInput<toml::Reader<N>>::try_decode_document(Reader&, typename Reader::state_type& state,
                                                      std::string_view in, T& out) const -> bool {
  if constexpr (!toml_direct_detail::IsDirectObject<T>::value) {
    return false;
  } else {
    // The flat stream is still the fallback for unsupported syntax. Only
    // speculate on documents where the reader owns the decoded workspace.
    constexpr bool flat = toml_flat_schema<T>();
    if constexpr (flat) {
      if (!state.document_storage || Reader::options.max_depth < 4) return false;
    }
    using Parser = toml_direct_detail::DirectParser<Reader::options.max_depth, flat>;
    Parser parser(in, state.document_storage);
    if (parser.template parse_object<true>(out, 0)) {
      parser.commit_text();
      return true;
    }
    out = T{};
    if (state.document_storage) state.document_storage->discard_decoded();
    return false;
  }
}

}  // namespace hosq::ext
