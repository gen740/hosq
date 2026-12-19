#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "hosq/bytes_view.hh"
#include "hosq/context.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/conversion/number_parse.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/meta_match.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/dom.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/pipeline/string.hh"
#include "hosq/pipeline/typed_decode.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/types.hh"
#include "hosq/value_types.hh"
#include "hosq/view.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::yaml {

struct ReaderOptions {
  bool check_duplication = false;
  std::size_t max_depth = 64;
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

namespace reader_impl {

template <class R, bool Direct>
struct Parser;

// YAML 1.2 (Core Schema) reader. The parser emits directly into an exclusive
// DOM when possible. Cursor-based decoding uses an input-backed event stream
// and a shared pool for strings that need decoding.
/// Not thread-safe. Use a separate reader and state per thread.
template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
class Reader : public ReaderBase<Reader<MaxDepth, CheckKeys, CheckUtf8>> {
  using C = detail::NativeContext;
  using Scalar = std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool>;

  // The tape is written in source order and walked again during decoding.
  // Fit the kind and flags alongside the source span, and keep one word for
  // either a collection/alias edge or the offset of a decoded string.
  struct Event {
    enum class ScalarKind : std::uint8_t { none, i64, u64, f64, boolean };

    struct Span {
      std::size_t offset = 0;
      std::size_t length = 0;
      TokenType type = TokenType::End;
      std::uint8_t context = 0;
      ScalarKind kind = ScalarKind::none;
      bool from_pool = false;
      bool is_alias = false;
      bool has_tag = false;
      std::uint16_t pool_length = 0;

      void set(Token value) noexcept;

      [[nodiscard]] auto get() const noexcept -> Token;

      [[nodiscard]] auto direct_scalar(C expected) const noexcept -> bool;
    } token;

    // Collections and aliases link to another event. Plain scalars use
    // the same word for their value, decoded strings for their pool end.
    std::uint64_t payload = 0;

    [[nodiscard]] auto link() const noexcept -> std::size_t {
      return static_cast<std::size_t>(payload);
    }

    static constexpr auto extended_length = std::numeric_limits<std::uint16_t>::max();

    [[nodiscard]] auto pooled(std::string_view pool) const noexcept -> std::string_view {
      std::size_t length = token.pool_length;
      if (length == extended_length) [[unlikely]]
        std::memcpy(&length, pool.data() + link(), sizeof(length));
      return {pool.data() + link() - length, length};
    }

    template <class T>
    static consteval auto kind_of() -> ScalarKind;

    void clear_scalar() noexcept;

    template <class T>
    void set_scalar(T value) noexcept;

    template <class T>
    [[nodiscard]] auto is_scalar() const noexcept -> bool;

    template <class T>
    [[nodiscard]] auto scalar_as() const noexcept -> T;

    [[nodiscard]] auto scalar_value() const noexcept -> Scalar;
    [[nodiscard]] auto scalar_node(std::uint32_t next) const -> ::hosq::detail::DomNode;
  };

  static_assert(sizeof(std::size_t) != 8 || sizeof(Event) == 32);

  struct TaggedNode {
    std::size_t index{};
    std::size_t offset{};
    std::string_view prefix;
    std::string_view suffix;
    // A resolved numeric tag can coexist with the original pooled text.
    Scalar scalar{};

    void expand_into(std::string& tag) const;
  };

 public:
  static constexpr ReaderOptions options{
      .check_duplication = CheckKeys, .max_depth = MaxDepth, .check_utf8 = CheckUtf8};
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

    struct Warning {
      std::size_t offset{};
      std::string_view message;
    };

    std::vector<Warning> warnings;
    std::pmr::vector<Event> events;
    std::vector<TaggedNode> tags;
    // Explicit handle declarations for this document. Unredefined ! and !!
    // use the YAML defaults.
    std::map<std::string_view, std::string_view> tag_handles;
    // Expanded tag on the current scalar or opening collection event.
    std::string tag;
    std::string pool;

    // Document-backed decoding completes the whole event tape before any
    // field can retain a view. Standalone streams keep the cursor-local pool.
    auto scalar_pool() noexcept -> std::string& {
      return document_storage && !document_storage->destination() ? document_storage->decoded_text()
                                                                  : pool;
    }

    [[nodiscard]] auto scalar_pool() const noexcept -> const std::string& {
      return document_storage && !document_storage->destination() ? document_storage->decoded_text()
                                                                  : pool;
    }

    std::size_t cursor = 0;
    std::size_t current = std::numeric_limits<std::size_t>::max();

    struct AliasFrame {
      std::size_t after_target;
      std::size_t resume;
    };

    std::vector<AliasFrame> aliases;

    struct Checkpoint {
      std::vector<AliasFrame> aliases;
      std::size_t cursor{};
      std::size_t current{};
      std::string tag;
      Token token{};
      Scalar scalar;
    };

    auto checkpoint() const -> Checkpoint;

    void rollback(Checkpoint c);
  };

  [[nodiscard]] auto current_token(const state_type& s) const -> const Token&;

  [[nodiscard]] auto input(const state_type& s) const -> BytesView;

  void report_error(const state_type& s, Error e) const;

  void clear_error(const state_type& s) const noexcept;

  [[nodiscard]] auto error(const state_type& s) const -> Error;

  auto read_semantic(const state_type& s, SemanticNumber& output) const -> bool;

  auto read_semantic(const state_type& s, bool& output) const -> bool;

  auto read_semantic(const state_type& s, std::nullptr_t&) const -> bool;

  // Initialize a stream without selecting a document. The input must outlive
  // traversal, just as for a single document.
  void reset_stream(state_type& s, input_type in) const;

 private:
  HOSQ_COLD_NOINLINE static auto validate_stream_scalar(state_type& s, input_type in) -> bool;

 public:
  // A successful call positions the reader before the first token of a fresh
  // document. False means end of stream or an error reported by error(state).
  auto next_document(state_type& s) const -> bool;

  void reset(state_type& s, input_type in) const;

  // Borrow the raw YAML source slice owned by the caller's input buffer (never
  // state.pool). Document-backed strings can also retain decoded scalars.
  auto read_string_source(const state_type& s, std::string_view& output) const -> bool;

  auto read_string(const state_type& s, std::string& output) const -> bool;
  // The event already refers to validated input or the decoded scalar pool.
  auto read_decoded_string(const state_type& s, std::string_view& output) const -> bool;

  auto next_token_impl(state_type& s) const -> bool;

  // Constant schema keys compare decoded names while decode::string_view only
  // borrows slices backed by the caller's input buffer.
  using indexed_member_reader = Reader;
  template <class Handlers, class Scan, class Deferred>
  auto match_const_key(state_type& s, Handlers& handlers, Scan&&, Deferred) const -> bool;

  static auto current_string(const state_type& s) noexcept -> std::string_view;

 private:
  static void report_error_info(const state_type& s, ::hosq::detail::ErrorInfo error);

  static auto fail(state_type& s, ErrorCode code, std::string_view why) -> bool;

  static auto read_document(state_type& s, bool single) -> bool;

  template <class, bool>
  friend struct ::hosq::ext::DecodeDomDefault;
  template <class Keys>
  auto capture_document(state_type& s, std::size_t max_depth) const -> Dom;

  template <class, bool>
  friend struct Parser;
};

template <ReaderOptions Options = ReaderOptions{}>
using SelectedReader = Reader<Options.max_depth, Options.check_duplication, Options.check_utf8>;

}  // namespace reader_impl

/// Enable check_duplication to reject repeated keys during DOM capture.
template <auto Config = ReaderOptions{}>
using Reader =
    reader_impl::SelectedReader<::hosq::detail::option::resolve_options<ReaderOptions, Config>()>;

}  // namespace hosq::yaml

namespace hosq {

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct ReaderTraits<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  using direct_collect_reader = yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>;
  static constexpr bool check_dom_keys = CheckKeys;
  static constexpr Format format = Format::yaml;
  static constexpr bool is_binary_format = false;
};

namespace ext {

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct DecodeNumber<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  template <class T, class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> T;
};

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct DecodeBoolean<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> bool;
};

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct UnescapeString<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>, Format::yaml> {
  template <class Context>
  auto operator()(std::string, const Context& ctx) const -> std::string;
};

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct DecodeStringView<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  template <class Context>
  auto operator()(const ScalarView&, const Context& ctx) const -> std::string_view;
};

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct DecodeSkipValue<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  using Reader = yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>;

  template <class T, TryPhase Phase>
  auto operator()(DecodeContext<T, Reader, Phase>& ctx) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void;

  template <class T, TryPhase Phase>
  auto operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void;
};

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  using Reader = yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>;
  using State = typename Reader::state_type;

  template <class T>
  static auto try_read_array(State& s, std::span<T> out) -> bool;

  static auto mapping_size_hint(const State& s) noexcept -> std::size_t {
    if (s.current >= s.events.size()) return 0;
    const auto end = s.events[s.current].link();
    return end > s.current && end < s.events.size() ? (end - s.current - 1) / 2 : 0;
  }

  using C = detail::NativeContext;

  auto try_decode_document(Reader& reader, State& s, std::string_view input, types::Dom& out) const
      -> bool
    requires(!CheckKeys && N <= 128);

  template <class IntT>
  static HOSQ_ALWAYS_INLINE auto read_scalar_int(const auto& ev, IntT& out) noexcept -> bool;

  static HOSQ_ALWAYS_INLINE auto read_scalar_double(const auto& ev, double& out) noexcept -> bool;

  static HOSQ_ALWAYS_INLINE auto event_string(const State& s, std::size_t idx) noexcept
      -> std::string_view;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto try_decode_local(Value& value, const State& s, std::size_t& cur,
                                                  std::size_t end_limit) -> bool;

  template <class Value>
    requires(::hosq::detail::TypedNumArrayPipelineInfo<typename Value::decoder_type>::value ||
             ::hosq::detail::DocumentArray<typename Value::decoder_type>::text ||
             ::hosq::detail::DocumentArray<typename Value::decoder_type>::value)
  HOSQ_ALWAYS_INLINE auto decode_named_match(Value& value, Reader&, State& s) const -> bool;

  template <bool SkipUnknown, class... Entries>
    requires(!SkipUnknown && sizeof...(Entries) > 0 && sizeof...(Entries) <= 8)
  auto decode_projection_members(std::tuple<Entries&...>& fields, Reader&, State& s,
                                 ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool;

  template <class... Entries, class Fallback>
  auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader&, State& s,
                              Fallback& fallback, std::size_t* prefix = nullptr) const -> bool;

 private:
  template <class Step>
  using ScalarOnce = Pipeline<scan::detail::ScanScalar{}, Step{}, store::detail::OnceImpl{}>;

  template <bool Floating, class Number>
  static HOSQ_ALWAYS_INLINE auto read_number(const auto& ev, Number& out) noexcept -> bool;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto decode_local_scalar(Value& value, const State& s, std::size_t index)
      -> bool;

  template <class Value>
  static HOSQ_ALWAYS_INLINE auto decode_local_array(Value& value, const State& s, std::size_t first,
                                                    std::size_t end) -> bool;

  static auto object_end(const State& s) noexcept -> std::size_t;

  static void finish_container(State& s, std::size_t end);
};

}  // namespace ext

static_assert(ReaderConcept<yaml::Reader<>>);

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
struct ReaderErrorAccess<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>> {
  template <class State>
  static auto get(const yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>&, const State& state)
      -> ErrorState {
    return {state.failure.code};
  }

  template <class State>
  static void report(const yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>&, const State& state,
                     ErrorInfo error) {
    if (state.failure.is_ok()) state.failure = error;
  }
};

}  // namespace hosq::detail

namespace hosq::yaml::reader_impl {

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::current_token(const state_type& s) const
    -> const Token& {
  return s.token;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::input(const state_type& s) const -> BytesView {
  return BytesView::from_string_view(s.input);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, CheckKeys, CheckUtf8>::report_error(const state_type& s, Error e) const {
  if (s.failure.is_ok()) s.failure = e;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, CheckKeys, CheckUtf8>::clear_error(const state_type& s) const noexcept {
  s.failure = ::hosq::detail::ErrorInfo::ok();
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::error(const state_type& s) const -> Error {
  return static_cast<Error>(s.failure);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_semantic(const state_type& s,
                                                           SemanticNumber& output) const -> bool {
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

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_semantic(const state_type& s, bool& output) const
    -> bool {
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

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_semantic(const state_type& s,
                                                           std::nullptr_t&) const -> bool {
  if (s.failure) return false;
  if (s.token.type == TokenType::Scalar &&
      s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::null))
    return true;
  report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected null"});
  return false;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
void Reader<MaxDepth, CheckKeys, CheckUtf8>::report_error_info(const state_type& s,
                                                               ::hosq::detail::ErrorInfo error) {
  if (s.failure.is_ok()) s.failure = error;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::fail(state_type& s, ErrorCode code,
                                                  std::string_view why) -> bool {
  if (s.failure.is_ok()) s.failure = ::hosq::detail::ErrorInfo{code, s.pos, why};
  s.token = {s.pos, 0, TokenType::Error, 0};
  return false;
}

}  // namespace hosq::yaml::reader_impl

namespace hosq::ext {

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T, class Context>
auto DecodeNumber<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> T {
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

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeBoolean<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> bool {
  auto& s = ctx.reader_state();
  if (s.token.context == static_cast<std::uint8_t>(::hosq::detail::NativeContext::boolean))
    return std::get<bool>(s.scalar);
  ::hosq::detail::report_reader_error(
      ctx.reader(), s, {ErrorCode::type_mismatch, s.token.offset, "expected boolean"});
  return false;
}

}  // namespace hosq::ext

namespace hosq::yaml::reader_impl {

template <class R, bool Direct>
struct Parser {
  using state_type = typename R::state_type;
  using Event = typename R::Event;
  using TaggedNode = typename R::TaggedNode;
  using C = ::hosq::detail::NativeContext;
  using Output = std::conditional_t<Direct, ::hosq::detail::DomNodeVector, std::pmr::vector<Event>>;
  static constexpr std::size_t max_depth = R::options.max_depth;

  Parser(state_type& state, Output& sink);

  Parser(const Parser&) = delete;
  Parser(Parser&&) = delete;
  auto operator=(const Parser&) -> Parser& = delete;
  auto operator=(Parser&&) -> Parser& = delete;
  ~Parser() = default;
  state_type& s;
  std::string_view in;
  std::size_t pos = 0;

  // A numeric line must look ahead for a folded continuation. A parent
  // sequence or mapping may revisit that same line after a dedent.
  std::size_t next_line = std::string_view::npos;
  std::size_t next_content = 0;

  std::map<std::string_view, std::size_t> anchors{};
  // Keep definitions in source order so an implicit pair can relocate only
  // the anchors in its key, including names rebound inside that key.
  std::vector<std::size_t> anchor_nodes{};
  bool has_alias = false;

  // An exclusive DOM consumes resolved nodes as they are parsed. Other
  // consumers need the tape for cursor traversal, tags and alias expansion.
  Output& output;
  // Until close_node, an open collection stores its parent in next_sibling
  // and its most recent child in index. Indices survive node buffer growth.
  std::uint32_t parent = ::hosq::detail::kDomNullIdx;
  bool declined = false;
  bool has_escapes = false;
  std::string_view pending_tag{};
  std::string_view last_anchor{};
  std::size_t anchor_index = std::string_view::npos;

  void emit_tagged(Event ev);
  auto copy_alias(std::string_view name) -> bool;

  auto require_tape() -> bool {
    declined = true;
    return false;
  }

  void emit_node(const Event& e);
  void close_node(std::size_t begin);

  static constexpr std::uint8_t pooled_string = 1;
  static constexpr std::uint8_t escaped_string = 2;

  static auto compact_escapes(char* start, std::uint32_t length) -> std::uint32_t;
  auto defer_escapes(std::size_t body) -> bool;
  void commit_strings(char* bytes);

  // Only these escapes consume exactly two source bytes and emit one.
  static constexpr auto simple_escape = []() -> auto {
    std::array<std::int8_t, 256> table{};
    table.fill(-1);
    for (const auto c : std::string_view("\"\\/ \t")) table[static_cast<unsigned char>(c)] = c;
    table['0'] = '\0';
    table['a'] = '\a';
    table['b'] = '\b';
    table['t'] = '\t';
    table['n'] = '\n';
    table['v'] = '\v';
    table['f'] = '\f';
    table['r'] = '\r';
    table['e'] = '\x1b';
    return table;
  }();

  [[nodiscard]] auto name_end(std::size_t start) const -> std::size_t;

  [[nodiscard]] auto at_property() const -> bool;

  [[nodiscard]] auto property_end(std::size_t start) const -> std::size_t;

  struct Bindings {
    std::size_t anchors;
    std::size_t tags;
  };

  [[nodiscard]] auto bindings() const -> Bindings;

  auto parse_property(Bindings first = {0, 0}) -> bool;

  static constexpr std::string_view yaml_prefix = "tag:yaml.org,2002:";
  static constexpr std::string_view letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

  static constexpr std::string_view scheme_chars =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+.-";

  static auto valid_tag_prefix(std::string_view prefix, bool partial = false) -> bool;

  static auto valid_tag_chars(std::string_view suffix, bool verbatim) -> bool;

  void resolve_tags();

  auto parse_reference() -> bool;

  // Compute expanded container heights once in tape order. Every alias
  // refers to a completed node, whose closing event already has its height.
  void check_alias_depth();

  auto fail(ErrorCode code, std::string_view why,
            std::size_t offset = std::numeric_limits<std::size_t>::max()) -> bool;

  [[nodiscard]] auto eof() const noexcept -> bool;

  [[nodiscard]] auto peek(std::size_t delta = 0) const noexcept -> char;

  static auto is_blank(char c) noexcept -> bool;

  static auto is_break(char c) noexcept -> bool;

  void skip_inline_spaces() noexcept;

  auto finish_line() -> bool;

  void skip_to_eol() noexcept;

  auto consume_eol() noexcept -> bool;

  auto skip_trivia_and_indent() -> std::size_t;

  [[nodiscard]] auto at_line_start() const noexcept -> bool;

  [[nodiscard]] auto at_doc_marker(std::string_view marker) const noexcept -> bool;

  [[nodiscard]] auto at_document_boundary() const noexcept -> bool;

  void close_collection(std::size_t begin, std::size_t width = 0);

  void emit_null(std::size_t offset);

  void emit_pooled_span(std::size_t offset, std::size_t raw_len, std::size_t pool_start);

  struct PoolAppend {
    explicit PoolAppend(std::string& out);

    PoolAppend(const PoolAppend&) = delete;
    PoolAppend(PoolAppend&&) = delete;
    auto operator=(const PoolAppend&) -> PoolAppend& = delete;
    auto operator=(PoolAppend&&) -> PoolAppend& = delete;

    ~PoolAppend();

    std::string* buffer;
    std::size_t start;
    bool committed = false;
  };

  void emit_raw_string(std::size_t offset, std::size_t len);

  [[nodiscard]] auto plain_safe(std::size_t at, bool flow) const noexcept -> bool;

  auto valid_plain_start(std::size_t offset, bool flow) -> bool;

  // Learn density only after a full block, so a large first scalar stays cheap.
  [[nodiscard]] auto estimated_capacity() const -> std::size_t {
    // A prefix of regular mappings is more representative than a single
    // column of numbers. Leave more slack for long runs of similar scalars.
    const auto sample = in.substr(0, pos);
    const bool records = pos < 4096 && std::count(sample.begin(), sample.end(), ':') >= 8;
    const auto scale = records ? 34U : pos >= 16384 ? 36U : 40U;
    const auto width = std::max(std::size_t{7} * 8, pos / scale);
    return std::clamp<std::size_t>(in.size() / width * 8 + 16, 512, 1U << 19);
  }

  HOSQ_ALWAYS_INLINE void emit(const Event& e) {
    if (output.size() == 256 && output.capacity() == 256) [[unlikely]]
      output.reserve(estimated_capacity());
    if constexpr (Direct) {
      if (!pending_tag.empty()) [[unlikely]]
        return emit_tagged(e);
      emit_node(e);
    } else {
      output.push_back(e);
    }
  }

  void emit_typed_plain(std::size_t offset, std::string_view text);

  static auto resolve_scalar(Event& ev, std::string_view text, bool force_float = false) -> C;

  static void append_utf8(std::string& out, std::uint32_t cp);

  auto parse_hex(unsigned digits, std::uint32_t& out) -> bool;

  // Leave pos at the first content byte, or restore it if the next line
  // belongs to the enclosing collection.
  auto continuation_breaks(std::size_t min_indent) -> std::size_t;

  static void append_fold(std::string& out, std::size_t breaks, bool escaped = false);

  auto fold_quoted(std::string& out, std::size_t min_indent, std::size_t keep, bool escaped = false)
      -> bool;

  auto parse_double_escape(std::string& out, std::size_t min_indent) -> bool;

  // The stream has already been validated. Only quote, escape, and line
  // breaks can end an ordinary run in a double-quoted YAML scalar.
  static auto double_quoted_prefix(std::string_view text) noexcept -> std::size_t;

  auto parse_double_quoted(std::size_t min_indent) -> bool;

  auto parse_single_quoted(std::size_t min_indent) -> bool;

  auto parse_block_scalar(std::size_t min_indent) -> bool;

  auto parse_flow_value(std::size_t depth, std::size_t min_indent) -> bool;

  // Recognize one complete plain decimal line. The lookahead rules out
  // multiline folding. Leave every other scalar (and error) to parse_plain.
  auto try_emit_line_number(std::size_t min_indent) -> bool;

  auto parse_plain(std::size_t min_indent, bool flow) -> bool;

  auto skip_flow_ws(std::size_t min_indent) -> bool;

  auto parse_flow_key(std::size_t depth, std::size_t min_indent, char close, bool explicit_key)
      -> bool;

  auto parse_pair_value(std::size_t depth, std::size_t min_indent, char close) -> bool;

  auto try_emit_flow_decimal() -> bool;

  auto parse_sequence_entry(std::size_t depth, std::size_t min_indent) -> bool;

  auto valid_implicit_key(std::size_t start) -> bool;

  auto open_mapping_around_key(std::size_t start, std::size_t begin, std::size_t depth,
                               Bindings first) -> bool;

  auto parse_mapping_entry(std::size_t depth, std::size_t min_indent) -> bool;

  template <char Close>
  auto parse_flow_collection(std::size_t depth, std::size_t min_indent) -> bool;

  [[nodiscard]] auto starts_flow_collection() const -> bool;

  [[nodiscard]] auto at_value_indicator() const -> bool;

  auto valid_block_collection_key(std::size_t start) -> bool;

  // A flow collection at a block boundary can be the whole node or its key.
  // Only the separator following the parsed collection distinguishes them.
  auto parse_block_flow_node(std::size_t indent, std::size_t depth, std::size_t min_indent) -> bool;

  [[nodiscard]] auto find_mapping_colon() const noexcept -> std::size_t;

  [[nodiscard]] auto at_block_map() const noexcept -> bool;

  [[nodiscard]] auto at_seq_item() const noexcept -> bool;

  auto parse_inline_node(std::size_t depth, std::size_t min_flow_indent, bool indentless_seq = false)
      -> bool;

  auto parse_block_seq(std::size_t seq_indent, std::size_t depth) -> bool;

  [[nodiscard]] auto at_explicit_key() const noexcept -> bool;

  // Preserve the colon found during lookahead so a long plain or quoted
  // key is scanned for its separator only once.
  struct BlockKey {
    enum class Kind { none, explicit_key, collection, scalar };
    Kind kind;
    std::size_t colon = std::string_view::npos;
  };

  [[nodiscard]] auto block_key() const -> BlockKey;

  enum class EntryKind { sequence, explicit_pair, value };

  auto parse_indented_node(std::size_t depth, std::size_t min_indent, bool indentless_seq,
                           bool after_property = false) -> bool;

  auto parse_entry_node(std::size_t indent, std::size_t depth, EntryKind kind) -> bool;

  auto parse_scalar_key(std::size_t min_indent, std::size_t colon) -> bool;

  auto parse_block_pair(std::size_t indent, std::size_t depth, BlockKey key) -> bool;

  auto parse_block_map_tail(std::size_t indent, std::size_t depth, std::size_t begin) -> bool;

  auto parse_node(std::size_t indent, std::size_t depth, std::size_t min_flow_indent,
                  bool indentless_seq = false) -> bool;

  auto directive_word() -> std::string_view;

  auto parse_directives(std::size_t& indent) -> bool;

  auto consume_document_end() -> bool;

  // End markers may also appear in a stream prefix without ending a document.
  auto skip_stream_prefix() -> std::size_t;

  void parse_document(bool single);
};

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::Span::set(Token value) noexcept {
  offset = value.offset;
  length = value.length;
  type = value.type;
  context = value.context;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::Span::get() const noexcept -> Token {
  return {.offset = offset, .length = length, .type = type, .context = context};
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::Span::direct_scalar(
    C expected) const noexcept -> bool {
  return !is_alias && !has_tag && type == TokenType::Scalar &&
         context == static_cast<std::uint8_t>(expected);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class T>
consteval auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::kind_of() -> ScalarKind {
  if constexpr (std::same_as<T, std::int64_t>) return ScalarKind::i64;
  if constexpr (std::same_as<T, std::uint64_t>) return ScalarKind::u64;
  if constexpr (std::same_as<T, double>) return ScalarKind::f64;
  static_assert(std::same_as<T, std::int64_t> || std::same_as<T, std::uint64_t> ||
                std::same_as<T, double> || std::same_as<T, bool>);
  return ScalarKind::boolean;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::clear_scalar() noexcept {
  token.kind = ScalarKind::none;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class T>
void Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::set_scalar(T value) noexcept {
  token.kind = kind_of<T>();
  if constexpr (std::same_as<T, bool>)
    payload = value;
  else
    payload = std::bit_cast<std::uint64_t>(value);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class T>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::is_scalar() const noexcept -> bool {
  return token.kind == kind_of<T>();
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class T>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::scalar_as() const noexcept -> T {
  if constexpr (std::same_as<T, bool>)
    return payload != 0;
  else
    return std::bit_cast<T>(payload);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::scalar_value() const noexcept -> Scalar {
  switch (token.kind) {
    case ScalarKind::i64:
      return scalar_as<std::int64_t>();
    case ScalarKind::u64:
      return scalar_as<std::uint64_t>();
    case ScalarKind::f64:
      return scalar_as<double>();
    case ScalarKind::boolean:
      return scalar_as<bool>();
    case ScalarKind::none:
      return {};
  }
  return {};
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::TaggedNode::expand_into(std::string& tag) const {
  tag.assign(prefix);
  // Only shorthand suffixes escape YAML flow indicators and '!'.
  // URI escapes in the prefix or a verbatim tag retain their spelling.
  auto rest = suffix;
  if (!prefix.empty()) {
    for (auto offset = rest.find('%'); offset != rest.npos; offset = rest.find('%')) {
      tag.append(rest.substr(0, offset));
      rest.remove_prefix(offset);
      unsigned byte = 0;
      std::from_chars(rest.data() + 1, rest.data() + 3, byte, 16);
      const auto c = static_cast<char>(byte);
      if (std::string_view("![],{}").find(c) != rest.npos)
        tag.push_back(c);
      else
        tag.append(rest.substr(0, 3));
      rest.remove_prefix(3);
    }
  }
  tag.append(rest);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::state_type::checkpoint() const -> Checkpoint {
  return {aliases, cursor, current, tag, token, scalar};
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::state_type::rollback(Checkpoint c) {
  aliases = std::move(c.aliases);
  cursor = c.cursor;
  current = c.current;
  tag = std::move(c.tag);
  token = c.token;
  scalar = c.scalar;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::reset_stream(state_type& s,
                                                                 input_type in) const {
  // A polymorphic allocator does not propagate on move assignment. A
  // fresh stream must drop the previous tape's allocator along with its data.
  if constexpr (std::is_nothrow_default_constructible_v<state_type>) {
    std::destroy_at(&s);
    std::construct_at(&s);
  } else {
    s = {};
  }
  s.input = in;
  const std::size_t n = in.size();
  const char* data = in.data();
  if (!::hosq::detail::valid_yaml_utf8_simd<CheckUtf8>(in)) {
    if (!validate_stream_scalar(s, in)) return;
  }
  if (n >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
      static_cast<unsigned char>(data[1]) == 0xBB && static_cast<unsigned char>(data[2]) == 0xBF) {
    s.pos = 3;
  }
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
HOSQ_COLD_NOINLINE inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::validate_stream_scalar(
    state_type& s, input_type in) -> bool {
  const std::size_t n = in.size();
  const char* data = in.data();
  std::size_t i = 0;
  std::size_t first_ctrl = n;
  while (i < n) {
    while (n - i >= 8) {
      std::uint64_t w{};
      std::memcpy(&w, data + i, 8);
      const std::uint64_t high = w & 0x8080808080808080ULL;
      const std::uint64_t low = (w - 0x2020202020202020ULL) & 0x8080808080808080ULL;
      const std::uint64_t del = (w + 0x0101010101010101ULL) & 0x8080808080808080ULL;
      if ((high | low | del) != 0) break;
      i += 8;
    }
    if (i >= n) break;
    const auto c = static_cast<unsigned char>(data[i]);
    if (c < 0x80) {
      if ((c < 0x20 && c != '\t' && c != '\n' && c != '\r') || c == 0x7F) {
        if (first_ctrl == n) first_ctrl = i;
      }
      ++i;
      continue;
    }
    if constexpr (!CheckUtf8) {
      ++i;
      continue;
    }
    const std::size_t start = i++;
    unsigned need_bytes = 0;
    unsigned code = 0;
    unsigned minimum = 0;
    if (c >= 0xc2 && c <= 0xdf) {
      need_bytes = 1;
      code = c & 31u;
      minimum = 0x80u;
    } else if (c >= 0xe0 && c <= 0xef) {
      need_bytes = 2;
      code = c & 15u;
      minimum = 0x800u;
    } else if (c >= 0xf0 && c <= 0xf4) {
      need_bytes = 3;
      code = c & 7u;
      minimum = 0x10000u;
    } else {
      s.failure = ::hosq::detail::ErrorInfo{
          .code = ErrorCode::invalid_utf8, .offset = start, .detail = "invalid YAML UTF-8"};
      return false;
    }
    if (need_bytes > n - i) {
      s.failure = ::hosq::detail::ErrorInfo{
          .code = ErrorCode::invalid_utf8, .offset = start, .detail = "invalid YAML UTF-8"};
      return false;
    }
    for (unsigned j = 0; j < need_bytes; ++j) {
      const unsigned b = static_cast<unsigned char>(data[i++]);
      if ((b & 0xc0u) != 0x80u) {
        s.failure = ::hosq::detail::ErrorInfo{
            .code = ErrorCode::invalid_utf8, .offset = i - 1, .detail = "invalid YAML UTF-8"};
        return false;
      }
      code = (code << 6) | (b & 63u);
    }
    if (code < minimum || code > 0x10ffffu || (code >= 0xd800u && code <= 0xdfffu)) {
      s.failure = ::hosq::detail::ErrorInfo{
          .code = ErrorCode::invalid_utf8, .offset = start, .detail = "invalid YAML UTF-8"};
      return false;
    }
  }
  if (first_ctrl != n) [[unlikely]] {
    s.failure = ::hosq::detail::ErrorInfo{.code = ErrorCode::invalid_token,
                                          .offset = first_ctrl,
                                          .detail = "non-printable control character in YAML input"};
    return false;
  }
  return true;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::next_document(state_type& s) const -> bool {
  if (s.failure) return false;
  s.events.clear();
  s.tags.clear();
  s.tag_handles.clear();
  s.warnings.clear();
  s.scalar_pool().clear();
  s.tag.clear();
  s.aliases.clear();
  s.current = std::numeric_limits<std::size_t>::max();
  s.cursor = 0;
  s.scalar = {};
  s.token = {s.pos, 0, TokenType::End, 0};
  return read_document(s, false);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline void Reader<MaxDepth, CheckKeys, CheckUtf8>::reset(state_type& s, input_type in) const {
  auto* storage = s.document_storage;
  reset_stream(s, in);
  if (s.failure) return;
  // The token tape is temporary, but it can reuse the document's overflow
  // blocks on subsequent reads. A standalone cursor keeps its own allocator.
  if (storage && !storage->destination()) {
    s.document_storage = storage;
    std::destroy_at(&s.events);
    std::construct_at(&s.events, storage->resource());
  }
  s.events.reserve(std::min<std::size_t>(in.size() / 7 + 12, 256));
  (void)read_document(s, true);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_string_source(
    const state_type& s, std::string_view& output) const -> bool {
  output = {};
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar || s.token.context != static_cast<std::uint8_t>(C::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  if (s.token.offset > s.input.size() || s.token.length > s.input.size() - s.token.offset) {
    report_error_info(s,
                      {ErrorCode::invalid_state, s.token.offset, "invalid YAML string token span"});
    return false;
  }
  output = s.input.substr(s.token.offset, s.token.length);
  return true;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_string(const state_type& s,
                                                                std::string& output) const -> bool {
  output.clear();
  std::string_view text;
  if (!read_decoded_string(s, text)) return false;
  output.assign(text);
  return true;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_decoded_string(
    const state_type& s, std::string_view& output) const -> bool {
  if (s.failure) return false;
  if (s.token.type != TokenType::Scalar || s.token.context != static_cast<std::uint8_t>(C::string)) {
    report_error_info(s, {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return false;
  }
  output = current_string(s);
  return true;
}

// The parser already resolved every scalar. For an exclusive document root,
// emit its tape directly, without rebuilding Tokens and SemanticNumbers.
// Never borrow a string from the transient decoded pool. Leave the reader
// cursor untouched on a miss so ordinary decoding supplies diagnostics.
template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class Keys>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::capture_document(state_type& s,
                                                              std::size_t max_depth) const -> Dom {
  using namespace ::hosq::detail;
  if (!s.document_storage || !s.document_storage->destination() || s.events.empty() ||
      s.current != 0 || s.cursor != 1 || !s.tags.empty() || !s.aliases.empty() ||
      s.events.size() >= kDomNullIdx || s.input.size() > std::numeric_limits<std::uint32_t>::max())
    return {};
  DomData data;
  // A pooled string may shrink into its own token. Checked keys need
  // decoded values during insertion, so retain their owned path.
  constexpr bool inplace = std::same_as<Keys, PreserveDomKeys>;
  const auto bytes = s.document_storage->input();
  const bool same_input = bytes.data() == s.input.data() && bytes.size() == s.input.size();
  prepare_dom_capture(data, s, same_input && (inplace || s.scalar_pool().empty()));
  if (data.wire.external.empty()) data.arena.reserve(s.input.size());
  data.nodes.reserve(s.events.size());
  // One node per scalar or opening event. Closing events consume no
  // space, aliases fall back before they can expand beyond this bound.
  auto* const nodes = data.nodes.data();
  const auto* event = s.events.data();
  const auto* const end = event + s.events.size();
  std::uint32_t count = 0;
  auto append = [&](auto&& self, std::size_t depth) -> bool {
    if (event == end) return false;
    const auto& e = *event++;
    const auto& t = e.token;
    if (t.is_alias) return false;
    const auto i = count++;
    auto& n = nodes[i];
    if (t.type == TokenType::Scalar) {
      if (static_cast<C>(t.context) == C::string) {
        std::size_t length = t.length;
        std::uint64_t off = t.offset;
        if (t.from_pool) {
          const auto text = e.pooled(s.scalar_pool());
          length = text.size();
          if (length > std::numeric_limits<std::uint32_t>::max()) return false;
          if (data.wire.external.empty())
            off = data.append_bytes(text.data(), length);
          else if (length > t.length || off > bytes.size() || length > bytes.size() - off)
            return false;
        } else if (data.wire.external.empty()) {
          off = data.append_bytes(s.input.data() + t.offset, length);
        }
        n = DomNode::leaf(DomKind::String, 0, count, static_cast<std::uint32_t>(length), off);
      } else {
        n = e.scalar_node(count);
      }
      return true;
    }
    if (depth >= max_depth || e.link() >= s.events.size()) return false;
    const bool object = t.type == TokenType::ObjectBegin;
    if (!object && t.type != TokenType::ArrayBegin) return false;
    const auto* stop = s.events.data() + e.link();
    auto last = kDomNullIdx;
    std::uint32_t children = 0;
    Keys keys;
    while (event < stop) {
      if (object) {
        const auto key = count;
        // A validated string key in the borrowed wire needs no recursive
        // dispatch. Keep pooled strings and non-string keys on the usual path.
        const auto& token = event->token;
        if (!data.wire.external.empty() && !token.from_pool && !token.is_alias &&
            token.type == TokenType::Scalar && static_cast<C>(token.context) == C::string) {
          nodes[key] = DomNode::leaf(DomKind::String, 0, key + 1,
                                     static_cast<std::uint32_t>(token.length), token.offset);
          ++event;
          ++count;
        } else if (!self(self, depth + 1)) {
          return false;
        }
        if constexpr (!std::same_as<Keys, PreserveDomKeys>) {
          data.nodes.set_size_unchecked(count);
          if (!keys.insert(data, key)) return false;
        }
      }
      last = count;
      if (!self(self, depth + 1)) return false;
      ++children;
    }
    if (event != stop) return false;
    ++event;
    n = {
        .kind = object ? DomKind::Object : DomKind::Array, .next_sibling = count, .count = children};
    if (children) nodes[last].next_sibling = kDomNullIdx;
    n.set_children(children ? i + 1 : kDomNullIdx, last);
    return true;
  };
  if (!append(append, 0) || event != end) return {};
  // Keep the original input intact until the entire tape is accepted.
  if (!data.wire.external.empty() && !s.scalar_pool().empty()) {
    for (const auto& e : s.events) {
      if (!e.token.from_pool) continue;
      const auto text = e.pooled(s.scalar_pool());
      if (!text.empty()) std::memcpy(bytes.data() + e.token.offset, text.data(), text.size());
    }
  }
  nodes[0].next_sibling = kDomNullIdx;
  data.nodes.set_size_unchecked(count);
  s.cursor = s.events.size() - 1;
  (void)next_token_impl(s);
  return DomInternalAccess::make(std::move(data));
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::next_token_impl(state_type& s) const -> bool {
  if (s.failure) return false;
  while (!s.aliases.empty() && s.cursor == s.aliases.back().after_target) {
    s.cursor = s.aliases.back().resume;
    s.aliases.pop_back();
  }
  s.tag.clear();
  if (s.cursor >= s.events.size()) {
    s.current = s.events.size();
    s.token = {s.pos, 0, TokenType::End, 0};
    s.scalar = {};
    return true;
  }
  s.current = s.cursor++;
  if (s.events[s.current].token.is_alias) {
    const auto target = s.events[s.current].link();
    const auto& node = s.events[target];
    if (node.token.type != TokenType::Scalar) {
      s.aliases.push_back({node.link() + 1, s.cursor});
      s.cursor = target + 1;
    }
    s.current = target;
  }
  const auto& ev = s.events[s.current];
  s.token = ev.token.get();
  s.scalar = ev.scalar_value();
  if (ev.token.has_tag) {
    const auto node = std::ranges::lower_bound(s.tags, s.current, {}, &TaggedNode::index);
    node->expand_into(s.tag);
    if (ev.token.from_pool) s.scalar = node->scalar;
  }
  return true;
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
template <class Handlers, class Scan, class Deferred>
auto Reader<MaxDepth, CheckKeys, CheckUtf8>::match_const_key(state_type& s, Handlers& handlers,
                                                             Scan&&, Deferred) const -> bool {
  if (s.token.type != TokenType::Scalar || s.token.context != static_cast<std::uint8_t>(C::string))
    return false;
  return meta::match(current_string(s), handlers);
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::current_string(const state_type& s) noexcept
    -> std::string_view {
  if (s.current < s.events.size() && s.events[s.current].token.from_pool) {
    const auto& ev = s.events[s.current];
    return ev.pooled(s.scalar_pool());
  }
  return {s.input.data() + s.token.offset, s.token.length};
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::read_document(state_type& s, bool single)
    -> bool {
  Parser<Reader, false> parser{s, s.events};
  parser.parse_document(single);
  s.pos = parser.pos;
  if (!s.failure) parser.resolve_tags();
  if (!s.failure && parser.has_alias) parser.check_alias_depth();
  return !s.failure && !s.events.empty();
}

template <class R, bool Direct>
inline Parser<R, Direct>::Parser(state_type& state, Output& sink)
    : s(state), in(state.input), pos(state.pos), output(sink) {}

template <class R, bool Direct>
inline auto Parser<R, Direct>::name_end(std::size_t start) const -> std::size_t {
  const auto end = in.find_first_of(" \t\r\n[]{},", start);
  return end == in.npos ? in.size() : end;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_property() const -> bool {
  return peek() == '&' || peek() == '!';
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::property_end(std::size_t start) const -> std::size_t {
  if (in.size() - start < 2 || in[start] != '!' || in[start + 1] != '<') return name_end(start + 1);
  const auto end = in.find_first_of("> \t\r\n", start + 2);
  if (end == in.npos) return in.size();
  return end + (in[end] == '>');
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::bindings() const -> Bindings {
  return {anchor_nodes.size(), s.tags.size()};
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_property(Bindings first) -> bool {
  if constexpr (Direct) {
    if (peek() == '&') return parse_reference();
    if (!pending_tag.empty() || !s.tag_handles.empty()) return require_tape();
    const auto end = property_end(pos);
    const auto tag = in.substr(pos, end - pos);
    if (tag != "!" && tag != "!!str" && tag != "!!int" && tag != "!!float" && tag != "!!bool" &&
        tag != "!!null" && tag != "!!seq" && tag != "!!map")
      return require_tape();
    pending_tag = tag;
    pos = end;
    return true;
  }
  const auto index = s.events.size();
  const auto start = pos;
  if (peek() == '&') {
    if (anchor_nodes.size() > first.anchors && anchor_nodes.back() == index)
      return fail(ErrorCode::invalid_token, "duplicate YAML anchor");
    return parse_reference();
  }
  if (s.tags.size() > first.tags && s.tags.back().index == index)
    return fail(ErrorCode::invalid_token, "duplicate YAML tag");
  pos = property_end(pos);
  const auto spelling = in.substr(start, pos - start);
  TaggedNode node{index, start, {}, spelling};
  if (spelling.starts_with("!<")) {
    if (!spelling.ends_with('>') || spelling.size() < 4)
      return fail(ErrorCode::invalid_token, "invalid YAML verbatim tag", start);
    node.suffix = spelling.substr(2, spelling.size() - 3);
    if (!valid_tag_prefix(node.suffix) || node.suffix == "!")
      return fail(ErrorCode::invalid_token, "invalid YAML verbatim tag", start);
  } else if (spelling != "!") {
    const auto end = spelling.find('!', 1);
    const auto handle = spelling.substr(0, end == spelling.npos ? 1 : end + 1);
    node.suffix = spelling.substr(handle.size());
    if (!valid_tag_chars(node.suffix, false))
      return fail(ErrorCode::invalid_token, "invalid YAML tag suffix", start);
    const auto declared = s.tag_handles.find(handle);
    if (declared != s.tag_handles.end()) {
      node.prefix = declared->second;
      // A global prefix may end partway through the URI scheme.
      if (!node.prefix.starts_with('!') && node.prefix.find(':') == node.prefix.npos) {
        const auto colon = node.suffix.find(':');
        if (colon == node.suffix.npos ||
            node.suffix.substr(0, colon).find_first_not_of(scheme_chars) != node.suffix.npos)
          return fail(ErrorCode::invalid_token, "expanded YAML tag needs a URI scheme", start);
      }
    } else if (handle == "!")
      node.prefix = "!";
    else if (handle == "!!")
      node.prefix = yaml_prefix;
    else
      return fail(ErrorCode::invalid_token, "undeclared YAML tag handle", start);
  }
  s.tags.push_back(node);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::valid_tag_prefix(std::string_view prefix, bool partial) -> bool {
  if (!valid_tag_chars(prefix, true)) return false;
  if (prefix.starts_with('!')) return true;
  const auto colon = prefix.find(':');
  return (partial || colon != prefix.npos) && letters.find(prefix.front()) != letters.npos &&
         prefix.substr(0, colon).find_first_not_of(scheme_chars) == prefix.npos;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::valid_tag_chars(std::string_view suffix, bool verbatim) -> bool {
  constexpr std::string_view hex = "0123456789abcdefABCDEF";
  constexpr std::string_view punctuation = "-#;/?:@&=+$_.~*'()";
  if (suffix.empty()) return false;
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    const char c = suffix[i];
    if (c == '%') {
      if (suffix.size() - i < 3 || hex.find(suffix[i + 1]) == hex.npos ||
          hex.find(suffix[i + 2]) == hex.npos)
        return false;
      i += 2;
    } else if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                 punctuation.find(c) != punctuation.npos ||
                 (verbatim && std::string_view("!,[]").find(c) != suffix.npos))) {
      return false;
    }
  }
  return true;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::resolve_tags() {
  std::string expanded;
  for (auto& node : s.tags) {
    auto& ev = s.events[node.index];
    ev.token.has_tag = true;
    // Application handles need expansion only when their event is read.
    if (!yaml_prefix.starts_with(node.prefix.substr(0, yaml_prefix.size()))) continue;
    node.expand_into(expanded);
    std::string_view type = expanded;
    const auto offset = node.offset;
    if (type != "!") {
      if (!type.starts_with(yaml_prefix)) continue;
      type.remove_prefix(yaml_prefix.size());
      if (type != "str" && type != "int" && type != "float" && type != "bool" && type != "null" &&
          type != "seq" && type != "map") {
        // Non-Core tags retain the node value for YAML-aware pipelines.
        continue;
      }
    }
    if ((ev.token.type == TokenType::ObjectBegin && (type == "map" || type == "!")) ||
        (ev.token.type == TokenType::ArrayBegin && (type == "seq" || type == "!")))
      continue;
    if (ev.token.type == TokenType::Scalar) {
      if (type == "str" || type == "!") {
        ev.token.context = static_cast<std::uint8_t>(C::string);
        ev.clear_scalar();
        continue;
      }
      const auto value = ev.token.from_pool ? ev.pooled(s.scalar_pool())
                                            : in.substr(ev.token.offset, ev.token.length);
      auto resolved = ev;
      const C context = resolve_scalar(resolved, value, type == "float");
      if ((type == "null" && context == C::null) || (type == "bool" && context == C::boolean) ||
          (type == "int" && context == C::number && !resolved.template is_scalar<double>()) ||
          (type == "float" && resolved.template is_scalar<double>())) {
        if (ev.token.from_pool)
          node.scalar = resolved.scalar_value();
        else
          ev = resolved;
        ev.token.context = static_cast<std::uint8_t>(context);
        continue;
      }
    }
    fail(ErrorCode::invalid_token, "YAML tag does not match node", offset);
    return;
  }
}

// Core tags without handle expansion can be resolved as the node arrives.
// A miss leaves the input intact for the event reader's diagnostics.
template <class R, bool Direct>
inline void Parser<R, Direct>::emit_tagged(Event ev) {
  const auto tag = std::exchange(pending_tag, {});
  auto& t = ev.token;
  if (t.type != TokenType::Scalar) {
    if (tag != "!" && tag != (t.type == TokenType::ArrayBegin ? "!!seq" : "!!map")) declined = true;
  } else if (tag == "!!str" || tag == "!") {
    t.context = static_cast<std::uint8_t>(C::string);
  } else {
    if (t.from_pool) {
      // The event reader retains separately decoded and resolved values.
      declined = true;
    } else {
      const auto kind = resolve_scalar(ev, in.substr(t.offset, t.length), tag == "!!float");
      const bool real = ev.template is_scalar<double>();
      if (!((tag == "!!bool" && kind == C::boolean) || (tag == "!!null" && kind == C::null) ||
            (tag == "!!int" && kind == C::number && !real) || (tag == "!!float" && real)))
        declined = true;
      t.context = static_cast<std::uint8_t>(kind);
    }
  }
  emit_node(ev);
}

// Reuse the most recent complete scalar or flat collection. Complex
// references use the event reader's cycle detection and expansion stack.
template <class R, bool Direct>
inline auto Parser<R, Direct>::copy_alias(std::string_view name) -> bool {
  using namespace ::hosq::detail;
  if (name != last_anchor || anchor_index >= output.size() || !pending_tag.empty())
    return require_tape();
  const auto scalar = [](const DomNode& n) -> bool {
    return !n.is_container() && (n.kind != DomKind::String || n.aux == 0);
  };
  auto node = output[anchor_index];
  const auto index = static_cast<std::uint32_t>(output.size());
  if (scalar(node)) {
    node.next_sibling = index + 1;
    output.push_back(node);
  } else {
    if (!node.is_container()) return require_tape();
    std::size_t depth = 0;
    for (auto i = parent; i != kDomNullIdx; i = output[i].next_sibling) {
      if (i == anchor_index || ++depth >= max_depth) return require_tape();
    }
    const auto count = static_cast<std::size_t>(node.count) * (node.kind == DomKind::Object ? 2 : 1);
    if (count >= kDomNullIdx - index || count > output.size() - anchor_index - 1)
      return require_tape();
    const auto end = index + static_cast<std::uint32_t>(count);
    node.next_sibling = end + 1;
    if (count) node.set_children(index + 1, end);
    output.reserve(end + 1);
    output.push_back(node);
    for (std::size_t i = 1; i <= count; ++i) {
      auto value = output[anchor_index + i];
      if (!scalar(value)) return require_tape();
      value.next_sibling = i == count ? kDomNullIdx : static_cast<std::uint32_t>(index + i + 1);
      output.push_back(value);
    }
  }
  if (parent != kDomNullIdx) {
    ++output[parent].count;
    output[parent].index = index;
  }
  has_alias = true;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_reference() -> bool {
  const auto start = pos++;
  pos = name_end(pos);
  const auto name = in.substr(start + 1, pos - start - 1);
  if (name.empty()) return fail(ErrorCode::invalid_token, "expected YAML anchor name", start);
  // UTF-8 was checked at reset. YAML names exclude control characters,
  // the byte order mark and the two noncharacters at the end of the BMP.
  for (std::size_t i = 0; i < name.size(); ++i) {
    const auto byte = static_cast<unsigned char>(name[i]);
    const auto suffix = name.substr(i);
    if (byte < 0x20 || byte == 0x7f ||
        (byte == 0xc2 && static_cast<unsigned char>(name[i + 1]) < 0xa0 &&
         static_cast<unsigned char>(name[i + 1]) != 0x85) ||
        suffix.starts_with("\xef\xbb\xbf") || suffix.starts_with("\xef\xbf\xbe") ||
        suffix.starts_with("\xef\xbf\xbf"))
      return fail(ErrorCode::invalid_token, "invalid YAML anchor name", start + 1 + i);
  }
  if constexpr (Direct) {
    if (in[start] == '*') return copy_alias(name);
    if (anchor_index == output.size()) return require_tape();
    last_anchor = name;
    anchor_index = output.size();
    return true;
  }
  if (in[start] == '&') {
    anchors.insert_or_assign(name, anchor_nodes.size());
    anchor_nodes.push_back(s.events.size());
    return true;
  }
  const auto found = anchors.find(name);
  if (found == anchors.end()) return fail(ErrorCode::invalid_token, "undefined YAML alias", start);
  const auto target = anchor_nodes[found->second];
  if (target == s.events.size() ||
      (s.events[target].token.type != TokenType::Scalar && s.events[target].link() == 0))
    return fail(ErrorCode::unsupported_feature, "cyclic YAML alias", start);
  Event ev;
  ev.token.offset = start;
  ev.payload = target;
  ev.token.is_alias = true;
  emit(ev);
  has_alias = true;
  return true;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::check_alias_depth() {
  std::vector<std::size_t> heights;
  for (auto& ev : s.events) {
    std::size_t height = 0;
    if (ev.token.is_alias) {
      const auto& node = s.events[ev.link()];
      if (node.token.type != TokenType::Scalar) height = s.events[node.link()].link();
      if (height > max_depth - heights.size()) {
        fail(ErrorCode::depth_limit_exceeded, "YAML alias depth", ev.token.offset);
        return;
      }
    } else if (ev.token.type == TokenType::ArrayBegin || ev.token.type == TokenType::ObjectBegin) {
      heights.push_back(1);
      continue;
    } else if (ev.token.type == TokenType::ArrayEnd || ev.token.type == TokenType::ObjectEnd) {
      height = heights.back();
      heights.pop_back();
      ev.payload = height;
    }
    if (!heights.empty()) heights.back() = std::max(heights.back(), height + 1);
  }
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::fail(ErrorCode code, std::string_view why, std::size_t offset)
    -> bool {
  const auto at = offset == std::numeric_limits<std::size_t>::max() ? pos : offset;
  if (s.failure.is_ok())
    s.failure = ::hosq::detail::ErrorInfo{.code = code, .offset = at, .detail = why};
  return false;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::eof() const noexcept -> bool {
  return pos >= in.size();
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::peek(std::size_t delta) const noexcept -> char {
  return pos + delta < in.size() ? in[pos + delta] : '\0';
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::is_blank(char c) noexcept -> bool {
  return c == ' ' || c == '\t';
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::is_break(char c) noexcept -> bool {
  return c == '\n' || c == '\r';
}

template <class R, bool Direct>
inline void Parser<R, Direct>::skip_inline_spaces() noexcept {
  while (!eof() && is_blank(peek())) ++pos;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::finish_line() -> bool {
  const auto start = pos;
  skip_inline_spaces();
  if (pos != start && peek() == '#') skip_to_eol();
  return eof() || consume_eol() || fail(ErrorCode::unexpected_token, "expected end of YAML line");
}

template <class R, bool Direct>
inline void Parser<R, Direct>::skip_to_eol() noexcept {
  while (pos < in.size() && in[pos] != '\n' && in[pos] != '\r') ++pos;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::consume_eol() noexcept -> bool {
  if (pos < in.size() && in[pos] == '\r') {
    ++pos;
    if (pos < in.size() && in[pos] == '\n') ++pos;
    return true;
  }
  if (pos < in.size() && in[pos] == '\n') {
    ++pos;
    return true;
  }
  return false;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::skip_trivia_and_indent() -> std::size_t {
  if (pos == next_line) {
    pos = next_content;
    return next_content - next_line;
  }
  while (true) {
    std::size_t indent = 0;
    while (pos < in.size() && in[pos] == ' ') {
      ++pos;
      ++indent;
    }
    if (peek() == '\t') {
      skip_inline_spaces();
      if (peek() != '#' && (at_seq_item() || at_block_map())) {
        fail(ErrorCode::invalid_token, "tab in YAML block indentation");
        return 0;
      }
    }
    if (pos < in.size() && in[pos] == '#') {
      skip_to_eol();
    }
    if (consume_eol()) continue;
    return indent;
  }
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_line_start() const noexcept -> bool {
  if (pos == 0 || is_break(in[pos - 1])) return true;
  return pos >= 3 && static_cast<unsigned char>(in[pos - 3]) == 0xEF &&
         static_cast<unsigned char>(in[pos - 2]) == 0xBB &&
         static_cast<unsigned char>(in[pos - 1]) == 0xBF && (pos == 3 || is_break(in[pos - 4]));
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_doc_marker(std::string_view marker) const noexcept -> bool {
  if (!at_line_start()) return false;
  if (in.size() - pos < 3 || std::string_view(in.data() + pos, 3) != marker) return false;
  if (pos + 3 == in.size()) return true;
  const char next = in[pos + 3];
  return next == ' ' || next == '\t' || next == '\r' || next == '\n';
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_document_boundary() const noexcept -> bool {
  const auto first = peek();
  return (first == '-' && at_doc_marker("---")) || (first == '.' && at_doc_marker("..."));
}

template <std::size_t MaxDepth, bool CheckKeys, bool CheckUtf8>
inline auto Reader<MaxDepth, CheckKeys, CheckUtf8>::Event::scalar_node(std::uint32_t next) const
    -> ::hosq::detail::DomNode {
  using ::hosq::detail::DomNode;
  switch (static_cast<C>(token.context)) {
    case C::number: {
      const auto kind =
          token.kind == ScalarKind::f64 ? DomKind::Double
          : token.kind == ScalarKind::u64 &&
                  payload > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
              ? DomKind::Uint64
              : DomKind::Int64;
      return DomNode::leaf(kind, 0, next, 0, payload);
    }
    case C::boolean:
      return DomNode::leaf(DomKind::Bool, static_cast<std::uint8_t>(payload), next, 0, 0);
    default:
      return DomNode::leaf(DomKind::Null, 0, next, 0, 0);
  }
}

template <class R, bool Direct>
HOSQ_ALWAYS_INLINE void Parser<R, Direct>::emit_node(const Event& e) {
  using namespace ::hosq::detail;
  const auto next = static_cast<std::uint32_t>(output.size() + 1);
  const auto& t = e.token;
  if (parent != kDomNullIdx) {
    auto& collection = output[parent];
    ++collection.count;
    collection.index = next - 1;
  }
  if (t.type != TokenType::Scalar) {
    output.push_back({.kind = t.type == TokenType::ObjectBegin ? DomKind::Object : DomKind::Array,
                      .next_sibling = parent});
    parent = next - 1;
  } else if (static_cast<C>(t.context) == C::string) {
    const auto length = t.from_pool ? e.link() : t.length;
    if (length > t.length) declined = true;
    // Until commit, aux marks strings waiting for their decoded bytes.
    output.push_back(DomNode::leaf(DomKind::String, t.from_pool && length ? pooled_string : 0, next,
                                   static_cast<std::uint32_t>(length), t.offset));
  } else {
    output.push_back(e.scalar_node(next));
  }
}

template <class R, bool Direct>
inline void Parser<R, Direct>::close_node(std::size_t begin) {
  using namespace ::hosq::detail;
  auto& collection = output[begin];
  parent = collection.next_sibling;
  const auto last = collection.index;
  if (collection.kind == DomKind::Object) collection.count /= 2;
  if (last != kDomNullIdx) {
    output[last].next_sibling = kDomNullIdx;
    collection.set_children(static_cast<std::uint32_t>(begin + 1), last);
  }
  collection.next_sibling = static_cast<std::uint32_t>(output.size());
}

template <class R, bool Direct>
inline void Parser<R, Direct>::close_collection(std::size_t begin, std::size_t width) {
  if constexpr (Direct) {
    pos += width;
    return close_node(begin);
  }
  auto& opening = s.events[begin];
  opening.payload = s.events.size();
  const auto type =
      opening.token.type == TokenType::ArrayBegin ? TokenType::ArrayEnd : TokenType::ObjectEnd;
  const auto offset = pos;
  pos += width;
  emit(Event{{offset, width, type, 0}, {}});
}

template <class R, bool Direct>
inline void Parser<R, Direct>::emit_null(std::size_t offset) {
  Event ev;
  ev.token.set({offset, 0, TokenType::Scalar, static_cast<std::uint8_t>(C::null)});
  emit(ev);
}

template <class R, bool Direct>
inline void Parser<R, Direct>::emit_pooled_span(std::size_t offset, std::size_t raw_len,
                                                std::size_t pool_start) {
  Event ev;
  ev.token.set({offset, raw_len, TokenType::Scalar, static_cast<std::uint8_t>(C::string)});
  auto& pool = s.scalar_pool();
  const auto length = pool.size() - pool_start;
  ev.token.from_pool = true;
  if constexpr (Direct) {
    ev.payload = length;
  } else {
    ev.payload = pool.size();
    if (length < Event::extended_length) {
      ev.token.pool_length = static_cast<std::uint16_t>(length);
    } else {
      // Only large decoded scalars need a full-width suffix. The DOM
      // consumes strings in order, so its pool never contains metadata.
      ev.token.pool_length = Event::extended_length;
      pool.append(std::bit_cast<std::array<char, sizeof(length)>>(length).data(), sizeof(length));
    }
  }
  emit(ev);
}

template <class R, bool Direct>
inline Parser<R, Direct>::PoolAppend::PoolAppend(std::string& out)
    : buffer(&out), start(out.size()) {}

template <class R, bool Direct>
inline Parser<R, Direct>::PoolAppend::~PoolAppend() {
  if (!committed) {
    while (buffer->size() > start) buffer->pop_back();
  }
}

template <class R, bool Direct>
inline void Parser<R, Direct>::emit_raw_string(std::size_t offset, std::size_t len) {
  Event ev;
  ev.token.set({offset, len, TokenType::Scalar, static_cast<std::uint8_t>(C::string)});
  emit(ev);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::plain_safe(std::size_t at, bool flow) const noexcept -> bool {
  if (at >= in.size() || is_blank(in[at]) || is_break(in[at])) return false;
  return !flow || std::string_view("[]{},").find(in[at]) == std::string_view::npos;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::valid_plain_start(std::size_t offset, bool flow) -> bool {
  const char first = in[offset];
  if (static_cast<unsigned>((first | 0x20) - 'a') <= 'z' - 'a' ||
      static_cast<unsigned>(first - '0') <= 9)
    return true;
  if (std::string_view(",[]{}#&*!|>'\"%@`").find(first) != std::string_view::npos ||
      is_blank(first) ||
      (std::string_view("-?:").find(first) != std::string_view::npos &&
       !plain_safe(offset + 1, flow))) {
    return fail(ErrorCode::unexpected_token, "unexpected indicator in YAML plain scalar", offset);
  }
  return true;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::emit_typed_plain(std::size_t offset, std::string_view text) {
  Event ev;
  const auto context = resolve_scalar(ev, text);
  ev.token.set({offset, text.size(), TokenType::Scalar, static_cast<std::uint8_t>(context)});
  emit(ev);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::resolve_scalar(Event& ev, std::string_view text, bool force_float)
    -> C {
  ev.clear_scalar();
  if (!text.empty()) {
    const auto lower = static_cast<unsigned char>(text.front()) | 0x20;
    if (lower >= 'a' && lower <= 'z' && lower != 'n' && lower != 't' && lower != 'f')
      return C::string;
  }
  if (text.empty() || text == "null" || text == "Null" || text == "NULL" || text == "~") {
    return C::null;
  }
  if (text == "true" || text == "True" || text == "TRUE") {
    ev.set_scalar(true);
    return C::boolean;
  }
  if (text == "false" || text == "False" || text == "FALSE") {
    ev.set_scalar(false);
    return C::boolean;
  }
  if (text == ".inf" || text == ".Inf" || text == ".INF" || text == "+.inf" || text == "+.Inf" ||
      text == "+.INF") {
    ev.set_scalar(std::numeric_limits<double>::infinity());
    return C::number;
  }
  if (text == "-.inf" || text == "-.Inf" || text == "-.INF") {
    ev.set_scalar(-std::numeric_limits<double>::infinity());
    return C::number;
  }
  if (text == ".nan" || text == ".NaN" || text == ".NAN") {
    ev.set_scalar(std::numeric_limits<double>::quiet_NaN());
    return C::number;
  }
  // Hex / octal integers (YAML 1.2 Core Schema).
  if (!force_float && text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'o')) {
    const int base = text[1] == 'x' ? 16 : 8;
    std::uint64_t uv = 0;
    const auto res = std::from_chars(text.data() + 2, text.data() + text.size(), uv, base);
    if (res.ec == std::errc{} && res.ptr == text.data() + text.size()) {
      ev.set_scalar(uv);
      return C::number;
    }
  }
  // Decimal integer or float.
  const char first = text.front();
  if ((first >= '0' && first <= '9') || first == '-' || first == '+' || first == '.') {
    std::string_view digits = text;
    if (digits.front() == '+') digits.remove_prefix(1);
    if (digits.empty() || (first == '+' && digits.front() == '-')) return C::string;
    // For a finite decimal, from_chars already stops after the last
    // integer digit. Reuse that position instead of scanning the entire
    // spelling twice before passing it to the real-number parser.
    auto unsigned_digits = digits;
    if (unsigned_digits.front() == '-') unsigned_digits.remove_prefix(1);
    if (unsigned_digits.empty() ||
        (unsigned_digits.front() != '.' &&
         (unsigned_digits.front() < '0' || unsigned_digits.front() > '9')))
      return C::string;
    bool real_candidate = force_float || unsigned_digits.front() == '.';
    if (!real_candidate) {
      std::int64_t iv = 0;
      const auto ires = std::from_chars(digits.data(), digits.data() + digits.size(), iv, 10);
      if (ires.ec == std::errc{} && ires.ptr == digits.data() + digits.size()) {
        ev.set_scalar(iv);
        return C::number;
      }
      real_candidate = ires.ptr != digits.data() + digits.size() &&
                       (*ires.ptr == '.' || *ires.ptr == 'e' || *ires.ptr == 'E');
      if (!real_candidate && ires.ptr == digits.data() + digits.size() &&
          ires.ec == std::errc::result_out_of_range && digits.front() != '-') {
        std::uint64_t uv = 0;
        const auto ures = std::from_chars(digits.data(), digits.data() + digits.size(), uv, 10);
        if (ures.ec == std::errc{} && ures.ptr == digits.data() + digits.size()) {
          ev.set_scalar(uv);
          return C::number;
        }
      }
    }
    if (real_candidate) {
      double dv = 0.0;
      const auto fres = std::from_chars(digits.data(), digits.data() + digits.size(), dv);
      if (fres.ec == std::errc{} && fres.ptr == digits.data() + digits.size()) {
        ev.set_scalar(dv);
        return C::number;
      }
    }
  }
  return C::string;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::append_utf8(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_hex(unsigned digits, std::uint32_t& out) -> bool {
  if (pos + digits > in.size())
    return fail(ErrorCode::invalid_escape, "truncated YAML unicode escape");
  std::uint32_t v = 0;
  for (unsigned i = 0; i < digits; ++i) {
    const char c = in[pos++];
    unsigned d = 0;
    if (c >= '0' && c <= '9')
      d = static_cast<unsigned>(c - '0');
    else if (c >= 'a' && c <= 'f')
      d = static_cast<unsigned>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F')
      d = static_cast<unsigned>(c - 'A' + 10);
    else
      return fail(ErrorCode::invalid_escape, "invalid YAML hex escape");
    v = (v << 4) | d;
  }
  out = v;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::continuation_breaks(std::size_t min_indent) -> std::size_t {
  const auto saved = pos;
  std::size_t breaks = 0;
  while (consume_eol()) {
    ++breaks;
    const auto line = pos;
    while (peek() == ' ') ++pos;
    const auto indent = pos - line;
    skip_inline_spaces();
    if (is_break(peek())) continue;
    if (!eof() && !at_document_boundary() && indent >= min_indent) return breaks;
    break;
  }
  pos = saved;
  return 0;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::append_fold(std::string& out, std::size_t breaks, bool escaped) {
  if (breaks == 1 && !escaped)
    out.push_back(' ');
  else
    out.append(breaks - 1, '\n');
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::fold_quoted(std::string& out, std::size_t min_indent,
                                           std::size_t keep, bool escaped) -> bool {
  const auto breaks = continuation_breaks(min_indent);
  if (!breaks) return fail(ErrorCode::invalid_token, "invalid YAML quoted continuation");
  if (!escaped) {
    while (out.size() > keep && is_blank(out.back())) out.pop_back();
  }
  append_fold(out, breaks, escaped);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_double_escape(std::string& out, std::size_t min_indent)
    -> bool {
  if (pos >= in.size()) return fail(ErrorCode::invalid_escape, "truncated YAML escape");
  if (is_break(peek())) return fold_quoted(out, min_indent, out.size(), true);
  const char esc = in[pos++];
  if (const auto value = simple_escape[static_cast<unsigned char>(esc)]; value >= 0) {
    out.push_back(static_cast<char>(value));
    return true;
  }
  switch (esc) {
    case 'N':
      append_utf8(out, 0x85);
      break;
    case '_':
      append_utf8(out, 0xa0);
      break;
    case 'L':
      append_utf8(out, 0x2028);
      break;
    case 'P':
      append_utf8(out, 0x2029);
      break;
    case 'x': {
      std::uint32_t cp = 0;
      if (!parse_hex(2, cp)) return false;
      append_utf8(out, cp);
      break;
    }
    case 'u': {
      std::uint32_t cp = 0;
      if (!parse_hex(4, cp)) return false;
      if (cp >= 0xd800 && cp <= 0xdbff) {
        if (pos + 2 > in.size() || in[pos] != '\\' || in[pos + 1] != 'u')
          return fail(ErrorCode::invalid_escape, "unpaired YAML high surrogate");
        pos += 2;
        std::uint32_t low = 0;
        if (!parse_hex(4, low) || low < 0xdc00 || low > 0xdfff)
          return fail(ErrorCode::invalid_escape, "invalid YAML low surrogate");
        cp = 0x10000 + (((cp - 0xd800) << 10) | (low - 0xdc00));
      } else if (cp >= 0xdc00 && cp <= 0xdfff) {
        return fail(ErrorCode::invalid_escape, "unpaired YAML low surrogate");
      }
      append_utf8(out, cp);
      break;
    }
    case 'U': {
      std::uint32_t cp = 0;
      if (!parse_hex(8, cp)) return false;
      if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
        return fail(ErrorCode::invalid_escape, "invalid YAML unicode code point");
      append_utf8(out, cp);
      break;
    }
    default:
      return fail(ErrorCode::invalid_escape, "unknown YAML escape");
  }
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::double_quoted_prefix(std::string_view text) noexcept -> std::size_t {
  std::size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  // Quote (0x22), backslash (0x5c), LF (0x0a), and CR (0x0d) all have
  // distinct low nibbles (2, 12, 10, 13). Unused slots must not match even
  // unvalidated bytes.
  constexpr uint8x16_t lut = {0xff, 0xff, '"',  0xff, 0xff, 0xff, 0xff, 0xff,
                              0xff, 0xff, '\n', 0xff, '\\', '\r', 0xff, 0xfe};
  const auto mask_lo = vdupq_n_u8(15);
  const auto match = [&](uint8x16_t x) -> auto {
    return vceqq_u8(x, vqtbl1q_u8(lut, vandq_u8(x, mask_lo)));
  };
  const auto first_hit = [](uint8x16_t m) -> std::size_t {
    const auto nibbles = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
    return static_cast<std::size_t>(
        std::countr_zero(vget_lane_u64(vreinterpret_u64_u8(nibbles), 0)) / 4);
  };
  const auto* data = ::hosq::detail::byte_data(text.data());
  for (; text.size() - i >= 64; i += 64) {
    const auto m0 = match(vld1q_u8(data + i));
    const auto m1 = match(vld1q_u8(data + i + 16));
    const auto m2 = match(vld1q_u8(data + i + 32));
    const auto m3 = match(vld1q_u8(data + i + 48));
    if (vmaxvq_u8(vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3))) != 0) {
      if (vmaxvq_u8(m0) != 0) return i + first_hit(m0);
      if (vmaxvq_u8(m1) != 0) return i + 16 + first_hit(m1);
      if (vmaxvq_u8(m2) != 0) return i + 32 + first_hit(m2);
      return i + 48 + first_hit(m3);
    }
  }
  for (; text.size() - i >= 16; i += 16) {
    const auto m = match(vld1q_u8(data + i));
    if (vmaxvq_u8(m) != 0) return i + first_hit(m);
  }
#elif defined(__SSE2__)
  const auto vq = _mm_set1_epi8('"');
  const auto vb = _mm_set1_epi8('\\');
  const auto vlf = _mm_set1_epi8('\n');
  const auto vcr = _mm_set1_epi8('\r');
  const auto scan16 = [&](const char* p) -> std::uint32_t {
    __m128i x;
    std::memcpy(&x, p, sizeof(x));
    const auto m = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(x, vq), _mm_cmpeq_epi8(x, vb)),
                                _mm_or_si128(_mm_cmpeq_epi8(x, vlf), _mm_cmpeq_epi8(x, vcr)));
    return static_cast<std::uint32_t>(_mm_movemask_epi8(m));
  };
  for (; text.size() - i >= 32; i += 32) {
    const auto b0 = scan16(text.data() + i);
    const auto b1 = scan16(text.data() + i + 16);
    if ((b0 | b1) != 0) {
      if (b0 != 0) return i + static_cast<std::size_t>(std::countr_zero(b0));
      return i + 16 + static_cast<std::size_t>(std::countr_zero(b1));
    }
  }
  for (; text.size() - i >= 16; i += 16) {
    const auto bits = scan16(text.data() + i);
    if (bits != 0) return i + static_cast<std::size_t>(std::countr_zero(bits));
  }
#else
  constexpr std::uint64_t kHigh = 0x8080808080808080ULL;
  constexpr std::uint64_t kLow = 0x7f7f7f7f7f7f7f7fULL;
  constexpr std::uint64_t kOnes = 0x0101010101010101ULL;
  // Each lane stays in [0, 254] after addition, so flags are exact even when
  // a matching lane sits immediately before a non-matching one.
  constexpr auto matching = [&](std::uint64_t word, unsigned char c) {
    const auto x = word ^ (c * kOnes);
    return ~(((x & kLow) + kLow) | x) & kHigh;
  };
  for (; text.size() - i >= 8; i += 8) {
    std::uint64_t word;
    std::memcpy(&word, text.data() + i, 8);
    auto flags = matching(word, '"') | matching(word, '\\');
    flags |= matching(word, '\n') | matching(word, '\r');
    if (flags != 0) {
      if constexpr (std::endian::native == std::endian::little)
        return i + static_cast<std::size_t>(std::countr_zero(flags) / 8);
      else if constexpr (std::endian::native == std::endian::big)
        return i + static_cast<std::size_t>(std::countl_zero(flags) / 8);
      else
        break;
    }
  }
#endif
  for (; i < text.size(); ++i) {
    const auto c = static_cast<unsigned char>(text[i]);
    if (c == '"' || c == '\\') break;
    if (c == '\n' || c == '\r') break;
  }
  return i;
}

// Validate simple escapes without materializing a second copy. A folded
// line or Unicode escape leaves pos at the first escape for normal decoding.
template <class R, bool Direct>
inline auto Parser<R, Direct>::defer_escapes(std::size_t body) -> bool {
  auto end = pos;
  while (end + 1 < in.size() && in[end] == '\\' &&
         simple_escape[static_cast<unsigned char>(in[end + 1])] >= 0) {
    end += 2;
    end += double_quoted_prefix(in.substr(end));
  }
  if (end == in.size() || in[end] != '"') return false;
  emit_raw_string(body, end - body);
  output[output.size() - 1].aux = escaped_string;
  has_escapes = true;
  pos = end + 1;
  return true;
}

// defer_escapes already validated every pair. A full word can be copied
// through a register when none of its bytes are backslashes. Loading before
// storing permits overlapping ranges, even one byte apart.
template <class R, bool Direct>
inline auto Parser<R, Direct>::compact_escapes(char* start, std::uint32_t length) -> std::uint32_t {
  const auto* read = start;
  auto* write = start;
  const auto* end = start + length;
  while (read < end) {
    if (*read == '\\') {
      *write++ = static_cast<char>(simple_escape[static_cast<unsigned char>(read[1])]);
      read += 2;
      continue;
    }
    if (end - read >= 8) {
      std::uint64_t word = 0;
      std::memcpy(&word, read, 8);
      const auto x = word ^ 0x5c5c5c5c5c5c5c5cULL;
      if (((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) == 0) {
        std::memcpy(write, &word, 8);
        read += 8;
        write += 8;
        continue;
      }
    }
    *write++ = *read++;
  }
  return static_cast<std::uint32_t>(write - start);
}

template <class R, bool Direct>
inline void Parser<R, Direct>::commit_strings(char* bytes) {
  if (!has_escapes && s.scalar_pool().empty()) return;
  const auto* src = s.scalar_pool().data();
  for (auto& node : output) {
    if (node.kind != DomKind::String || !node.aux) continue;
    auto* start = bytes + node.index;
    if (node.aux == pooled_string) {
      std::memcpy(start, src, node.count);
      src += node.count;
    } else {
      node.count = compact_escapes(start, node.count);
    }
    node.aux = 0;
  }
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_double_quoted(std::size_t min_indent) -> bool {
  const std::size_t start = pos++;
  const std::size_t body_start = pos;
  pos += double_quoted_prefix(in.substr(pos));
  if (pos == in.size())
    return fail(ErrorCode::unexpected_eof, "unterminated YAML double-quoted string");
  if (in[pos] == '"') {
    emit_raw_string(body_start, pos - body_start);
    ++pos;
    return true;
  }
  if constexpr (Direct) {
    if (pending_tag.empty() && defer_escapes(body_start)) return true;
  }
  auto& out = s.scalar_pool();
  // Sample decoded bytes only for strings that actually need the pool.
  if (out.capacity() < 4096 && in.size() >= 4096) out.reserve(4096);
  if (out.size() >= 2048 && out.capacity() < 8192) {
    const auto limit = std::min<std::size_t>(in.size(), 4U << 20);
    const auto estimate = limit / std::max<std::size_t>(1, pos / out.size());
    if (estimate > out.capacity()) out.reserve(estimate);
  }
  const auto pool_start = out.size();
  PoolAppend staged{out};
  out.append(in.substr(body_start, pos - body_start));
  std::size_t keep = pool_start;
  for (;;) {
    if (pos == in.size())
      return fail(ErrorCode::unexpected_eof, "unterminated YAML double-quoted string");
    const char c = in[pos++];
    if (c == '"') {
      emit_pooled_span(start, pos - start, pool_start);
      staged.committed = true;
      return true;
    }
    if (is_break(c)) {
      --pos;
      if (!fold_quoted(out, min_indent, keep)) return false;
    } else {
      if (!parse_double_escape(out, min_indent)) return false;
      keep = out.size();
    }
    const auto plain = double_quoted_prefix(std::string_view(in.data() + pos, in.size() - pos));
    if (plain != 0) {
      out.append(in.data() + pos, plain);
      pos += plain;
    }
  }
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_single_quoted(std::size_t min_indent) -> bool {
  const std::size_t start = pos++;
  const std::size_t body_start = pos;
  bool has_escape = false;
  while (pos < in.size()) {
    if (in[pos] == '\'') {
      if (pos + 1 < in.size() && in[pos + 1] == '\'') {
        has_escape = true;
        break;
      }
      const std::size_t len = pos - body_start;
      ++pos;
      emit_raw_string(body_start, len);
      return true;
    }
    if (in[pos] == '\n' || in[pos] == '\r') {
      has_escape = true;
      break;
    }
    ++pos;
  }
  if (!has_escape) return fail(ErrorCode::unexpected_eof, "unterminated YAML single-quoted string");
  auto& out = s.scalar_pool();
  PoolAppend staged{out};
  out.append(in.substr(body_start, pos - body_start));
  while (pos < in.size()) {
    const char c = in[pos++];
    if (c == '\'') {
      if (pos < in.size() && in[pos] == '\'') {
        out.push_back('\'');
        ++pos;
        continue;
      }
      emit_pooled_span(start, pos - start, staged.start);
      staged.committed = true;
      return true;
    }
    if (is_break(c)) {
      --pos;
      if (!fold_quoted(out, min_indent, staged.start)) return false;
      continue;
    }
    out.push_back(c);
  }
  return fail(ErrorCode::unexpected_eof, "unterminated YAML single-quoted string");
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_block_scalar(std::size_t min_indent) -> bool {
  const std::size_t start = pos;
  const bool folded = in[pos++] == '>';
  int chomp = 0;
  auto block_indent = in.npos;
  while (!eof()) {
    if (!chomp && (peek() == '-' || peek() == '+')) {
      chomp = in[pos++] == '-' ? -1 : 1;
    } else if (block_indent == in.npos && peek() >= '1' && peek() <= '9') {
      block_indent = (min_indent ? min_indent - 1 : 0) + (in[pos++] - '0');
    } else
      break;
  }
  if (!finish_line()) return false;

  std::size_t leading_spaces = 0;
  std::size_t breaks = 0;
  bool previous_indented = false;
  auto& out = s.scalar_pool();
  PoolAppend staged{out};
  while (!eof()) {
    const std::size_t line_start = pos;
    while (!eof() && peek() == ' ') ++pos;
    const std::size_t spaces = pos - line_start;
    if (at_document_boundary()) break;
    const bool blank = eof() || is_break(peek());
    if (blank && (block_indent == in.npos || spaces <= block_indent)) {
      leading_spaces = std::max(leading_spaces, spaces);
      (void)consume_eol();
      ++breaks;
      continue;
    }
    if (spaces < min_indent || (block_indent != in.npos && spaces < block_indent)) {
      if (peek() == '\t')
        return fail(ErrorCode::invalid_token, "tab in YAML block scalar indentation");
      pos = line_start;
      break;
    }
    if (block_indent == in.npos) {
      if (leading_spaces > spaces)
        return fail(ErrorCode::invalid_token,
                    "over-indented leading empty line in YAML block scalar");
      block_indent = spaces;
    }

    const std::size_t content_start = line_start + block_indent;
    const bool indented = is_blank(in[content_start]);
    if (folded && out.size() > staged.start && !previous_indented && !indented) {
      if (breaks == 1)
        out.push_back(' ');
      else
        out.append(breaks - 1, '\n');
    } else if (breaks == 1) {
      out.push_back('\n');
    } else if (breaks) {
      out.append(breaks, '\n');
    }
    skip_to_eol();
    out.append(in.substr(content_start, pos - content_start));
    (void)consume_eol();
    breaks = 1;
    previous_indented = indented;
  }
  if (chomp > 0)
    out.append(breaks, '\n');
  else if (chomp == 0 && breaks && out.size() > staged.start)
    out.push_back('\n');
  emit_pooled_span(start, pos - start, staged.start);
  staged.committed = true;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_flow_value(std::size_t depth, std::size_t min_indent) -> bool {
  if (eof()) return fail(ErrorCode::unexpected_eof, "unexpected EOF in YAML flow");
  if (peek() == '*') return parse_reference();
  while (at_property()) {
    if (!parse_property()) return false;
    const auto after_name = pos;
    if (!skip_flow_ws(min_indent)) return false;
    if (peek() == ',' || peek() == ']' || peek() == '}' ||
        (peek() == ':' && !plain_safe(pos + 1, true) && pos > after_name)) {
      emit_null(pos);
      return true;
    }
    if (eof() || pos == after_name || peek() == '*')
      return fail(ErrorCode::unexpected_token, "expected anchored YAML node");
  }
  const char c = in[pos];
  if (c == '[') return parse_flow_collection<']'>(depth, min_indent);
  if (c == '{') return parse_flow_collection<'}'>(depth, min_indent);
  if (c == '"') return parse_double_quoted(min_indent);
  if (c == '\'') return parse_single_quoted(min_indent);
  return parse_plain(min_indent, true);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::try_emit_line_number(std::size_t min_indent) -> bool {
  const auto* const data = in.data();
  const auto* const end = data + in.size();
  const auto* const first = data + pos;
  if (first == end || (!(*first >= '0' && *first <= '9') && *first != '-')) return false;
  std::int64_t n{};
  const auto ir = std::from_chars(first, end, n);
  if (ir.ptr == first) return false;
  const char* next = ir.ptr;
  Event ev;
  if (next != end && (*next == '.' || *next == 'e' || *next == 'E')) {
    double d{};
    const auto fr = ::hosq::detail::number_from_chars(first, end, d);
    if (fr.ec != std::errc{}) return false;
    next = fr.ptr;
    ev.set_scalar(d);
  } else {
    if (ir.ec != std::errc{}) return false;
    ev.set_scalar(n);
  }
  auto resume = next;
  if (next != end) {
    if (*next != '\n') return false;
    resume = next + 1;
    const char* look = resume;
    if constexpr (std::endian::native == std::endian::little) {
      while (end - look >= 8) {
        std::uint64_t word{};
        std::memcpy(&word, look, sizeof(word));
        const auto different = word ^ 0x2020202020202020ULL;
        if (different) {
          look += std::countr_zero(different) / 8;
          break;
        }
        look += 8;
      }
    }
    while (look != end && *look == ' ') ++look;
    if (look != end && (std::cmp_greater_equal(look - resume, min_indent) || *look == '\t' ||
                        *look == '\r' || *look == '\n' || *look == '#'))
      return false;
    next_line = static_cast<std::size_t>(resume - data);
    next_content = static_cast<std::size_t>(look - data);
  }
  ev.token.set({pos, static_cast<std::size_t>(next - first), TokenType::Scalar,
                static_cast<std::uint8_t>(C::number)});
  emit(ev);
  pos = static_cast<std::size_t>(resume - data);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_plain(std::size_t min_indent, bool flow) -> bool {
  const auto start = pos;
  if (!valid_plain_start(start, flow)) return false;
  auto& folded = s.scalar_pool();
  PoolAppend staged{folded};
  std::size_t breaks = 0;
  std::size_t first_end = start;
  for (;;) {
    const auto line = pos;
    while (!eof() && !is_break(peek())) {
      if (flow && (std::string_view(",[]{}").find(peek()) != in.npos ||
                   (peek() == ':' && !plain_safe(pos + 1, true))))
        break;
      if (peek() == '#' && pos > line && is_blank(in[pos - 1])) break;
      if (!flow && peek() == ':' && !plain_safe(pos + 1, false))
        return fail(ErrorCode::unexpected_token,
                    "unexpected mapping indicator in YAML plain scalar");
      ++pos;
    }
    auto end = pos;
    while (end > line && is_blank(in[end - 1])) --end;
    if (line == start) {
      if (end == start) return fail(ErrorCode::unexpected_token, "expected YAML plain scalar");
      first_end = end;
    } else {
      if (folded.size() == staged.start) folded.append(in.substr(start, first_end - start));
      append_fold(folded, breaks);
      folded.append(in.substr(line, end - line));
    }
    const auto saved = pos;
    breaks = continuation_breaks(min_indent);
    if (!breaks || peek() == '#' ||
        (flow && (!plain_safe(pos, true) || (peek() == ':' && !plain_safe(pos + 1, true))))) {
      pos = saved;
      break;
    }
  }
  if (folded.size() == staged.start)
    emit_typed_plain(start, in.substr(start, first_end - start));
  else
    emit_pooled_span(start, pos - start, staged.start);
  staged.committed = true;
  if (!flow) {
    if (peek() == '#') skip_to_eol();
    (void)consume_eol();
  }
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::skip_flow_ws(std::size_t min_indent) -> bool {
  while (!eof()) {
    if (is_blank(peek())) {
      ++pos;
    } else if (peek() == '#' && pos > 0 && (is_blank(in[pos - 1]) || is_break(in[pos - 1]))) {
      skip_to_eol();
    } else if (consume_eol()) {
      const auto line_start = pos;
      if (at_document_boundary())
        return fail(ErrorCode::unexpected_token, "document marker inside YAML flow collection");
      while (peek() == ' ') ++pos;
      const auto indent = pos - line_start;
      skip_inline_spaces();
      if (!eof() && !is_break(peek()) && peek() != '#' && indent < min_indent)
        return fail(ErrorCode::invalid_token, "under-indented YAML flow collection");
    } else {
      break;
    }
  }
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_flow_key(std::size_t depth, std::size_t min_indent, char close,
                                              bool explicit_key) -> bool {
  if (explicit_key) {
    ++pos;
    if (!skip_flow_ws(min_indent)) return false;
  }
  if ((peek() == ':' && !plain_safe(pos + 1, true)) ||
      (explicit_key && (peek() == ',' || peek() == close))) {
    emit_null(pos);
    return true;
  }
  return parse_flow_value(depth, min_indent);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_pair_value(std::size_t depth, std::size_t min_indent,
                                                char close) -> bool {
  ++pos;  // consume ':'
  if (!skip_flow_ws(min_indent)) return false;
  if (peek() == ',' || peek() == close) {
    emit_null(pos);
    return true;
  }
  return parse_flow_value(depth, min_indent);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::try_emit_flow_decimal() -> bool {
  const auto start = pos;
  std::size_t end = start;
  const bool negative = peek() == '-';
  if (negative || peek() == '+') ++end;
  const auto digits_begin = end;
  std::int64_t magnitude = 0;
  // Eighteen decimal digits fit in int64_t. Longer values, non-decimal
  // syntax, comments, multiline scalars and implicit mapping keys must
  // go through the regular YAML parser without modifying parser state.
  while (end < in.size() && end - digits_begin < 18) {
    const auto digit = static_cast<unsigned>(in[end] - '0');
    if (digit > 9) break;
    magnitude = magnitude * 10 + digit;
    ++end;
  }
  if (end == digits_begin) return false;
  Event ev;
  if (end < in.size() && (in[end] == '.' || in[end] == 'e' || in[end] == 'E')) {
    // A real followed by a sequence separator cannot be a folded scalar
    // or a mapping key. Use the same conversion as resolve_scalar.
    double value{};
    const auto result =
        std::from_chars(in.data() + start + (in[start] == '+'), in.data() + in.size(), value);
    if (result.ec != std::errc{} || result.ptr <= in.data() + end) return false;
    end = static_cast<std::size_t>(result.ptr - in.data());
    ev.set_scalar(value);
  } else {
    ev.set_scalar(negative ? -magnitude : magnitude);
  }
  auto delimiter = end;
  while (delimiter < in.size() && is_blank(in[delimiter])) ++delimiter;
  if (delimiter == in.size() || (in[delimiter] != ',' && in[delimiter] != ']')) return false;
  ev.token.set({start, end - start, TokenType::Scalar, static_cast<std::uint8_t>(C::number)});
  emit(ev);
  pos = delimiter;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_sequence_entry(std::size_t depth, std::size_t min_indent)
    -> bool {
  const auto start = pos;
  const auto begin = output.size();
  const auto first = bindings();
  const bool explicit_key = peek() == '?' && (is_blank(peek(1)) || is_break(peek(1)));
  if (!parse_flow_key(depth, min_indent, ']', explicit_key)) return false;
  if (!explicit_key && (peek() == ',' || peek() == ']')) return true;
  skip_inline_spaces();
  if (explicit_key && !skip_flow_ws(min_indent)) return false;
  if (!explicit_key && peek() != ':') return true;
  if (!Direct && peek() == ':' && s.events[begin].token.is_alias && plain_safe(pos + 1, true))
    return fail(ErrorCode::unexpected_token, "expected separation after YAML alias key");
  if (!explicit_key && !valid_implicit_key(start)) return false;
  if (!open_mapping_around_key(start, begin, depth, first)) return false;
  if (peek() == ':') {
    if (!parse_pair_value(depth + 1, min_indent, ']')) return false;
  } else {
    emit_null(pos);
  }
  close_collection(begin);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::valid_implicit_key(std::size_t start) -> bool {
  const auto key = in.substr(start, pos - start);
  if (key.find_first_of("\r\n") != key.npos ||
      (key.size() > 1024 && std::count_if(key.begin(), key.end(), [](unsigned char c) -> auto {
                              return (c & 0xc0) != 0x80;
                            }) > 1024))
    return fail(ErrorCode::invalid_token, "invalid YAML implicit key", start);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::open_mapping_around_key(std::size_t start, std::size_t begin,
                                                       std::size_t depth, Bindings first) -> bool {
  if (depth >= max_depth)
    return fail(ErrorCode::depth_limit_exceeded, "YAML container depth", start);

  if constexpr (Direct) {
    // The outer collection already points at this slot. Replace a single
    // scalar key with its map header and move the key forward by one.
    if (begin + 1 != output.size() || !last_anchor.empty()) return require_tape();
    auto key = output[begin];
    if (key.is_container()) return require_tape();
    const auto index = static_cast<std::uint32_t>(begin);
    output[begin] = {
        .kind = DomKind::Object, .next_sibling = parent, .count = 1, .index = index + 1};
    key.next_sibling = index + 2;
    output.push_back(key);
    parent = index;
    return true;
  }
  // Only a pair needs a mapping event. The key has already been parsed,
  // so inserting before it moves exactly its tape entries by one.
  s.events.insert(s.events.begin() + begin, Event{{start, 0, TokenType::ObjectBegin, 0}, {}});
  std::size_t key_depth = depth + 1;
  for (auto i = begin + 1; i < s.events.size(); ++i) {
    auto& ev = s.events[i];
    if (ev.token.is_alias) {
      if (ev.link() >= begin) ++ev.payload;
    } else if (ev.token.type == TokenType::ArrayBegin || ev.token.type == TokenType::ObjectBegin) {
      if (key_depth++ >= max_depth)
        return fail(ErrorCode::depth_limit_exceeded, "YAML container depth", ev.token.offset);
      ++ev.payload;
    } else if (ev.token.type == TokenType::ArrayEnd || ev.token.type == TokenType::ObjectEnd) {
      --key_depth;
    }
  }
  // Properties on an earlier line belong to the enclosing mapping.
  for (auto i = first.anchors; i < anchor_nodes.size(); ++i) ++anchor_nodes[i];
  for (auto i = first.tags; i < s.tags.size(); ++i) ++s.tags[i].index;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_mapping_entry(std::size_t depth, std::size_t min_indent)
    -> bool {
  if (eof()) return fail(ErrorCode::unexpected_eof, "unterminated YAML flow mapping");
  if (!parse_flow_key(depth, min_indent, '}', at_explicit_key())) return false;
  if (!skip_flow_ws(min_indent)) return false;
  if (peek() == ':') return parse_pair_value(depth, min_indent, '}');
  if (peek() != ',' && peek() != '}')
    return fail(ErrorCode::unexpected_token, "expected ':' in YAML flow mapping");
  emit_null(pos);
  return true;
}

template <class R, bool Direct>
template <char Close>
inline auto Parser<R, Direct>::parse_flow_collection(std::size_t depth, std::size_t min_indent)
    -> bool {
  static_assert(Close == ']' || Close == '}');
  constexpr bool sequence = Close == ']';
  constexpr auto type = sequence ? TokenType::ArrayBegin : TokenType::ObjectBegin;
  if (depth >= max_depth) return fail(ErrorCode::depth_limit_exceeded, "YAML container depth");
  const auto begin = output.size();
  emit(Event{{pos++, 1, type, 0}, {}});
  if (!skip_flow_ws(min_indent)) return false;
  while (peek() != Close) {
    if constexpr (sequence) {
      if (!try_emit_flow_decimal() && !parse_sequence_entry(depth + 1, min_indent)) return false;
    } else {
      if (!parse_mapping_entry(depth + 1, min_indent)) return false;
    }
    if (!skip_flow_ws(min_indent)) return false;
    if (peek() == Close) break;
    if (peek() != ',')
      return fail(ErrorCode::unexpected_token, sequence
                                                   ? "expected ',' or ']' in YAML flow sequence"
                                                   : "expected ',' or '}' in YAML flow mapping");
    ++pos;
    if (!skip_flow_ws(min_indent)) return false;
  }
  close_collection(begin, 1);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::starts_flow_collection() const -> bool {
  auto i = pos;
  while (i < in.size() && (in[i] == '&' || in[i] == '!')) {
    i = property_end(i);
    while (i < in.size() && is_blank(in[i])) ++i;
  }
  return i < in.size() && (in[i] == '[' || in[i] == '{');
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_value_indicator() const -> bool {
  return peek() == ':' && !plain_safe(pos + 1, false);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::valid_block_collection_key(std::size_t start) -> bool {
  for (auto i = start; i && is_blank(in[i - 1]); --i)
    if (in[i - 1] == '\t')
      return fail(ErrorCode::invalid_token, "tab in YAML block indentation", i - 1);
  return valid_implicit_key(start);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_block_flow_node(std::size_t indent, std::size_t depth,
                                                     std::size_t min_indent) -> bool {
  const auto start = pos;
  const auto begin = output.size();
  const auto first = bindings();
  while (at_property()) {
    if (!parse_property(first)) return false;
    if (!is_blank(peek()))
      return fail(ErrorCode::unexpected_token, "expected separation after YAML property");
    skip_inline_spaces();
  }
  const auto key_bindings = bindings();
  if (!parse_flow_value(depth, min_indent)) return false;
  const auto end = pos;
  skip_inline_spaces();
  if (!at_value_indicator()) {
    // Both sets of properties apply to the same standalone collection.
    if ((first.anchors && first.anchors < key_bindings.anchors &&
         anchor_nodes[first.anchors - 1] == begin) ||
        (first.tags && first.tags < key_bindings.tags && s.tags[first.tags - 1].index == begin))
      return fail(ErrorCode::invalid_token, "duplicate YAML node property", start);
    pos = end;
    return finish_line();
  }
  if (!valid_block_collection_key(start) || !open_mapping_around_key(start, begin, depth, first))
    return false;
  return parse_entry_node(indent, depth, EntryKind::value) &&
         parse_block_map_tail(indent, depth, begin);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::find_mapping_colon() const noexcept -> std::size_t {
  std::size_t i = pos;
  while (i < in.size() && (in[i] == '&' || in[i] == '!' || in[i] == '*')) {
    i = property_end(i);
    while (i < in.size() && is_blank(in[i])) ++i;
    if (i < in.size() && (in[i] == '[' || in[i] == '{')) return in.npos;
  }
  if (i < in.size() && (in[i] == '"' || in[i] == '\'')) {
    const char q = in[i++];
    while (i < in.size() && in[i] != '\n' && in[i] != '\r') {
      if (q == '"' && in[i] == '\\') {
        i += 2;
        continue;
      }
      if (in[i] == q) {
        if (q == '\'' && i + 1 < in.size() && in[i + 1] == '\'') {
          i += 2;
          continue;
        }
        ++i;
        break;
      }
      ++i;
    }
    while (i < in.size() && is_blank(in[i])) ++i;
    if (i < in.size() && in[i] == ':' &&
        (i + 1 == in.size() || is_blank(in[i + 1]) || in[i + 1] == '\r' || in[i + 1] == '\n'))
      return i;
    return std::numeric_limits<std::size_t>::max();
  }
  while (i < in.size() && in[i] != '\n' && in[i] != '\r') {
    if (in[i] == '#' && i > pos && is_blank(in[i - 1])) break;
    if (in[i] == ':' &&
        (i + 1 == in.size() || is_blank(in[i + 1]) || in[i + 1] == '\r' || in[i + 1] == '\n'))
      return i;
    ++i;
  }
  return std::numeric_limits<std::size_t>::max();
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_block_map() const noexcept -> bool {
  return at_explicit_key() || (peek() != '[' && peek() != '{' &&
                               find_mapping_colon() != std::numeric_limits<std::size_t>::max());
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_seq_item() const noexcept -> bool {
  if (pos >= in.size() || in[pos] != '-') return false;
  if (pos + 1 == in.size()) return true;
  const char next = in[pos + 1];
  return is_blank(next) || next == '\r' || next == '\n';
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_inline_node(std::size_t depth, std::size_t min_flow_indent,
                                                 bool indentless_seq) -> bool {
  if (peek() == '*') return parse_reference() && finish_line();
  while (at_property()) {
    if (!parse_property()) return false;
    const auto after_name = pos;
    skip_inline_spaces();
    if (peek() == '#' && pos > after_name) skip_to_eol();
    if (eof() || consume_eol())
      return parse_indented_node(depth, min_flow_indent, indentless_seq, true);
    if (pos == after_name || peek() == '*')
      return fail(ErrorCode::unexpected_token, "expected anchored YAML node");
  }
  const char c = in[pos];
  if (c == '[') return parse_flow_collection<']'>(depth, min_flow_indent) && finish_line();
  if (c == '{') return parse_flow_collection<'}'>(depth, min_flow_indent) && finish_line();
  if (c == '"') return parse_double_quoted(min_flow_indent) && finish_line();
  if (c == '\'') return parse_single_quoted(min_flow_indent) && finish_line();
  if (c == '|' || c == '>') return parse_block_scalar(min_flow_indent);
  return try_emit_line_number(min_flow_indent) || parse_plain(min_flow_indent, false);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_block_seq(std::size_t seq_indent, std::size_t depth) -> bool {
  if (depth >= max_depth) return fail(ErrorCode::depth_limit_exceeded, "YAML container depth");
  const auto begin = output.size();
  emit(Event{{pos, 1, TokenType::ArrayBegin, 0}, {}});
  for (;;) {
    // With one separator space the child column is known. A nested dash,
    // block scalar or complete number needs no implicit mapping-key scan.
    const auto item = pos;
    if constexpr (Direct) {
      if (peek(1) == ' ') {
        pos += 2;
        if (at_seq_item()) {
          if (!parse_block_seq(seq_indent + 2, depth + 1)) return false;
        } else if (peek() == '|' || peek() == '>') {
          if (!parse_block_scalar(seq_indent + 1)) return false;
        } else if (!try_emit_line_number(seq_indent + 1)) {
          pos = item;
        }
      }
    }
    if (pos == item && !parse_entry_node(seq_indent, depth, EntryKind::sequence)) return false;
    const auto saved = pos;
    const auto indent = skip_trivia_and_indent();
    if (s.failure) return false;
    if (eof() || at_document_boundary() || indent != seq_indent || !at_seq_item()) {
      pos = saved;
      break;
    }
  }
  close_collection(begin);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::at_explicit_key() const noexcept -> bool {
  return pos < in.size() && in[pos] == '?' &&
         (pos + 1 == in.size() || is_blank(in[pos + 1]) || in[pos + 1] == '\n' ||
          in[pos + 1] == '\r');
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::block_key() const -> BlockKey {
  if (at_explicit_key()) return {BlockKey::Kind::explicit_key};
  if (starts_flow_collection()) return {BlockKey::Kind::collection};
  const auto colon = find_mapping_colon();
  if (colon == in.npos) return {BlockKey::Kind::none};
  return {BlockKey::Kind::scalar, colon};
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_indented_node(std::size_t depth, std::size_t min_indent,
                                                   bool indentless_seq, bool after_property)
    -> bool {
  // A missing child emits null without consuming the enclosing collection's
  // next line. Only a mapping can own a sequence at its own indentation.
  const auto saved = pos;
  const auto indent = skip_trivia_and_indent();
  if (s.failure) return false;
  if (eof() || at_document_boundary() ||
      (indent < min_indent && !(indentless_seq && indent + 1 == min_indent && at_seq_item()))) {
    pos = saved;
    emit_null(saved);
    return true;
  }
  if (after_property && peek() == '*' && !at_block_map())
    return fail(ErrorCode::unexpected_token, "unexpected YAML node property");
  return parse_node(indent, depth, min_indent, indentless_seq);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_entry_node(std::size_t indent, std::size_t depth,
                                                EntryKind kind) -> bool {
  const auto indicator = pos++;
  while (peek() == ' ') ++pos;
  const auto spaces_end = pos;
  if (peek() == '\t') {
    skip_inline_spaces();
    if (kind == EntryKind::sequence && (at_seq_item() || at_block_map()))
      return fail(ErrorCode::invalid_token, "tab in YAML compact collection indentation");
  }
  if (peek() == '#') skip_to_eol();
  if (eof() || consume_eol())
    return parse_indented_node(depth + 1, indent + 1, kind != EntryKind::sequence);

  // Only sequence items and explicit pairs may start a compact block
  // collection on the same line as the indicator.
  if (kind == EntryKind::value) return parse_inline_node(depth + 1, indent + 1, true);
  if (kind == EntryKind::explicit_pair && pos != spaces_end && (at_seq_item() || at_block_map()))
    return fail(ErrorCode::invalid_token, "tab in YAML compact collection indentation");
  const auto start = kind == EntryKind::sequence ? spaces_end : pos;
  return parse_node(indent + (start - indicator), depth + 1, indent + 1);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_scalar_key(std::size_t min_indent, std::size_t colon) -> bool {
  while (at_property()) {
    if (!parse_property()) return false;
    const auto after_property = pos;
    skip_inline_spaces();
    if (pos == after_property)
      return fail(ErrorCode::unexpected_token, "expected space after YAML key property");
    if (peek() == '*') return fail(ErrorCode::unexpected_token, "anchored YAML alias");
  }
  if (peek() == '*') {
    if (!parse_reference()) return false;
    skip_inline_spaces();
    if (pos != colon) return fail(ErrorCode::unexpected_token, "expected ':' after YAML alias key");
  } else if (in[pos] == '"') {
    if (!parse_double_quoted(min_indent)) return false;
  } else if (in[pos] == '\'') {
    if (!parse_single_quoted(min_indent)) return false;
  } else {
    std::size_t kend = colon;
    while (kend > pos && is_blank(in[kend - 1])) --kend;
    if (kend != pos && !valid_plain_start(pos, false)) return false;
    emit_typed_plain(pos, in.substr(pos, kend - pos));
  }
  pos = colon;
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_block_pair(std::size_t indent, std::size_t depth, BlockKey key)
    -> bool {
  if (key.kind == BlockKey::Kind::explicit_key) {
    if (!parse_entry_node(indent, depth, EntryKind::explicit_pair)) return false;
    const auto value_line = pos;
    const auto value_indent = skip_trivia_and_indent();
    if (s.failure) return false;
    if (value_indent != indent || !at_value_indicator()) {
      pos = value_line;
      emit_null(pos);
      return true;
    }
    return parse_entry_node(indent, depth, EntryKind::explicit_pair);
  }
  if (key.kind == BlockKey::Kind::collection) {
    const auto start = pos;
    if (!parse_flow_value(depth + 1, indent + 1)) return false;
    skip_inline_spaces();
    if (!at_value_indicator())
      return fail(ErrorCode::unexpected_token, "expected ':' after YAML collection key");
    if (!valid_block_collection_key(start)) return false;
  } else if (!parse_scalar_key(indent + 1, key.colon)) {
    return false;
  }
  return parse_entry_node(indent, depth, EntryKind::value);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_block_map_tail(std::size_t indent, std::size_t depth,
                                                    std::size_t begin) -> bool {
  for (;;) {
    const auto saved = pos;
    const auto next = skip_trivia_and_indent();
    if (s.failure) return false;
    if (eof() || at_document_boundary() || next < indent) {
      pos = saved;
      break;
    }
    if (next > indent) return fail(ErrorCode::invalid_token, "unexpected YAML mapping indentation");
    const auto key = block_key();
    if (key.kind == BlockKey::Kind::none) {
      pos = saved;
      break;
    }
    if (!parse_block_pair(indent, depth, key)) return false;
  }
  close_collection(begin);
  return true;
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_node(std::size_t indent, std::size_t depth,
                                          std::size_t min_flow_indent, bool indentless_seq) -> bool {
  if (eof()) return fail(ErrorCode::unexpected_eof, "unexpected YAML EOF");
  if (try_emit_line_number(min_flow_indent)) return true;
  if (at_seq_item()) return parse_block_seq(indent, depth);
  const auto key = block_key();
  if (key.kind == BlockKey::Kind::none)
    return parse_inline_node(depth, min_flow_indent, indentless_seq);
  if (key.kind == BlockKey::Kind::collection)
    return parse_block_flow_node(indent, depth, min_flow_indent);
  if (depth >= max_depth) return fail(ErrorCode::depth_limit_exceeded, "YAML container depth");
  const auto begin = output.size();
  emit(Event{{pos, 0, TokenType::ObjectBegin, 0}, {}});
  return parse_block_pair(indent, depth, key) && parse_block_map_tail(indent, depth, begin);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::directive_word() -> std::string_view {
  skip_inline_spaces();
  const auto start = pos;
  while (!eof() && !is_blank(peek()) && !is_break(peek())) ++pos;
  return in.substr(start, pos - start);
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::parse_directives(std::size_t& indent) -> bool {
  bool version_seen = false;
  while (at_line_start() && peek() == '%') {
    const auto start = pos;
    const auto directive = directive_word();
    if (directive == "%TAG") {
      const auto handle = directive_word();
      constexpr std::string_view word =
          "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-";
      if (handle.empty() || handle.front() != '!' || handle.back() != '!' ||
          (handle.size() > 2 &&
           handle.substr(1, handle.size() - 2).find_first_not_of(word) != handle.npos))
        return fail(ErrorCode::invalid_token, "invalid YAML tag handle", start);
      const auto prefix = directive_word();
      if (!valid_tag_prefix(prefix, true))
        return fail(ErrorCode::invalid_token, "invalid YAML tag prefix", start);
      if (!s.tag_handles.emplace(handle, prefix).second)
        return fail(ErrorCode::invalid_token, "duplicate YAML tag handle", start);
    } else if (directive == "%YAML") {
      if (version_seen)
        return fail(ErrorCode::invalid_token, "duplicate YAML version directive", start);
      const auto version = directive_word();
      const auto dot = version.find('.');
      constexpr std::string_view digits = "0123456789";
      if (dot == 0 || dot == version.npos || dot + 1 == version.size() ||
          version.substr(0, dot).find_first_not_of(digits) != version.npos ||
          version.substr(dot + 1).find_first_not_of(digits) != version.npos)
        return fail(ErrorCode::invalid_token, "invalid YAML version", start);
      const auto significant_digits = [](std::string_view digits) -> auto {
        const auto first = digits.find_first_not_of('0');
        return first == digits.npos ? digits.substr(0, 1) : digits.substr(first);
      };
      if (significant_digits(version.substr(0, dot)) != "1")
        return fail(ErrorCode::unsupported_feature, "unsupported YAML major version", start);
      if (significant_digits(version.substr(dot + 1)) != "2")
        s.warnings.push_back({start, "document processed using YAML 1.2 rules"});
      version_seen = true;
    } else {
      if (directive.size() == 1)
        return fail(ErrorCode::invalid_token, "empty YAML directive name", start);
      s.warnings.push_back({start, "unknown YAML directive ignored"});
      skip_to_eol();
    }
    if (!finish_line()) return false;
    indent = skip_trivia_and_indent();
    if (s.failure) return false;
  }
  return at_doc_marker("---") ||
         fail(ErrorCode::invalid_token, "expected YAML document start after directives");
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::consume_document_end() -> bool {
  pos += 3;
  return finish_line();
}

template <class R, bool Direct>
inline auto Parser<R, Direct>::skip_stream_prefix() -> std::size_t {
  auto skip_bom = [&]() -> auto {
    if (pos + 3 <= in.size() && static_cast<unsigned char>(in[pos]) == 0xEF &&
        static_cast<unsigned char>(in[pos + 1]) == 0xBB &&
        static_cast<unsigned char>(in[pos + 2]) == 0xBF) {
      pos += 3;
    }
  };
  skip_bom();
  auto indent = skip_trivia_and_indent();
  while (!s.failure && at_doc_marker("...")) {
    if (!consume_document_end()) break;
    skip_bom();
    indent = skip_trivia_and_indent();
  }
  return indent;
}

template <class R, bool Direct>
inline void Parser<R, Direct>::parse_document(bool single) {
  std::size_t indent = skip_stream_prefix();
  if (s.failure) return;
  if (eof()) {
    if (single) fail(ErrorCode::unexpected_eof, "empty YAML document");
    return;
  }
  if (at_line_start() && peek() == '%' && !parse_directives(indent)) return;
  const bool explicit_start = at_doc_marker("---");
  bool inline_root = false;
  if (explicit_start) {
    pos += 3;
    skip_inline_spaces();
    if (pos < in.size() && in[pos] == '#') skip_to_eol();
    if (consume_eol()) {
      indent = skip_trivia_and_indent();
      if (s.failure) return;
    } else if (at_seq_item() || at_block_map()) {
      fail(ErrorCode::unexpected_token, "block collection on YAML document start line");
      return;
    } else {
      inline_root = true;
    }
  }
  if (explicit_start && (eof() || at_document_boundary())) {
    emit_null(pos);
  } else if (inline_root ? !parse_inline_node(0, 0) : !parse_node(indent, 0, 0)) {
    return;
  }
  (void)skip_trivia_and_indent();
  if (s.failure) return;
  if (at_doc_marker("...")) {
    if (!consume_document_end() || !single) return;
    (void)skip_stream_prefix();
  } else if (!single && at_doc_marker("---")) {
    return;
  }
  if (!eof()) {
    fail(ErrorCode::trailing_data, "trailing data after YAML document");
  }
}

}  // namespace hosq::yaml::reader_impl

namespace hosq::ext {

// Count only immediate children. Opening events link directly to their
// closing event, so nested collections need no recursive scan here.
template <std::size_t N, bool CheckKeys, bool CheckUtf8, class Element>
struct DecodeArraySizeHint<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>, Element> {
  auto operator()(const typename yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>::state_type& s)
      const -> std::size_t {
    if (s.failure || !s.document_storage || s.current >= s.events.size() ||
        s.token.type != TokenType::ArrayBegin)
      return 0;
    const auto end = s.events[s.current].link();
    if (end >= s.events.size() || end <= s.current) return 0;
    // For a scalar span each child must occupy one event. The bulk reader
    // checks the event kinds. An alias or tag still uses the token path.
    if constexpr (std::is_arithmetic_v<Element> || std::same_as<Element, std::string_view>) {
      if (end - s.current - 1 <= 256) return end - s.current - 1;
    }
    std::size_t count = 0;
    for (auto i = s.current + 1; i < end; ++i) {
      const auto& event = s.events[i];
      if (event.token.type == TokenType::ArrayBegin || event.token.type == TokenType::ObjectBegin) {
        if (event.link() <= i || event.link() >= end) return 0;
        i = event.link();
      }
      if (++count >= (std::size_t{4} * 1024 * 1024) / sizeof(Element)) return 0;
    }
    return count;
  }
};

// types::Dom uses the default 128-level capture limit. Checked keys and
// deeper readers retain the ordinary decoder's validation and diagnostics.
template <std::size_t N, bool CheckKeys, bool CheckUtf8>
auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::try_decode_document(
    Reader& reader, State& s, std::string_view input, types::Dom& out) const -> bool
  requires(!CheckKeys && N <= 128)
{
  using namespace ::hosq::detail;
  auto* storage = s.document_storage;
  if (!storage || !storage->destination() || input.size() >= kDomNullIdx ||
      storage->input().data() != input.data() || storage->input().size() != input.size())
    return false;
  reader.reset_stream(s, input);
  if (s.failure) return false;
  auto& dest = *storage->destination();
  auto& data = DomInternalAccess::storage(dest);
  auto& nodes = data.nodes;
  if (nodes.capacity() == 0) nodes.reserve(std::min<std::size_t>(input.size() / 7 + 12, 256));
  // While the wire backs the DOM, the empty byte arena is available for folding.
  s.scalar_pool().swap(data.arena);
  yaml::reader_impl::Parser<Reader, true> parser{s, nodes};
  parser.parse_document(true);
  // The parser emits pool slices in source order. Commit only after the
  // suffix is valid, so a retry can still read the original YAML.
  const bool success =
      !parser.declined && parser.pending_tag.empty() && !s.failure && !nodes.empty();
  if (success) parser.commit_strings(storage->input().data());
  s.scalar_pool().clear();
  data.arena.swap(s.scalar_pool());
  if (!success) {
    nodes.clear();
    return false;
  }
  data.wire.external = storage->input();
  data.shared_payloads = parser.has_alias;
  nodes[0].next_sibling = kDomNullIdx;
  out.value() = std::move(dest);
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto UnescapeString<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>, Format::yaml>::operator()(
    std::string, const Context& ctx) const -> std::string {
  std::string out;
  (void)ctx.reader().read_string(ctx.reader_state(), out);
  return out;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Context>
auto DecodeStringView<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, const Context& ctx) const -> std::string_view {
  const auto& s = ctx.reader_state();
  if (s.token.context != static_cast<std::uint8_t>(detail::NativeContext::string)) {
    detail::report_reader_error(ctx.reader(), s,
                                {ErrorCode::type_mismatch, s.token.offset, "expected string"});
    return {};
  }
  if (s.current < s.events.size() && s.events[s.current].token.from_pool) {
    detail::report_reader_error(ctx.reader(), s,
                                {ErrorCode::unsupported_type, s.token.offset,
                                 "YAML string requiring decoding cannot be borrowed as string_view; "
                                 "use types::String in a Document"});
    return {};
  }
  return {s.input.data() + s.token.offset, s.token.length};
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    DecodeContext<T, Reader, Phase>& ctx) const -> void {
  auto& reader = ctx.reader();
  auto& s = ctx.reader_state();
  if constexpr (Phase == TryPhase::normal) {
    if (!reader.next_token(s)) [[unlikely]]
      return;
  }
  if (s.token.type == TokenType::Scalar) return;
  if ((s.token.type == TokenType::ObjectBegin || s.token.type == TokenType::ArrayBegin) &&
      s.current < s.events.size()) {
    const std::size_t end_idx = s.events[s.current].link();
    if (end_idx < s.events.size()) {
      s.tag.clear();
      s.current = end_idx;
      s.cursor = end_idx + 1;
      s.token = s.events[end_idx].token.get();
      s.scalar = s.events[end_idx].scalar_value();
      return;
    }
  }
  ::hosq::detail::report_reader_error(reader, s,
                                      {ErrorCode::type_mismatch, s.token.offset,
                                       "YAML decode::skip expected scalar, array, or object"});
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void {}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T, TryPhase Phase>
auto DecodeSkipValue<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::operator()(
    const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  (*this)(ctx);
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class IntT>
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::read_scalar_int(const auto& ev,
                                                                                IntT& out) noexcept
    -> bool {
  if (ev.template is_scalar<std::int64_t>()) {
    const auto v = ev.template scalar_as<std::int64_t>();
    if (!std::in_range<IntT>(v)) return false;
    out = static_cast<IntT>(v);
    return true;
  }
  if (ev.template is_scalar<std::uint64_t>()) {
    const auto v = ev.template scalar_as<std::uint64_t>();
    if (!std::in_range<IntT>(v)) return false;
    out = static_cast<IntT>(v);
    return true;
  }
  return false;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::read_scalar_double(
    const auto& ev, double& out) noexcept -> bool {
  if (ev.template is_scalar<double>()) {
    out = ev.template scalar_as<double>();
    return true;
  }
  if (ev.template is_scalar<std::int64_t>()) {
    out = static_cast<double>(ev.template scalar_as<std::int64_t>());
    return true;
  }
  if (ev.template is_scalar<std::uint64_t>()) {
    out = static_cast<double>(ev.template scalar_as<std::uint64_t>());
    return true;
  }
  return false;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::event_string(
    const State& s, std::size_t idx) noexcept -> std::string_view {
  const auto& ev = s.events[idx];
  if (ev.token.from_pool) return ev.pooled(s.scalar_pool());
  return {s.input.data() + ev.token.offset, ev.token.length};
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <bool Floating, class Number>
HOSQ_ALWAYS_INLINE auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::read_number(
    const auto& ev, Number& out) noexcept -> bool {
  if (!ev.token.direct_scalar(C::number)) return false;
  if constexpr (!Floating)
    return read_scalar_int(ev, out);
  else if constexpr (std::same_as<Number, double>)
    return read_scalar_double(ev, out);
  else
    return false;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class T>
auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::try_read_array(State& s,
                                                                                    std::span<T> out)
    -> bool {
  if (!s.document_storage || !s.aliases.empty() || s.current >= s.events.size() ||
      s.cursor != s.current + 1)
    return false;
  const auto& open = s.events[s.current];
  const auto end = open.link();
  if (open.token.has_tag || open.token.is_alias || end >= s.events.size() || end < s.cursor ||
      end - s.cursor != out.size())
    return false;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const auto& ev = s.events[s.cursor + i];
    if constexpr (std::same_as<T, std::string_view>) {
      if (!ev.token.direct_scalar(C::string)) return false;
      out[i] = s.document_storage->save(event_string(s, s.cursor + i));
    } else if constexpr (std::same_as<T, double>) {
      // The element pipeline requires a floating-point scalar, even for
      // an integer whose value could be represented exactly as a double.
      if (!ev.token.direct_scalar(C::number) || !ev.template is_scalar<double>()) return false;
      out[i] = ev.template scalar_as<double>();
    } else if (!read_number<std::floating_point<T>>(ev, out[i])) {
      return false;
    }
  }
  finish_container(s, end);
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::decode_local_scalar(
    Value& value, const State& s, std::size_t index) -> bool {
  using Dec = typename Value::decoder_type;
  using Storage = typename Value::storage_type;
  const auto& ev = s.events[index];
  if constexpr (detail::document_text<Dec> || detail::IsOwnedTypedStringPipeline<Dec>::value) {
    if (!ev.token.direct_scalar(C::string)) return false;
    if constexpr (detail::document_text<Dec>) {
      if (!s.document_storage) return false;
      value.value() = s.document_storage->save(event_string(s, index));
    } else {
      const auto text = event_string(s, index);
      value.value().assign(text.data(), text.size());
    }
  } else if constexpr (std::same_as<Dec, ScalarOnce<decode::detail::TypedBooleanImpl>>) {
    if (!ev.token.direct_scalar(C::boolean)) return false;
    value.value() = ev.template scalar_as<bool>();
  } else if constexpr (std::same_as<Dec,
                                    ScalarOnce<decode::detail::TypedNumberImpl<double, true>>>) {
    double number{};
    if (!read_number<true>(ev, number)) return false;
    value.value() = number;
  } else if constexpr (std::integral<Storage> && !std::same_as<Storage, bool> &&
                       std::same_as<Dec,
                                    ScalarOnce<decode::detail::TypedNumberImpl<Storage, false>>>) {
    Storage number{};
    if (!read_number<false>(ev, number)) return false;
    value.value() = number;
  } else {
    return false;
  }
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::decode_local_array(
    Value& value, const State& s, std::size_t first, std::size_t end) -> bool {
  using Dec = typename Value::decoder_type;
  using View = detail::DocumentArray<Dec>;
  if constexpr (View::text || View::value)
    if (!s.document_storage) return false;
  const auto count = end - first;
  if constexpr (View::text) {
    if (count > 4096) return false;
    auto* dest = count ? s.document_storage->template slots<std::string_view>(count) : nullptr;
    for (std::size_t i = 0; i < count; ++i) {
      if (!s.events[first + i].token.direct_scalar(C::string)) return false;
      std::construct_at(dest + i, s.document_storage->save(event_string(s, first + i)));
    }
    value.value() = typename Value::storage_type(dest, count);
  } else {
    using Info = std::conditional_t<View::value, View, detail::TypedNumArrayPipelineInfo<Dec>>;
    using Number = typename Info::elem_type;
    if constexpr (View::value) {
      auto* dest = count ? s.document_storage->template slots<Number>(count) : nullptr;
      for (std::size_t i = 0; i < count; ++i) {
        Number number{};
        if (!read_number<Info::floating>(s.events[first + i], number)) return false;
        std::construct_at(dest + i, number);
      }
      value.value() = typename Value::storage_type(dest, count);
    } else {
      std::vector<Number> values;
      values.reserve(count);
      for (auto i = first; i < end; ++i) {
        Number number{};
        if (!read_number<Info::floating>(s.events[i], number)) return false;
        values.push_back(number);
      }
      value.value() = std::move(values);
    }
  }
  return true;
}

// A miss leaves the cursor at the original value. Only advance past the
// matching close when every array element has been accepted.
template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::try_decode_local(
    Value& value, const State& s, std::size_t& cur, std::size_t end_limit) -> bool {
  using Dec = typename Value::decoder_type;
  if (cur >= end_limit) return false;
  if constexpr (detail::DocumentArray<Dec>::text || detail::DocumentArray<Dec>::value ||
                detail::TypedNumArrayPipelineInfo<Dec>::value) {
    const auto& ev = s.events[cur];
    if (ev.token.is_alias || ev.token.has_tag || ev.token.type != TokenType::ArrayBegin ||
        ev.link() >= end_limit || ev.link() <= cur)
      return false;
    if (!decode_local_array(value, s, cur + 1, ev.link())) return false;
    cur = ev.link() + 1;
  } else if constexpr (!CheckKeys &&
                       std::same_as<Dec,
                                    types::Mapping<types::String, types::String>::decoder_type>) {
    // A completed tape owns the decoded scalars. Keep the cursor and value
    // untouched if tags, aliases or a nested value require normal traversal.
    if (!s.document_storage || !s.aliases.empty()) return false;
    const auto& ev = s.events[cur];
    if (ev.token.is_alias || ev.token.has_tag || ev.token.type != TokenType::ObjectBegin ||
        ev.link() >= end_limit || ev.link() <= cur || (ev.link() - cur - 1) % 2 != 0)
      return false;
    for (auto i = cur + 1; i < ev.link(); ++i)
      if (!s.events[i].token.direct_scalar(C::string)) return false;
    auto& entries = value.value();
    entries.clear();
    entries.reserve((ev.link() - cur - 1) / 2);
    for (auto i = cur + 1; i < ev.link(); i += 2) {
      const auto key = s.document_storage->save(event_string(s, i));
      const auto text = s.document_storage->save(event_string(s, i + 1));
      entries.emplace_back(key, text);
    }
    cur = ev.link() + 1;
  } else {
    if (!decode_local_scalar(value, s, cur)) return false;
    ++cur;
  }
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class Value>
  requires(::hosq::detail::TypedNumArrayPipelineInfo<typename Value::decoder_type>::value ||
           ::hosq::detail::DocumentArray<typename Value::decoder_type>::text ||
           ::hosq::detail::DocumentArray<typename Value::decoder_type>::value)
HOSQ_ALWAYS_INLINE auto
EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::decode_named_match(Value& value,
                                                                                   Reader&,
                                                                                   State& s) const
    -> bool {
  if (s.failure || !s.aliases.empty() || s.cursor >= s.events.size()) return false;
  std::size_t after = s.cursor;
  if (!try_decode_local(value, s, after, s.events.size())) return false;
  s.cursor = after;
  s.current = after - 1;
  s.tag.clear();
  s.token = s.events[s.current].token.get();
  s.scalar = s.events[s.current].scalar_value();
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
inline auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::object_end(
    const State& s) noexcept -> std::size_t {
  if (s.failure || !s.aliases.empty() || s.current >= s.events.size() ||
      s.events[s.current].token.type != TokenType::ObjectBegin)
    return s.events.size();
  return s.events[s.current].link();
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
inline void EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::finish_container(
    State& s, std::size_t end) {
  s.current = end;
  s.cursor = end + 1;
  s.token = s.events[end].token.get();
  s.tag.clear();
  s.scalar = {};
}

// Resume at the first out-of-order key. Commit only whole built-in
// fields so the token reader can handle aliases, tags and diagnostics.
template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
  requires(!SkipUnknown && sizeof...(Entries) > 0 && sizeof...(Entries) <= 8)
auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::decode_projection_members(
    std::tuple<Entries&...>& fields, Reader&, State& s,
    ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  // Reserve the unordered fast path for nested objects. A single root
  // mapping cannot amortize another field dispatcher over repeated rows.
  if (s.current == 0) return false;
  const auto end = object_end(s);
  if (end >= s.events.size()) return false;
  auto cur = s.cursor;
  while (cur < end) {
    if (!s.events[cur].token.direct_scalar(C::string)) break;
    const auto key = event_string(s, cur);
    auto next = cur + 1;
    auto step = [&]<std::size_t I>() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      using Field = std::remove_cvref_t<std::tuple_element_t<I, std::tuple<Entries...>>>;
      if (key != Field::key_literal.view() || seen[I]) return false;
      auto& val = ::hosq::detail::EntryAccess::value_elem(std::get<I>(fields));
      if (!try_decode_local(val, s, next, end)) return false;
      seen.set(I);
      return true;
    };
    if (![&]<std::size_t... I>(std::index_sequence<I...>) -> bool {
          return (step.template operator()<I>() || ...);
        }(std::index_sequence_for<Entries...>{}))
      break;
    cur = next;
  }
  if (cur != end) {
    s.cursor = cur;
    return false;
  }
  finish_container(s, end);
  return true;
}

template <std::size_t N, bool CheckKeys, bool CheckUtf8>
template <class... Entries, class Fallback>
auto EntryInput<yaml::reader_impl::Reader<N, CheckKeys, CheckUtf8>>::decode_ordered_entries(
    std::tuple<Entries&...>& entries, Reader&, State& s, Fallback& fallback,
    std::size_t* prefix) const -> bool {
  const auto end = object_end(s);
  if (end >= s.events.size()) {
    (void)std::apply([&](auto&... entry) -> bool { return (fallback(entry) && ...); }, entries);
    return false;
  }

  auto cur = s.cursor;
  auto step_entry = [&]<class Entry>(Entry& entry) -> bool {
    using Field = std::remove_cvref_t<Entry>;
    if constexpr (::hosq::detail::ConstKeyEntryT<Field>) {
      if (cur < end && s.aliases.empty() && s.events[cur].token.direct_scalar(C::string) &&
          event_string(s, cur) == Field::key_literal.view()) {
        auto next = cur + 1;
        auto& val = ::hosq::detail::EntryAccess::value_elem(entry);
        if (try_decode_local(val, s, next, end)) {
          cur = next;
          if (prefix) ++*prefix;
          return true;
        }
      }
    }
    s.cursor = cur;
    if (!fallback(entry) || s.failure) return false;
    cur = s.cursor;
    return true;
  };

  if (!std::apply([&](auto&... entry) -> bool { return (step_entry(entry) && ...); }, entries))
    return false;
  if (cur != end || !s.aliases.empty()) {
    s.cursor = cur;
    return false;
  }
  finish_container(s, end);
  return true;
}

}  // namespace hosq::ext
