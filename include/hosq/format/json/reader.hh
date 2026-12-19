#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "hosq/context.hh"
#include "hosq/detail/as_tuple.hh"
#include "hosq/detail/byte_data.hh"
#include "hosq/detail/compiler.hh"
#include "hosq/detail/conversion/number_parse.hh"
#include "hosq/detail/conversion/quoted_string.hh"
#include "hosq/entry.hh"
#include "hosq/error.hh"
#include "hosq/format/detail/direct_text_schema.hh"
#include "hosq/format/detail/option.hh"
#include "hosq/format/json/detail/dom_array_jit.hh"
#include "hosq/format/json/detail/dom_key_jit.hh"
#include "hosq/format/json/detail/dom_object_jit.hh"
#include "hosq/format/json/detail/dom_row_jit.hh"
#include "hosq/format/json/detail/scalar_codec.hh"
#include "hosq/frame_storage.hh"
#include "hosq/meta_match.hh"
#include "hosq/pipeline/decode.hh"
#include "hosq/pipeline/detail/typed_pipeline_traits.hh"
#include "hosq/pipeline/dom.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/store.hh"
#include "hosq/pipeline/string.hh"
#include "hosq/pipeline/typed_containers.hh"
#include "hosq/pipeline/typed_decode.hh"
#include "hosq/pipeline/validate.hh"
#include "hosq/reader_base.hh"
#include "hosq/types_string.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::json {

// The caller guarantees this many readable zero bytes after the input.
enum class InputPadding : std::uint8_t { none = 0, zero_padded_4 = 4, zero_padded_8 = 8 };

// A performance hint only. All modes accept the same JSON whitespace.
enum class WhitespaceMode : std::uint8_t { Pretty, Compact, Auto };

// The build and platform must also support JIT. Duplicate checking covers
// decoded keys in every object and needs dynamic storage for arbitrary keys.
struct ReaderOptions {
  bool jit = true;
  bool check_duplication = false;
  std::size_t max_depth = 128;
  InputPadding padding = InputPadding::none;
  WhitespaceMode whitespace = WhitespaceMode::Auto;
  FrameStorage frames = FrameStorage::dynamic;
  // Disable only when the caller guarantees the input encoding.
  // Escapes, surrogate pairs and control characters still follow JSON syntax.
  bool check_utf8 = true;
};

using ParseOption = ::hosq::detail::option::ReaderSettings<ReaderOptions>;

}  // namespace hosq::json

namespace hosq::json::detail {

constexpr auto plain_member_key(std::string_view key) -> bool;

template <class Reader, StringLiteral Key, bool Scanned = false>
struct MemberInput;
template <class Reader>
struct ScalarInput;
template <class Reader>
struct ArrayInput;

}  // namespace hosq::json::detail

namespace hosq {
namespace json {

enum class JsonFastExpect : std::uint8_t {
  value,
  value_or_end,
  key_or_end,
  colon_delimiter,
  comma_delimiter,
};

template <std::size_t MaxDepth, FrameStorage StorageMode>
struct JsonFastReaderCheckpoint {
  const char* pos{};
  std::size_t ctx_size{};
  JsonFastExpect expect{};

  struct FixedSnapshot {
    std::array<std::uint8_t, MaxDepth> frames;
    Token token;
  };

  struct NoSnapshot {};

  [[no_unique_address]] std::conditional_t<StorageMode == FrameStorage::fixed, FixedSnapshot,
                                           NoSnapshot> snapshot{};
};

template <std::size_t MaxDepth, FrameStorage StorageMode>
struct JsonFastReaderState {
  ::hosq::detail::DocumentStorage* document_storage{};
  const char* begin{nullptr};
  mutable const char* pos{nullptr};
  const char* end{nullptr};

  std::string_view input_view{};

  Token current{
      .offset = 0,
      .length = 0,
      .type = TokenType::End,
      .context = static_cast<std::uint8_t>(JsonTokenContext::none),
  };

  std::array<std::uint8_t, MaxDepth> ctx_stack{};
  std::size_t ctx_size{0};

  JsonFastExpect expect{JsonFastExpect::value};
  mutable hosq::detail::ErrorInfo last_error{hosq::detail::ErrorInfo::ok()};
  mutable bool error_flag{false};
  mutable Token error_token{
      .offset = 0,
      .length = 0,
      .type = TokenType::Error,
      .context = 0,
  };

  [[nodiscard]] auto checkpoint() const noexcept -> JsonFastReaderCheckpoint<MaxDepth, StorageMode>;

  auto rollback(const JsonFastReaderCheckpoint<MaxDepth, StorageMode>& cp) noexcept -> void;
};

/// Not thread-safe. Use a separate reader and state per thread.
template <std::size_t MaxDepth = 128, InputPadding Padding = InputPadding::none,
          WhitespaceMode Mode = WhitespaceMode::Auto,
          FrameStorage StorageMode = FrameStorage::dynamic, bool Jit = true, bool CheckUtf8 = true>
class FastReader
    : public ReaderBase<FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
 public:
  static constexpr bool zero_allocation_reader = StorageMode == FrameStorage::fixed;
  static constexpr ReaderOptions options{.jit = Jit,
                                         .max_depth = MaxDepth,
                                         .padding = Padding,
                                         .whitespace = Mode,
                                         .frames = StorageMode,
                                         .check_utf8 = CheckUtf8};
  static constexpr auto input_padding = Padding;
  static constexpr auto whitespace_mode = Mode;
  static constexpr std::size_t padding_bytes = static_cast<std::size_t>(Padding);
  using input_type = std::string_view;
  using state_type = JsonFastReaderState<MaxDepth, StorageMode>;

  FastReader() = default;

  // The concrete object lives throughout the callback. Its pointer must not
  // escape. State is shared, so cursor/error/checkpoint semantics are unchanged.
  template <class Function>
    requires(Mode == WhitespaceMode::Auto)
  HOSQ_ALWAYS_INLINE auto with_reader(state_type& state, Function&& function) const
      -> decltype(auto);

  HOSQ_ALWAYS_INLINE auto reset(state_type& st, input_type input) const noexcept -> void;

  HOSQ_ALWAYS_INLINE auto next_token_impl(state_type& st) const noexcept -> bool;

  // A hint only selects a fast path. A custom pipeline may have advanced the
  // reader itself, so unexpected states still use the original state machine.
  template <Expect E, JsonTokenContext Kind = JsonTokenContext::none>
  HOSQ_ALWAYS_INLINE auto next_token_impl(state_type& st) const noexcept -> bool;

  // These callers have a static position proof. Validate the input directly;
  // there is no runtime expect load, switch, or advisory-state guard here.
  template <ReadPosition Position>
  HOSQ_ALWAYS_INLINE auto next_token_impl(state_type& st) const noexcept -> bool;

 private:
  // Clear a previous failure when a subsequent reader operation succeeds.
  static HOSQ_ALWAYS_INLINE void clear_success_error(state_type& st) noexcept;

  template <StringLiteral Key, int CommaHint = -1>
  HOSQ_ALWAYS_INLINE auto const_member_start(const state_type& st,
                                             const char** key_end = nullptr) const -> const char*;

  friend struct ext::EntryInput<FastReader>;

  static consteval auto builtin_member_skip() -> bool;

  HOSQ_ALWAYS_INLINE auto select_projection_key(state_type& st, const char* first,
                                                std::size_t length) const -> void;

 public:
  // A successful probe performs the normal key/value transition without
  // materializing an intermediate key token. A miss leaves all state intact.
  template <StringLiteral Key, int CommaHint = -1>
  HOSQ_ALWAYS_INLINE auto try_read_const_member(state_type& st) const -> bool;

  // A hit establishes the pending-member phase encoded by MemberInput.
  // Projected entries expose the same resolved key as ordinary key lookup.
  template <StringLiteral Key, bool Projected = false, int CommaHint = -1>
  HOSQ_ALWAYS_INLINE auto begin_const_scalar_member(state_type& st) const -> bool;

  HOSQ_ALWAYS_INLINE auto begin_projection_scalar_member(state_type& st, const char* p) const
      -> bool;

  HOSQ_ALWAYS_INLINE auto begin_projection_container_member(state_type& st, const char* p) const
      -> bool;

  HOSQ_ALWAYS_INLINE void materialize_scalar_member(state_type& st) const;

  // These value operations require the pending-member phase established by
  // begin_const_scalar_member. A miss leaves it intact for materialization.
  HOSQ_ALWAYS_INLINE auto try_read_member_string_view(state_type& st, std::string_view& value) const
      -> bool;

  HOSQ_ALWAYS_INLINE auto try_read_member_boolean(state_type& st, bool& value) const -> bool;

  template <class T>
  HOSQ_ALWAYS_INLINE auto try_read_member_number(state_type& st, T& value) const -> bool;

  // Optional transactional operation for an exact built-in numeric collect.
  // The ordinary Collect path remains responsible for every diagnostic: a
  // miss leaves both the Reader state and output untouched.
  template <class T, std::size_t N>
    requires decode::detail::Number<T>
  HOSQ_ALWAYS_INLINE auto try_read_number_array(state_type& st, std::array<T, N>& value) const
      -> bool;

  using indexed_member_reader = FastReader;

  template <class... Handlers, class ScanKey, bool DeferredKey>
  HOSQ_ALWAYS_INLINE auto match_const_key(state_type& st, std::tuple<Handlers...>& handlers,
                                          ScanKey scan_key,
                                          std::bool_constant<DeferredKey> deferred) const -> bool {
    return match_schema_key(st, handlers, scan_key, deferred);
  }

  template <class Fn, StringLiteral... Keys, class ScanKey, bool DeferredKey>
  HOSQ_ALWAYS_INLINE auto match_const_key(state_type& st,
                                          meta::detail::IndexedHandlers<Fn, Keys...>& handlers,
                                          ScanKey scan_key,
                                          std::bool_constant<DeferredKey> deferred) const -> bool {
    return match_schema_key(st, handlers, scan_key, deferred);
  }

  static HOSQ_ALWAYS_INLINE auto is_round_to_nearest() noexcept -> bool;

  // Exact IEEE-754 fast path for short decimal floats without exponent
  // (up to 15 significant digits, 1..15 fractional digits: both mantissa < 2^53
  // and 10^frac_digits <= 10^15 are exact in binary64). Use the configured
  // backend when division would follow a different rounding mode.
  static HOSQ_ALWAYS_INLINE auto try_parse_short_decimal(const char* first, const char* end,
                                                         double& out,
                                                         const char*& parsed_end) noexcept -> bool;

  // Keep integer digits inline; use the shared backend for exceptional input.
  // Float/double use JSON from_chars over the full remaining bounded input.
  template <class T>
  static HOSQ_ALWAYS_INLINE auto parse_number(const char* first, const char* end, T& out)
      -> std::from_chars_result;

  static HOSQ_ALWAYS_INLINE auto try_read_binary64(const char* first, const char* end, double& out,
                                                   const char*& parsed_end) -> bool;

  template <class T, bool Floating>
  static HOSQ_ALWAYS_INLINE auto try_parse_typed_number(const char* first, const char* end, T& out,
                                                        const char*& parsed_end) -> bool;

  // The adjacent scalar scan + numeric decode can use from_chars' end
  // pointer as the token boundary. No preliminary scalar-length pass is needed.
  // Resolved tokens, invalid prefixes and escapes keep the original path so
  // error details, partial writes and cached token lengths remain unchanged.
  template <class T>
  HOSQ_ALWAYS_INLINE auto read_number_impl(const state_type& st, T& value) const -> bool;

 private:
  template <class Handlers, class ScanKey, bool DeferredKey>
  HOSQ_ALWAYS_INLINE auto match_schema_key(state_type& st, Handlers& handlers, ScanKey& scan_key,
                                           std::bool_constant<DeferredKey>) const -> bool;

  template <class T>
  HOSQ_COLD_NOINLINE auto read_number_fallback(const state_type& st, T& value) const -> bool;

 public:
  // Sets the error flag and records err (first call wins; subsequent calls are
  // no-ops). After this, current_token() always returns a TokenType::Error
  // token.
  HOSQ_COLD_NOINLINE void report_error(const state_type& st, Error err) const noexcept;

  void clear_error(const state_type& st) const noexcept;

  [[nodiscard]] HOSQ_ALWAYS_INLINE auto current_token(const state_type& st) const noexcept
      -> const Token&;

  // Mutable overload used by ext::ScanScalar specializations to cache resolved
  // lengths directly into the token.
  [[nodiscard]] HOSQ_ALWAYS_INLINE auto current_token(state_type& st) const noexcept -> Token&;

  [[nodiscard]] HOSQ_ALWAYS_INLINE auto error(const state_type& st) const noexcept -> Error;

  [[nodiscard]] HOSQ_ALWAYS_INLINE auto input(const state_type& st) const noexcept -> BytesView;

  // Scan full bounded blocks; escape handling and the short tail stay scalar.
  // No padding, prepass, allocation or decoded-string buffer is required.
  static HOSQ_ALWAYS_INLINE auto string_end(const char* p, const char* end) noexcept -> const char*;

  // Advances st.pos past the current scalar token and caches its length.
  // Called by the state machine when a Scalar was never scanned by an ext::
  // step.
  HOSQ_ALWAYS_INLINE auto resolve_skip(state_type& st) const noexcept -> bool;

 private:
  static constexpr auto kStrCtx = static_cast<std::uint8_t>(JsonTokenContext::string);
  static constexpr auto kLitCtx = static_cast<std::uint8_t>(JsonTokenContext::literal);
  static constexpr auto kNoneCtx = static_cast<std::uint8_t>(JsonTokenContext::none);

  static auto plain_key_end(const char* first, const char* end) noexcept -> const char*;

  HOSQ_ALWAYS_INLINE auto try_skip_scalar_member(state_type& st, const char* p) const noexcept
      -> bool;

  static HOSQ_ALWAYS_INLINE auto is_ws(char c) noexcept -> bool;

  static HOSQ_ALWAYS_INLINE auto skip_ws_generic(const char*& p, const char* end) noexcept -> bool;

#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  static auto skip_ws_pretty_slow(const char*& p, const char* end) noexcept -> bool;

  static HOSQ_ALWAYS_INLINE auto skip_ws_pretty(const char*& p, const char* end) noexcept -> bool;

 public:
  static HOSQ_ALWAYS_INLINE auto skip_whitespace(const char*& p, const char* end) noexcept -> bool;

 private:
  static HOSQ_ALWAYS_INLINE auto off(const state_type& st, const char* p) noexcept -> std::size_t;

  static HOSQ_ALWAYS_INLINE auto is_num_start(char c) noexcept -> bool;

  static HOSQ_ALWAYS_INLINE auto make_tok(std::size_t o, std::size_t len, TokenType type,
                                          std::uint8_t ctx) noexcept -> Token;

  static HOSQ_ALWAYS_INLINE auto lazy_scalar(std::size_t content_off, std::uint8_t ctx) noexcept
      -> Token;

  HOSQ_ALWAYS_INLINE auto push_ctx(state_type& st, std::uint8_t kind,
                                   std::size_t err_off) const noexcept -> bool;

  HOSQ_ALWAYS_INLINE auto pop_ctx(state_type& st) const noexcept -> void;

  [[nodiscard]]
  HOSQ_ALWAYS_INLINE auto in_object(const state_type& st) const noexcept -> bool;

  auto read_one(state_type& st, Token& out) const noexcept -> bool;

  template <JsonTokenContext Kind = JsonTokenContext::none>
  HOSQ_ALWAYS_INLINE auto read_value(state_type& st, Token& out) const noexcept -> bool;

  template <JsonTokenContext Kind = JsonTokenContext::none>
  HOSQ_ALWAYS_INLINE auto read_value_or_array_end(state_type& st, Token& out) const noexcept -> bool;

  HOSQ_ALWAYS_INLINE auto read_key(state_type& st, bool allow_end, Token& out) const noexcept
      -> bool;

  // After a key string token: skip it if unresolved, find ':', then read value.
  template <JsonTokenContext Kind = JsonTokenContext::none>
  HOSQ_ALWAYS_INLINE auto read_colon_then_value(state_type& st, Token& out) const noexcept -> bool;

  // After a value token: skip it if unresolved, then find ',' or '}' or ']'.
  template <JsonTokenContext Kind = JsonTokenContext::none>
  HOSQ_ALWAYS_INLINE auto read_comma_or_close(state_type& st, Token& out) const noexcept -> bool;
};

namespace detail {

// The checked token reader also covers typed fields and skipped subtrees.
// It owns no cursor outside its state. Speculative decodes restore both the
// token stream and the keys already observed in each open object.
template <ReaderConcept Base>
class DuplicateCheckingReader : public ReaderBase<DuplicateCheckingReader<Base>> {
  static_assert(ReaderTraits<Base>::format == Format::json);

  struct Frame {
    bool object{};
    bool key{};
    std::unordered_set<std::string> names;
  };

 public:
  using input_type = typename Base::input_type;
  static constexpr ReaderOptions options = []() -> auto {
    ReaderOptions result;
    if constexpr (requires { Base::options; }) result = Base::options;
    result.check_duplication = true;
    return result;
  }();
  static_assert(options.frames != FrameStorage::fixed,
                "checking arbitrary object keys requires dynamic storage");

  struct state_type {
    ::hosq::detail::DocumentStorage* document_storage{};
    typename Base::state_type cursor;
    std::vector<Frame> stack;
    std::string name;

    [[nodiscard]] auto checkpoint() const -> state_type { return *this; }

    void rollback(const state_type& saved) { *this = saved; }
  };

  void reset(state_type& state, input_type input);
  auto next_token_impl(state_type& state) -> bool;

  [[nodiscard]] auto current_token(const state_type& state) const -> const Token& {
    return base_.current_token(state.cursor);
  }

  [[nodiscard]] auto input(const state_type& state) const -> BytesView {
    return base_.input(state.cursor);
  }

  [[nodiscard]] auto error(const state_type& state) const -> Error {
    return base_.error(state.cursor);
  }

  void report_error(const state_type& state, Error error) const {
    base_.report_error(state.cursor, std::move(error));
  }

  void clear_error(const state_type& state) const { base_.clear_error(state.cursor); }

  template <class Handlers, class Scan, bool Deferred>
  auto match_const_key(state_type& state, Handlers& handlers, Scan, std::bool_constant<Deferred>)
      -> bool {
    return meta::match(std::string_view(state.name), handlers);
  }

 private:
  Base base_;
};

// Preserve positional Reader<Depth, Padding, Mode, Storage> spelling.
template <auto Config, InputPadding P, WhitespaceMode M, FrameStorage S>
consteval auto reader_options() -> ReaderOptions {
  if constexpr (std::integral<decltype(Config)>) {
    static_assert(!std::same_as<decltype(Config), bool> && Config >= 0);
    return {
        .max_depth = static_cast<std::size_t>(Config), .padding = P, .whitespace = M, .frames = S};
  } else {
    static_assert(P == InputPadding::none && M == WhitespaceMode::Auto && S == FrameStorage::dynamic,
                  "use one options object");
    return ::hosq::detail::option::resolve_options<ReaderOptions, Config>();
  }
}

template <ReaderOptions Options>
using SelectedReader = std::conditional_t<
    Options.check_duplication,
    DuplicateCheckingReader<FastReader<Options.max_depth, Options.padding, Options.whitespace,
                                       Options.frames, Options.jit, Options.check_utf8>>,
    FastReader<Options.max_depth, Options.padding, Options.whitespace, Options.frames, Options.jit,
               Options.check_utf8>>;

}  // namespace detail

template <auto Config = ReaderOptions{}, InputPadding Padding = InputPadding::none,
          WhitespaceMode Mode = WhitespaceMode::Auto,
          FrameStorage StorageMode = FrameStorage::dynamic>
using Reader = detail::SelectedReader<detail::reader_options<Config, Padding, Mode, StorageMode>()>;

template <std::size_t MaxDepth, InputPadding Padding = InputPadding::none,
          WhitespaceMode Mode = WhitespaceMode::Auto>
using ZeroAllocReader = FastReader<MaxDepth, Padding, Mode, FrameStorage::fixed>;

}  // namespace json

template <ReaderConcept Base>
struct ReaderTraits<json::detail::DuplicateCheckingReader<Base>> {
  static constexpr Format format = Format::json;
  static constexpr bool inline_member_handler = false;
  static constexpr bool is_binary_format = false;
};

namespace detail {

template <ReaderConcept Base>
struct DiagnosticReplayReader<json::detail::DuplicateCheckingReader<Base>>
    : DiagnosticReplayReader<Base> {};

}  // namespace detail

template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct ReaderTraits<json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using direct_collect_reader =
      json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  static constexpr Format format = Format::json;
  static constexpr bool inline_member_handler = false;
  static constexpr bool is_binary_format = false;
};

namespace detail {

// Diagnostics compare byte spans, so resolve lazy scalars on the replay cursor.
template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DiagnosticReplayReader<
    json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using type = json::FastReader<MaxDepth, json::InputPadding::none, json::WhitespaceMode::Auto,
                                FrameStorage::dynamic, true, CheckUtf8>;

  static auto next_token(type& reader, typename type::state_type& state) -> bool;
};

template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct ReaderErrorAccess<json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>;

  static auto get(const Reader&, const typename Reader::state_type& state) -> ErrorState;

  static void report(const Reader&, const typename Reader::state_type& state, ErrorInfo error);
};

}  // namespace detail

static_assert(ReaderConcept<json::FastReader<>>);

}  // namespace hosq

// ── ext specializations ──────────────────────────────────────────────────────

namespace hosq::ext {

template <std::size_t Depth, json::InputPadding Padding, FrameStorage StorageMode, bool Jit,
          bool CheckUtf8>
struct ReaderDispatch<
    json::FastReader<Depth, Padding, json::WhitespaceMode::Auto, StorageMode, Jit, CheckUtf8>> {
  // A direct object already has a specialized whole-document parser.
  // Its fallback can handle whitespace locally in one instantiation.
  template <class T>
  static constexpr bool use_single_reader =
      ::hosq::detail::use_fast_paths && ::hosq::detail::direct_text::IsDirectObject<T>::value;

  template <class Function>
  HOSQ_ALWAYS_INLINE auto operator()(json::FastReader<Depth, Padding, json::WhitespaceMode::Auto,
                                                      StorageMode, Jit, CheckUtf8>& reader,
                                     json::JsonFastReaderState<Depth, StorageMode>& state,
                                     Function&& function) const -> decltype(auto);
};

template <ReaderConcept R>
struct DecodeSkipValue;

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct ScanScalar<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using State = typename Reader::state_type;
  using member_skip_reader = Reader;  // Opt in only the builtin adapter.

  template <StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key>, Context&) const
      -> json::detail::MemberInput<Reader, Key, true>;

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const DecodeContext<T, Reader, Phase>&) const
      -> json::detail::ScalarInput<Reader>;

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE static auto resolved(const DecodeContext<T, Reader, Phase>& ctx) -> ScalarView;

  HOSQ_ALWAYS_INLINE static auto resolved(const Reader& reader, const State& st) -> ScalarView;

 private:
  static HOSQ_ALWAYS_INLINE auto advance_resolved(const State& st, const Token& tok) -> void;

  static HOSQ_ALWAYS_INLINE auto resolve_scalar(const Reader& reader, const State& st,
                                                const Token& tok) -> void;
};

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeSkipValue<
    hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using State = typename Reader::state_type;
  using member_skip_reader = Reader;  // Opt in only the builtin adapter.

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const ScalarView&, DecodeContext<T, Reader, Phase>&) const
      -> void;

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const
      -> void;

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const
      -> void;

  template <class T, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(DecodeContext<T, Reader, Phase>& ctx) const -> void;

 private:
  static HOSQ_ALWAYS_INLINE auto skip_scalar(const Reader& reader, State& st, const Token& tok)
      -> void;

#if defined(__GNUC__) || defined(__clang__)
  __attribute__((cold, noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  static void skip_error(State& st, ErrorCode code, std::size_t offset, const char* detail);

  // Return the first bracket outside a quoted string, or end. Each byte of
  // the classification word holds three independent flags. Multiplication by
  // 0x0101... sums the quote flags up to each lane; the low bits give parity.
  static HOSQ_ALWAYS_INLINE auto next_bracket(const char* p, const char* end) -> const char*;

  template <class T, TryPhase Phase>
  static HOSQ_ALWAYS_INLINE auto skip_container(DecodeContext<T, Reader, Phase>& ctx,
                                                TokenType expected_type, char expected_close)
      -> void;
};

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
struct DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
                 CheckDuplication> {
  using Reader = hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>;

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

  using BoundedReader = hosq::json::FastReader<MaxDepth, hosq::json::InputPadding::none, Mode,
                                               StorageMode, Jit, CheckUtf8>;
  static auto borrow(Dom& dom, std::span<char> input) -> bool;

  template <bool Prepared = false>
  static auto borrow_fixed(::hosq::detail::DomData& data, std::span<char> input) -> Error
    requires(StorageMode == FrameStorage::fixed && !CheckDuplication)
  {
    if (input.empty())
      return {.code = ErrorCode::unexpected_eof, .offset = 0, .detail = "expected JSON value"};
    if (input.size() > std::numeric_limits<std::uint32_t>::max())
      return {
          .code = ErrorCode::input_too_large, .offset = 0, .detail = "static DOM input too large"};
    if (borrow_direct<Prepared, true>(data, input)) return Error::ok();
    BoundedReader reader;
    typename BoundedReader::state_type state{};
    if (borrow_tokens<true>(data, input, reader, state)) return Error::ok();
    if (auto error = reader.error(state)) return error;
    return {ErrorCode::invalid_escape, reader.current_token(state).offset,
            "invalid JSON string body"};
  }

  using DocumentReader = json::FastReader<MaxDepth, json::InputPadding::zero_padded_8, Mode,
                                          StorageMode, Jit, CheckUtf8>;

  // Owned and borrowed storage stay valid through the last DOM access. The
  // suffix is initialized and excluded from the logical JSON length.
  template <std::size_t PaddingBytes>
  static auto document(Dom& dom, std::span<char> storage) -> bool {
    static_assert(PaddingBytes >= 16);
    if (storage.size() < PaddingBytes) return false;
    return borrow_into<true>(::hosq::detail::DomInternalAccess::storage(dom),
                             storage.first(storage.size() - PaddingBytes));
  }

 private:
  template <bool Prepared, bool Fixed>
  static auto borrow_direct(::hosq::detail::DomData& data, std::span<char> input) -> bool;

  template <bool Fixed>
  static auto borrow_tokens(::hosq::detail::DomData& data, std::span<char> input,
                            BoundedReader& reader, typename BoundedReader::state_type& state)
      -> bool;

  template <bool Prepared = false>
  static auto borrow_into(::hosq::detail::DomData& data, std::span<char> input) -> bool;

  template <class T, TryPhase Phase>
  static auto destination(const DecodeContext<T, Reader, Phase>& ctx) -> Dom* {
    if constexpr (std::same_as<T, Dom>) return &ctx.value();
    return nullptr;
  }

  static auto capture(Reader& reader, typename Reader::state_type& st, std::size_t max_depth,
                      Dom* target) -> Dom;
};

template <ReaderConcept Base>
struct DecodeSemanticScalar<json::detail::DuplicateCheckingReader<Base>>
    : json::detail::SemanticScalarCodec {};

template <ReaderConcept Base>
struct DecodeStringSource<json::detail::DuplicateCheckingReader<Base>>
    : json::detail::StringSourceCodec {};

template <ReaderConcept Base>
struct UnescapeString<json::detail::DuplicateCheckingReader<Base>, Format::json>
    : json::detail::UnescapeStringCodec {};

// Keep direct DOM parsing on its own checked node-index table. The token
// reader handles typed, nested and diagnostic paths without a prepass.
template <ReaderConcept Base>
  requires requires { typename DecodeDom<Base, true>::BoundedReader; }
struct DecodeDom<json::detail::DuplicateCheckingReader<Base>>
    : DecodeDomDefault<json::detail::DuplicateCheckingReader<Base>> {
  using Backend = DecodeDom<Base, true>;
  using BoundedReader = json::detail::DuplicateCheckingReader<typename Backend::BoundedReader>;
  using DocumentReader = json::detail::DuplicateCheckingReader<typename Backend::DocumentReader>;

  template <std::size_t PaddingBytes>
  static auto document(Dom& dom, std::span<char> storage) -> bool {
    return Backend::template document<PaddingBytes>(dom, storage);
  }

  static auto borrow(Dom& doc, std::span<char> input) -> bool { return Backend::borrow(doc, input); }
};

template <ReaderConcept Base>
  requires requires(std::string_view in, ::hosq::detail::DomData& data) {
    EntryInput<Base>::template try_decode_dom<true>(in, data);
  }
struct EntryInput<json::detail::DuplicateCheckingReader<Base>> {
  using Reader = json::detail::DuplicateCheckingReader<Base>;

  static auto try_decode_dom(std::string_view in, ::hosq::detail::DomData& data) -> bool {
    return EntryInput<Base>::template try_decode_dom<true>(in, data);
  }

  auto try_decode_document(Reader&, typename Reader::state_type&, std::string_view input,
                           Elem<decode::dom | store::assign, encode::dom>& out) const -> bool {
    return try_decode_dom(input, ::hosq::detail::DomInternalAccess::storage(out.value()));
  }
};

}  // namespace hosq::ext

namespace hosq::json::detail {

template <class Step>
struct NumberValue {};

template <decode::detail::Number T>
struct NumberValue<decode::detail::NumberImpl<T>> {
  using type = T;
};

template <class Step, class Context, class Default, class = void>
struct AcceptedInput {
  using type = Default;
};

template <class Step, class Context, class Default>
struct AcceptedInput<
    Step, Context, Default,
    std::void_t<typename Step::view_step, typename Step::template input_type<Context>>> {
  using type = std::conditional_t<std::same_as<typename Step::view_step, Step>,
                                  typename Step::template input_type<Context>, Default>;
};

template <class Native, class Ordinary, class Accepted = Native>
struct NativeInputView {
  template <class Step, class Context>
  using type = std::conditional_t<
      ::hosq::detail::use_fast_paths &&
          std::same_as<typename AcceptedInput<Step, Context, Ordinary>::type, Accepted>,
      Native, Ordinary>;

  template <class Step, class Context>
  HOSQ_ALWAYS_INLINE static auto get(Native& input, Context& ctx) -> type<Step, Context>;
};

}  // namespace hosq::json::detail

namespace hosq::ext {

template <class R>
struct InputView<json::detail::ScalarInput<R>>
    : json::detail::NativeInputView<json::detail::ScalarInput<R>, ScalarView> {};

template <class R>
struct InputView<json::detail::ArrayInput<R>>
    : json::detail::NativeInputView<json::detail::ArrayInput<R>, ArrayView> {};

template <class R, StringLiteral Key>
struct InputView<json::detail::MemberInput<R, Key, true>>
    : json::detail::NativeInputView<json::detail::MemberInput<R, Key, true>, ScalarView,
                                    json::detail::ScalarInput<R>> {};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeNumber<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>
    : DecodeNumberDefault<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ScalarInput<Reader>;
  using DecodeNumberDefault<Reader>::operator();

  template <class T, StringLiteral Key, class Context>
  HOSQ_COLD_NOINLINE auto decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input,
                                                 Context& ctx) const -> std::remove_cvref_t<T>;

  template <class T, StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key, true> input,
                                     Context& ctx) const -> std::remove_cvref_t<T>;

  template <class T, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&, const Context& ctx) const
      -> std::remove_cvref_t<T>;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeStringView<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>
    : DecodeStringViewDefault<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ScalarInput<Reader>;
  using DecodeStringViewDefault<Reader>::operator();

  template <StringLiteral Key, class Context>
  [[nodiscard]] HOSQ_COLD_NOINLINE auto decode_member_fallback(
      json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const -> std::string_view;

  template <StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key, true> input,
                                     Context& ctx) const -> std::string_view;

  template <class Storage, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&,
                                     const DecodeContext<Storage, Reader, Phase>& ctx) const
      -> std::string_view;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeBoolean<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>
    : DecodeBooleanDefault<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ScalarInput<Reader>;
  using DecodeBooleanDefault<Reader>::operator();

  template <StringLiteral Key, class Context>
  HOSQ_COLD_NOINLINE auto decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input,
                                                 Context& ctx) const -> bool;

  template <StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key, true> input,
                                     Context& ctx) const -> bool;

  template <class Storage, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&,
                                     DecodeContext<Storage, Reader, Phase>& ctx) const -> bool;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct ScanArray<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;

  template <class Storage, TryPhase Phase>
  HOSQ_ALWAYS_INLINE static auto resolved(const DecodeContext<Storage, Reader, Phase>& ctx)
      -> ArrayView;

  template <class Storage, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(DecodeContext<Storage, Reader, Phase>& ctx) const
      -> json::detail::ArrayInput<Reader>;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, auto Scan, auto Number, std::size_t N>
  requires(
      std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
      requires { typename json::detail::NumberValue<std::remove_cvref_t<decltype(Number)>>::type; })
struct DecodeCollect<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
                     Pipeline<Scan, Number>, N>
    : DecodeCollectDefault<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
                           Pipeline<Scan, Number>, N> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ArrayInput<Reader>;
  using Base = DecodeCollectDefault<Reader, Pipeline<Scan, Number>, N>;
  using Base::operator();

  template <class Storage, TryPhase Phase>
  HOSQ_COLD_NOINLINE auto decode_array_fallback(DecodeContext<Storage, Reader, Phase>& ctx) const
      -> std::array<typename Base::terminal_type, N>;

  template <class Storage, TryPhase Phase>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&,
                                     DecodeContext<Storage, Reader, Phase>& ctx) const
      -> std::array<typename Base::terminal_type, N>;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>> {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;

  template <auto First, auto... Rest>
  static consteval auto accepts(Pipeline<First, Rest...>*) -> bool;

  // YAML unescaping is an identity on JSON input.
  template <class Pipe>
  using IsOwnedJsonStringPipeline = hosq::detail::IsOwnedTypedStringPipeline<Pipe, true>;

  template <StringLiteral Key, TryPhase Phase, class Value>
  static consteval auto supports_scalar_fast_path() -> bool;

  template <bool Record = false, class Value>
  static HOSQ_ALWAYS_INLINE auto try_read_owned_string(Value& value, const char* first,
                                                       const char* end) -> const char*;

  template <class Value>
  static auto read_owned_escaped_string(Value& value, const char* first, const char* special,
                                        const char* end) -> const char*;

  template <StringLiteral Key, TryPhase Phase, class Value>
  static HOSQ_COLD_NOINLINE auto decode_owned_string_fallback(Value& value, Reader& reader,
                                                              typename Reader::state_type& state)
      -> void;

  template <StringLiteral Key, TryPhase Phase, class Value, class Prepare>
  static HOSQ_ALWAYS_INLINE auto decode_scalar(Value& value, Reader& reader,
                                               typename Reader::state_type& state, Prepare prepare)
      -> bool;

  template <StringLiteral Key, class Value>
  HOSQ_ALWAYS_INLINE auto decode(Value& value, Reader& reader,
                                 typename Reader::state_type& state) const -> bool;

  static HOSQ_COLD_NOINLINE auto prepare_matched_member_slow(Reader& reader,
                                                             typename Reader::state_type& state,
                                                             const char* first, std::size_t key_len)
      -> bool;

  template <StringLiteral Key, class Value>
  static HOSQ_COLD_NOINLINE auto decode_matched_member_fallback(Value& value, Reader& reader,
                                                                typename Reader::state_type& state,
                                                                const char* first) -> bool;

  template <bool Matched, int CommaHint = -1, class Item>
  static HOSQ_ALWAYS_INLINE auto decode_projected_member(Item& item, Reader& reader,
                                                         typename Reader::state_type& state,
                                                         const char* first = nullptr) -> bool;

  template <class Store>
  struct IsSimpleStore : std::false_type {};

  template <>
  struct IsSimpleStore<store::detail::AssignImpl> : std::true_type {};

  template <>
  struct IsSimpleStore<store::detail::OnceImpl> : std::true_type {};

  enum class LocalKind {
    Unsupported,
    StringView,
    Number,
    Boolean,
    TypedNumber,
    FixedNumbers,
    Null,
    NumberArray,
    NumberSpan,
  };

  template <class Pipe>
  struct LocalValueTraits {
    static constexpr auto kind = LocalKind::Unsupported;
  };

  template <auto Scan, auto Dec, auto Store>
    requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
             std::same_as<std::remove_cvref_t<decltype(Dec)>, decode::detail::StringViewImpl> &&
             IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Dec, Store>> {
    static constexpr auto kind = LocalKind::StringView;
  };

  template <auto Scan, auto Dec, auto Store>
    requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
             requires {
               typename json::detail::NumberValue<std::remove_cvref_t<decltype(Dec)>>::type;
             } && IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Dec, Store>> {
    static constexpr auto kind = LocalKind::Number;
    using value_type = typename json::detail::NumberValue<std::remove_cvref_t<decltype(Dec)>>::type;
  };

  template <auto Scan, auto Dec, auto Store>
    requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
             std::same_as<std::remove_cvref_t<decltype(Dec)>, decode::detail::BooleanImpl> &&
             IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Dec, Store>> {
    static constexpr auto kind = LocalKind::Boolean;
  };

  template <class Pipe>
    requires hosq::detail::TypedNumScalarPipeInfo<Pipe, true>::value
  struct LocalValueTraits<Pipe> : hosq::detail::TypedNumScalarPipeInfo<Pipe, true> {
    using value_type = typename hosq::detail::TypedNumScalarPipeInfo<Pipe, true>::elem_type;
    static constexpr auto kind = LocalKind::TypedNumber;
  };

  template <auto Scan, auto Dec, auto Store>
    requires(
        std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
        std::same_as<std::remove_cvref_t<decltype(Dec)>, decode::detail::ScalarCodecImpl<bool>> &&
        IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Dec, Store>> {
    static constexpr auto kind = LocalKind::Boolean;
  };

  template <class Pipe>
  struct NumScalarPipeInfo {
    static constexpr bool value = false;
  };

  template <auto Scan, auto Num>
    requires(
        std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
        requires { typename json::detail::NumberValue<std::remove_cvref_t<decltype(Num)>>::type; })
  struct NumScalarPipeInfo<Pipeline<Scan, Num>> {
    static constexpr bool value = true;
    using elem_type = typename json::detail::NumberValue<std::remove_cvref_t<decltype(Num)>>::type;
  };

  template <class Step>
  struct FixedNumCollectInfo {
    static constexpr bool value = false;
  };

  template <auto InnerPipe, auto N>
    requires(NumScalarPipeInfo<std::remove_cvref_t<decltype(InnerPipe)>>::value &&
             std::integral<decltype(N)> && !std::same_as<decltype(N), bool> && N >= 0)
  struct FixedNumCollectInfo<decode::detail::CollectImpl<InnerPipe, N>> {
    static constexpr bool value = true;
    using elem_type =
        typename NumScalarPipeInfo<std::remove_cvref_t<decltype(InnerPipe)>>::elem_type;
    static constexpr std::size_t size = static_cast<std::size_t>(N);
  };

  template <auto Scan, auto Collect, auto Store>
    requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanArray> &&
             FixedNumCollectInfo<std::remove_cvref_t<decltype(Collect)>>::value &&
             IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Collect, Store>> {
    static constexpr auto kind = LocalKind::FixedNumbers;
    using elem_type =
        typename FixedNumCollectInfo<std::remove_cvref_t<decltype(Collect)>>::elem_type;
    static constexpr std::size_t size =
        FixedNumCollectInfo<std::remove_cvref_t<decltype(Collect)>>::size;
  };

  template <auto Scan, auto Dec, auto Store>
    requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
             std::same_as<std::remove_cvref_t<decltype(Dec)>,
                          decode::detail::ScalarCodecImpl<std::nullptr_t>> &&
             IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Scan, Dec, Store>> {
    static constexpr auto kind = LocalKind::Null;
  };

  template <class Pipe>
    requires hosq::detail::TypedNumArrayPipelineInfo<Pipe>::value
  struct LocalValueTraits<Pipe> : hosq::detail::TypedNumArrayPipelineInfo<Pipe> {
    static constexpr auto kind = LocalKind::NumberArray;
  };

  template <class Step>
  struct ArrayPolicy : std::false_type {};

  template <auto Arr, auto Store>
    requires(ArrayPolicy<std::remove_cvref_t<decltype(Arr)>>::value &&
             IsSimpleStore<std::remove_cvref_t<decltype(Store)>>::value)
  struct LocalValueTraits<Pipeline<Arr, Store>> : ArrayPolicy<std::remove_cvref_t<decltype(Arr)>> {};

  template <class E>
  struct ArrayPolicy<decode::detail::SpanImpl<E>>
      : hosq::detail::TypedNumScalarPipeInfo<typename E::decoder_type> {
    static constexpr auto kind = LocalKind::NumberSpan;
  };

  template <class Value>
  static consteval auto is_local_value_pipeline() -> bool;

  template <bool Fresh = false, class Value, class Block = std::nullptr_t>
  static HOSQ_ALWAYS_INLINE auto try_decode_local_value(Value& value, const char*& p,
                                                        const char* end, bool can_nest,
                                                        ::hosq::detail::DocumentStorage* storage,
                                                        Block* block = nullptr) -> bool;

  template <class Item>
  static HOSQ_COLD_NOINLINE auto decode_projected_member_cold(Item& item, Reader& reader,
                                                              typename Reader::state_type& state,
                                                              const char* first) -> bool;

  struct ProjectionCursor {
    const char* p{};
    const char* end{};
    bool has_comma{};
    bool can_nest{};
    const char* key{};
    bool consumed{};
    // Non-null only while the local cursor is ahead of the reader.
    const char* last_val_start{};

    HOSQ_ALWAYS_INLINE auto record_local_value(const char* val_start, const char* val_end) -> void;

    HOSQ_ALWAYS_INLINE auto sync_state(Reader& reader, typename Reader::state_type& state) -> void;

    HOSQ_ALWAYS_INLINE auto finish_object(Reader& reader, typename Reader::state_type& state)
        -> bool;

    HOSQ_ALWAYS_INLINE auto reload_state(const typename Reader::state_type& state) -> void;
  };

  struct ProjectionNoCommit {
    HOSQ_ALWAYS_INLINE auto operator()(std::size_t) const noexcept -> void;
  };

  // Keep each ordered-prefix step and matched-key handler dependent only on
  // its own Entry type so wide schemas do not embed the full Entries... pack
  // inside every handler's mangled type or debug info.
  template <std::size_t Idx, class Item>
  static HOSQ_ALWAYS_INLINE auto decode_ordered_prefix_item(Item& item, Reader& reader,
                                                            typename Reader::state_type& state,
                                                            ProjectionCursor& cur) -> bool;

  template <class Item>
  static HOSQ_ALWAYS_INLINE auto make_projection_handler(Item& item, Reader& reader,
                                                         typename Reader::state_type& state,
                                                         ProjectionCursor& cur) {
    using Entry = std::remove_cvref_t<Item>;
    constexpr auto Key = Entry::key_literal;
    return meta::make_handler<Key>([&item, &reader, &state, &cur]() HOSQ_ALWAYS_INLINE_ATTR -> void {
      using Value = typename Entry::value_type;
      using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
      if constexpr (std::is_void_v<decltype(::hosq::detail::EntryAccess::value_elem(item).decode(
                        std::declval<Ctx&>()))> &&
                    is_local_value_pipeline<Value>()) {
        const char* vp = cur.key + Entry::key_literal.size() + 1;
        bool ready = false;
        if constexpr (Mode == json::WhitespaceMode::Compact) {
          if (cur.end - vp >= 2 && *vp == ':' && !Reader::is_ws(vp[1])) [[likely]] {
            ++vp;
            ready = true;
          }
        }
        if (!ready) {
          if (Reader::skip_whitespace(vp, cur.end) && *vp == ':') {
            ++vp;
            ready = Reader::skip_whitespace(vp, cur.end);
          }
        }
        const char* const val_start = vp;
        if (ready && try_decode_local_value(::hosq::detail::EntryAccess::value_elem(item), vp,
                                            cur.end, cur.can_nest, state.document_storage))
            [[likely]] {
          cur.record_local_value(val_start, vp);
          cur.consumed = true;
          return;
        }
        cur.sync_state(reader, state);
        cur.consumed = decode_projected_member_cold(item, reader, state, cur.key);
        cur.reload_state(state);
        return;
      }
      cur.sync_state(reader, state);
      cur.consumed = decode_projected_member<true>(item, reader, state, cur.key);
      cur.reload_state(state);
    });
  }

  static HOSQ_ALWAYS_INLINE auto next_projection_key(const ProjectionCursor& cur) -> const char*;

  template <bool SkipUnknown = true, class... Entries>
  auto decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader,
                                 typename Reader::state_type& state,
                                 ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool;

  template <class... Entries, class Fallback>
  static HOSQ_COLD_NOINLINE auto resume_ordered_entries_cold(std::tuple<Entries&...>& entries,
                                                             std::size_t done, Fallback& fallback)
      -> void;

  template <class... Entries, class Fallback>
    requires((hosq::detail::ConstKeyEntryT<std::remove_cvref_t<Entries>> && ...) &&
             (json::detail::plain_member_key(std::remove_cvref_t<Entries>::key_literal.view()) &&
              ...))
  HOSQ_ALWAYS_INLINE auto decode_ordered_entries(std::tuple<Entries&...>& entries, Reader& reader,
                                                 typename Reader::state_type& state,
                                                 Fallback fallback) const -> bool;

  template <bool CheckDuplication = false>
  static auto try_decode_dom(std::string_view in, ::hosq::detail::DomData& data) -> bool;

  template <class T>
  auto try_decode_document(Reader&, typename Reader::state_type&, std::string_view in, T& out) const
      -> bool;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>
    : json::detail::SemanticScalarCodec {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ScalarInput<Reader>;
  using json::detail::SemanticScalarCodec::operator();

  template <class E, class Result>
  static HOSQ_ALWAYS_INLINE auto try_read_typed_array(Reader&, typename Reader::state_type& st,
                                                      Result& out) -> bool;

  template <class K, class V, class Result>
  static HOSQ_ALWAYS_INLINE auto try_read_typed_mapping(Reader&, typename Reader::state_type& st,
                                                        Result& out) -> bool;

  template <class T, bool Floating, StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto decode_typed_number(json::detail::MemberInput<Reader, Key, true> input,
                                              const Context& ctx, T& out) const -> bool;

  template <class T, bool Floating, class Context>
  HOSQ_ALWAYS_INLINE auto decode_typed_number(const input_type&, const Context& ctx, T& out) const
      -> bool;

  using json::detail::SemanticScalarCodec::decode_typed_number;

  template <StringLiteral Key, class Context, class T>
  HOSQ_COLD_NOINLINE auto decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input,
                                                 const Context& ctx, T& output) const -> bool;

  template <StringLiteral Key, class Context, class T>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key, true> input,
                                     const Context& ctx, T& output) const -> bool;

  template <class Context, class T>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&, const Context& ctx, T& output) const -> bool;

  template <class Context>
  auto operator()(const ScalarView& view, const Context& ctx, SemanticNumber& output) const -> bool;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct DecodeStringSource<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>
    : json::detail::StringSourceCodec {
  using Reader = json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>;
  using input_type = json::detail::ScalarInput<Reader>;
  using json::detail::StringSourceCodec::operator();

  template <StringLiteral Key, class Context>
  HOSQ_COLD_NOINLINE auto decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input,
                                                 const Context& ctx, std::string_view& output) const
      -> bool;

  template <StringLiteral Key, class Context>
  HOSQ_ALWAYS_INLINE auto operator()(json::detail::MemberInput<Reader, Key, true> input,
                                     const Context& ctx, std::string_view& output) const -> bool;

  template <class Context>
  HOSQ_ALWAYS_INLINE auto operator()(const input_type&, const Context& ctx,
                                     std::string_view& output) const -> bool;
};

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
struct UnescapeString<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
                      Format::json> : json::detail::UnescapeStringCodec {};

}  // namespace hosq::ext

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::json::detail {

// EntryInput only constructs this tag after proving the scalar member prefix.
// The key and scan phase are compile-time facts; there is no runtime payload.
template <class Reader, StringLiteral Key, bool Scanned>
struct MemberInput {
 private:
  constexpr MemberInput() = default;
  friend struct hosq::ext::EntryInput<Reader>;
  friend struct hosq::ext::ScanScalar<Reader>;

 public:
  template <class Context>
  [[nodiscard]] HOSQ_ALWAYS_INLINE auto state(Context& ctx) const -> typename Reader::state_type& {
    // Only EntryInput and ScanScalar can create this pending-member tag. Its
    // internal caller contract pairs it with the mutable state owned by
    // EntryInput, even when const tail dispatch presents a const context view.
    return const_cast<typename Reader::state_type&>(ctx.reader_state());
  }
  template <class Context>
  auto materialize(Context& ctx) const -> hosq::ScalarView;
};

template <class Reader>
struct ScalarInput {
  template <class Context>
  static auto materialize(Context& ctx) -> hosq::ScalarView;
};

template <class Reader>
struct ArrayInput {
  template <class Context>
  static auto materialize(Context& ctx) -> hosq::ArrayView;
};

// ── Shared JSON wire scans ───────────────────────────────────────────────────

// Bit 0: JSON whitespace. Bit 1: an unquoted scalar terminator.
// Preserve the existing structural-skip contract, including control bytes.
inline constexpr auto fast_byte_classes = []() -> auto {
  std::array<unsigned char, 256> flags{};
  flags[9] = flags[10] = flags[13] = flags[32] = 1;
  for (int i = 0; i <= 32; ++i) flags[i] |= 2;
  for (int i : {44, 125, 93, 58}) flags[i] |= 2;
  return flags;
}();

HOSQ_ALWAYS_INLINE constexpr auto scalar_terminator(char c) noexcept -> bool {
  return (fast_byte_classes[static_cast<unsigned char>(c)] & 2) != 0;
}

template <InputPadding Padding>
HOSQ_ALWAYS_INLINE auto literal_end(const char* p, const char* end) noexcept -> const char* {
  while ((Padding != InputPadding::none || p < end) && !scalar_terminator(*p)) ++p;
  return p;
}

// Return the end of the literal, leaving any closing quote to the caller.
HOSQ_ALWAYS_INLINE auto boolean_end(const char* first, const char* end, bool quoted = false) noexcept
    -> const char* {
  const auto available = end - first;
  const char* stop{};
  if (available >= 4 && std::memcmp(first, "true", 4) == 0)
    stop = first + 4;
  else if (available >= 5 && std::memcmp(first, "false", 5) == 0)
    stop = first + 5;
  else
    return nullptr;
  const bool complete =
      quoted ? stop < end && *stop == '"' : stop == end || scalar_terminator(*stop);
  return complete ? stop : nullptr;
}

// Match the quoted key and colon in one comparison. An ordered reader
// can include the preceding comma or opening brace when it is known.
template <StringLiteral Key, char Delimiter = ','>
inline constexpr auto member_prefix = []() -> auto {
  std::array<char, Key.size() + 4> bytes{};
  bytes[0] = Delimiter;
  bytes[1] = '"';
  std::copy_n(Key.data(), Key.size(), bytes.data() + 2);
  bytes[Key.size() + 2] = '"';
  bytes.back() = ':';
  return bytes;
}();

HOSQ_ALWAYS_INLINE auto looks_pretty(const char* p, const char* end) noexcept -> bool {
  return end - p >= 2 && (fast_byte_classes[static_cast<unsigned char>(p[0])] & 1) &&
         (fast_byte_classes[static_cast<unsigned char>(p[1])] & 1);
}

inline constexpr std::array<double, 23> kPow10 = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
};

inline constexpr std::array<std::uint64_t, 9> kPow10U64 = {
    1ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL, 10000000ULL, 100000000ULL,
};

// The first high bit marks the first non-digit byte in little-endian order.
// Carries and borrows can affect later lanes only after a mismatch.
HOSQ_ALWAYS_INLINE auto non_digit_mask(std::uint64_t word) noexcept -> std::uint64_t {
  constexpr auto lanes = std::uint64_t{0x0101010101010101ULL};
  return ((word - lanes * '0') | (word + lanes * 0x46)) & (lanes * 0x80);
}

// Right-align 1..8 validated digits and reduce adjacent pairs in parallel.
HOSQ_ALWAYS_INLINE auto swar_digits(std::uint64_t word, unsigned n) noexcept -> std::uint64_t {
  constexpr auto lanes = std::uint64_t{0x0101010101010101ULL};
  const auto right_aligned = (word & (lanes * 15)) << ((8 - n) * 8);
  const auto pairs = (right_aligned * 10 + (right_aligned >> 8)) & 0x00ff00ff00ff00ffULL;
  const auto quads = (pairs * 100 + (pairs >> 16)) & 0x0000ffff0000ffffULL;
  return (quads & 0xffff) * 10000 + (quads >> 32);
}

#if defined(__aarch64__) && defined(__AARCH64EL__)
HOSQ_ALWAYS_INLINE auto special_mask_8(const char* pos) noexcept -> std::uint64_t {
  std::uint64_t word{};
  std::memcpy(&word, pos, sizeof(word));
  constexpr std::uint64_t ones = 0x0101010101010101ULL;
  // For printable ASCII, both range checks keep the high bit clear.
  // A carry or borrow can affect later bytes only after a match, so
  // the first flagged byte in little-endian order is exact.
  const auto outside = (word - 0x20 * ones) | (word + ones);
  const auto quote = (word ^ ('"' * ones)) - ones;
  const auto backslash = (word ^ ('\\' * ones)) - ones;
  return (outside | quote | backslash) & (0x80 * ones);
}
#endif

HOSQ_ALWAYS_INLINE auto find_special_16(const char* s) noexcept -> std::size_t {
#if defined(__aarch64__) && defined(__AARCH64EL__)
  // The caller supplies 16 readable bytes, either from the input or padding.
  const auto first = special_mask_8(s);
  if (first != 0) return static_cast<std::size_t>(std::countr_zero(first)) / 8;
  return 8 + static_cast<std::size_t>(std::countr_zero(special_mask_8(s + 8))) / 8;
#else
  namespace codec = ::hosq::detail::string_codec;
  const auto flags = codec::scan_plain_block(s);
  return std::min<std::size_t>(16, codec::first_special_byte(flags));
#endif
}

// Read up to eight fractional digits with a single load. The caller
// supplies eight readable bytes and room for eight more significant digits.
HOSQ_ALWAYS_INLINE auto append_fraction(const char* ptr, std::uint64_t& sig) -> std::size_t {
  if constexpr (std::endian::native != std::endian::little) return 0;
  std::uint64_t word{};
  std::memcpy(&word, ptr, sizeof(word));
  const auto non_digits = non_digit_mask(word);
  // For a short fraction the scalar loop is cheaper than the reduction.
  if ((non_digits & 0x80808080u) != 0) return 0;
  const auto count = static_cast<unsigned>(std::countr_zero(non_digits)) / 8;
  sig = sig * kPow10U64[count] + swar_digits(word, count);
  return count;
}

// Each byte must be in ['0', '9']. Combine adjacent digits in parallel.
HOSQ_ALWAYS_INLINE auto read_four_digits(std::uint32_t bytes, std::uint32_t& value) -> bool {
  if ((((bytes + 0x46464646u) | (bytes - 0x30303030u)) & 0x80808080u) != 0) return false;
  const auto digits = bytes & 0x0f0f0f0fu;
  const auto pairs = (digits * 10 + (digits >> 8)) & 0x00ff00ffu;
  value = (pairs & 255) * 100 + (pairs >> 16);
  return true;
}

#if HOSQ_USE_FAST_FLOAT
// Both operands are exact in binary64 through 10^22 (5^22 fits in
// 53 bits). The caller has checked round-to-nearest.
HOSQ_ALWAYS_INLINE auto convert_fraction(std::uint64_t sig, std::size_t places, bool negative,
                                         double& value) noexcept -> bool {
  if (places < kPow10.size() && sig <= (std::uint64_t{1} << std::numeric_limits<double>::digits)) {
    const double magnitude = static_cast<double>(sig) / kPow10[places];
    value = negative ? -magnitude : magnitude;
    return true;
  }
  const auto rounded = fast_float::compute_float<fast_float::binary_format<double>>(
      -static_cast<std::ptrdiff_t>(places), sig);
  if (rounded.power2 < 0) return false;
  fast_float::to_float(negative, rounded, value);
  return true;
}

// The first eight fractional digits are already validated. Accumulate at
// most 19 decimal digits, so the significand fits in uint64_t. Exponents,
// longer inputs and ambiguous rounding go through the full parser.
template <bool Bounded>
HOSQ_ALWAYS_INLINE auto long_fraction(const char*& p, const char* end, bool negative,
                                      std::uint64_t integer, std::uint64_t block,
                                      double& value) noexcept -> bool {
  const auto peek = [end](const char* q) -> char { return Bounded && q == end ? 0 : *q; };
  // Largest prefix to which any suffix of the given width can be appended.
  static constexpr auto max_prefix = []() -> auto {
    std::array<std::uint64_t, 9> limits{};
    for (unsigned i = 1; i < limits.size(); ++i) {
      const auto scale = kPow10U64[i];
      limits[i] = (std::numeric_limits<std::uint64_t>::max() - (scale - 1)) / scale;
    }
    return limits;
  }();
  constexpr auto group_limit = max_prefix[8];
  if (integer > group_limit) return false;
  std::uint64_t sig = integer * 100000000ULL + fast_float::parse_eight_digits_unrolled(block);
  const char* const first = p;
  p += 8;
  if constexpr (std::endian::native == std::endian::little) {
    if (!Bounded || end - p >= 8) {
      std::uint64_t word2{};
      std::memcpy(&word2, p, sizeof(word2));
      const auto stop2 = non_digit_mask(word2);
      if (stop2 == 0) {
        if (sig > group_limit) return false;
        sig = sig * 100000000ULL + fast_float::parse_eight_digits_unrolled(word2);
        p += 8;
      } else {
        const auto n2 = static_cast<unsigned>(std::countr_zero(stop2)) / 8;
        if (n2 > 0) {
          if (sig > max_prefix[n2]) return false;
          sig = sig * kPow10U64[n2] + swar_digits(word2, n2);
          p += n2;
        }
        if (*p == 'e' || *p == 'E') return false;
        return convert_fraction(sig, 8 + n2, negative, value);
      }
    }
  } else if (sig <= group_limit && (!Bounded || end - p >= 8)) {
    const auto tail = fast_float::read8_to_u64(p);
    if (fast_float::is_made_of_eight_digits_fast(tail)) {
      sig = sig * 100000000ULL + fast_float::parse_eight_digits_unrolled(tail);
      p += 8;
    }
  }
  while (static_cast<unsigned char>(peek(p)) - '0' <= 9u) {
    if (sig >= 1000000000000000000ULL) return false;
    sig = sig * 10 + static_cast<unsigned>(*p - '0');
    ++p;
  }
  if (peek(p) == 'e' || peek(p) == 'E') return false;
  return convert_fraction(sig, static_cast<std::size_t>(p - first), negative, value);
}
#endif

// Decode compact decimals as integer millionths. Both division operands are
// exactly representable in binary64. The caller has checked round-to-nearest.
// The caller supplies 12 readable bytes. No cursor change on a miss.
template <class Char>
HOSQ_ALWAYS_INLINE auto short_decimal(Char*& cursor, double& result, std::uint32_t& millionths,
                                      char close) noexcept -> bool {
  if constexpr (std::endian::native != std::endian::little) return false;
  Char* p = cursor;
  const bool negative = *p == '-';
  p += negative;
  unsigned whole = static_cast<unsigned char>(*p++) - '0';
  if (whole > 9) return false;
  if (*p != '.') {
    if (whole == 0) return false;
    for (unsigned places = 1; places < 3 && *p != '.'; ++places) {
      const unsigned digit = static_cast<unsigned char>(*p++) - '0';
      if (digit > 9) return false;
      whole = whole * 10 + digit;
    }
    if (*p != '.') return false;
  }
  ++p;
  std::uint32_t bytes{};
  std::memcpy(&bytes, p, sizeof(bytes));
  std::uint32_t fraction{};
  if (read_four_digits(bytes, fraction)) {
    p += 4;
    const unsigned fifth = static_cast<unsigned char>(p[0]) - '0';
    const unsigned sixth = static_cast<unsigned char>(p[1]) - '0';
    fraction *= 100;
    if (fifth < 10) {
      fraction += fifth * 10;
      ++p;
      if (sixth < 10) {
        fraction += sixth;
        ++p;
      }
    }
  } else {
    for (unsigned scale = 100000; scale >= 1000; scale /= 10) {
      const unsigned digit = static_cast<unsigned char>(*p) - '0';
      if (digit > 9) {
        if (scale == 100000) return false;
        break;
      }
      fraction += digit * scale;
      ++p;
    }
  }
  if (*p != ',' && *p != close) return false;
  millionths = whole * 1000000 + fraction;
  const double value = static_cast<double>(millionths) / 1000000.0;
  result = negative ? -value : value;
  cursor = p;
  return true;
}

template <class Reader, StringLiteral Key, bool Scanned>
template <class Context>
[[nodiscard]] HOSQ_ALWAYS_INLINE auto MemberInput<Reader, Key, Scanned>::materialize(
    Context& ctx) const -> hosq::ScalarView {
  ctx.reader().materialize_scalar_member(this->state(ctx));
  return ext::ScanScalar<Reader>::resolved(ctx);
}

template <class Reader>
template <class Context>
HOSQ_ALWAYS_INLINE auto ScalarInput<Reader>::materialize(Context& ctx) -> hosq::ScalarView {
  return ext::ScanScalar<Reader>::resolved(ctx);
}

template <class Reader>
template <class Context>
HOSQ_ALWAYS_INLINE auto ArrayInput<Reader>::materialize(Context& ctx) -> hosq::ArrayView {
  return ext::ScanArray<Reader>::resolved(ctx);
}

constexpr auto plain_member_key(std::string_view key) -> bool {
  for (unsigned char c : key)
    if (c < 0x20 || c >= 0x80 || c == '"' || c == '\\') return false;
  return true;
}

}  // namespace hosq::json::detail

// ── Token reader ─────────────────────────────────────────────────────────────

namespace hosq::json {

template <std::size_t MaxDepth, FrameStorage StorageMode>
inline auto JsonFastReaderState<MaxDepth, StorageMode>::checkpoint() const noexcept
    -> JsonFastReaderCheckpoint<MaxDepth, StorageMode> {
  JsonFastReaderCheckpoint<MaxDepth, StorageMode> saved{pos, ctx_size, expect};
  if constexpr (StorageMode == FrameStorage::fixed) {
    std::copy_n(ctx_stack.begin(), ctx_size, saved.snapshot.frames.begin());
    saved.snapshot.token = current;
  }
  return saved;
}

template <std::size_t MaxDepth, FrameStorage StorageMode>
inline auto JsonFastReaderState<MaxDepth, StorageMode>::rollback(
    const JsonFastReaderCheckpoint<MaxDepth, StorageMode>& cp) noexcept -> void {
  pos = cp.pos;
  ctx_size = cp.ctx_size;
  expect = cp.expect;
  if constexpr (StorageMode == FrameStorage::fixed) {
    std::copy_n(cp.snapshot.frames.begin(), ctx_size, ctx_stack.begin());
    current = cp.snapshot.token;
  }
  // Dynamic mode intentionally keeps cached token lengths across checkpoint
  // rollback.
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class Function>
  requires(Mode == WhitespaceMode::Auto)
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::with_reader(state_type& state,
                                                           Function&& function) const
    -> decltype(auto) {
  const char* p = state.begin;
  const char* end = state.end;
  while (p != end && is_ws(*p)) ++p;
  const bool pretty = p != end && (*p == '{' || *p == '[') && detail::looks_pretty(p + 1, end);
  if (pretty) {
    FastReader<MaxDepth, Padding, WhitespaceMode::Pretty, StorageMode, Jit, CheckUtf8> reader;
    return std::forward<Function>(function)(&reader);
  }
  FastReader<MaxDepth, Padding, WhitespaceMode::Compact, StorageMode, Jit, CheckUtf8> reader;
  return std::forward<Function>(function)(&reader);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::reset(
    state_type& st, input_type input) const noexcept -> void {
  st.begin = input.data();
  st.pos = input.data();
  st.end = input.data() + input.size();
  st.input_view = input;
  st.ctx_size = 0;
  st.expect = JsonFastExpect::value;
  st.last_error = hosq::detail::ErrorInfo::ok();
  st.error_flag = false;
  st.current = {
      .offset = 0,
      .length = 0,
      .type = TokenType::End,
      .context = static_cast<std::uint8_t>(JsonTokenContext::none),
  };
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::next_token_impl(state_type& st) const noexcept
    -> bool {
  if (st.error_flag) [[unlikely]]
    return false;
  Token tok{};
  if (!read_one(st, tok)) [[unlikely]] {
    return false;
  }
  st.current = tok;
  clear_success_error(st);
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <Expect E, JsonTokenContext Kind>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::next_token_impl(state_type& st) const noexcept
    -> bool {
  if (st.error_flag) [[unlikely]]
    return false;
  Token tok{};
  bool ok{};
  if constexpr (E == Expect::value) {
    ok = st.expect == JsonFastExpect::value ? read_value<Kind>(st, tok) : read_one(st, tok);
  } else if constexpr (E == Expect::member_value) {
    ok = st.expect == JsonFastExpect::colon_delimiter ? read_colon_then_value<Kind>(st, tok)
                                                      : read_one(st, tok);
  } else if constexpr (E == Expect::next_member_or_end) {
    if (st.expect == JsonFastExpect::key_or_end)
      ok = read_key(st, true, tok);
    else if (st.expect == JsonFastExpect::comma_delimiter)
      ok = read_comma_or_close<Kind>(st, tok);
    else
      ok = read_one(st, tok);
  } else if constexpr (E == Expect::next_element_or_end) {
    if (st.expect == JsonFastExpect::value_or_end)
      ok = read_value_or_array_end<Kind>(st, tok);
    else if (st.expect == JsonFastExpect::comma_delimiter)
      ok = read_comma_or_close<Kind>(st, tok);
    else
      ok = read_one(st, tok);
  } else {
    ok = st.expect == JsonFastExpect::comma_delimiter ? read_comma_or_close<Kind>(st, tok)
                                                      : read_one(st, tok);
  }
  if (!ok) [[unlikely]]
    return false;
  st.current = tok;
  clear_success_error(st);
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <ReadPosition Position>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::next_token_impl(state_type& st) const noexcept
    -> bool {
  if (st.error_flag) [[unlikely]]
    return false;
  Token tok{};
  bool ok{};
  if constexpr (Position == ReadPosition::value)
    ok = read_value(st, tok);
  else
    ok = read_colon_then_value(st, tok);
  if (!ok) [[unlikely]]
    return false;
  st.current = tok;
  clear_success_error(st);
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE void FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::clear_success_error(state_type& st) noexcept {
  const auto canonical = hosq::detail::ErrorInfo::ok();
  if (st.last_error.code == canonical.code) [[likely]] {
    return;
  }
  st.last_error = canonical;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <StringLiteral Key, int CommaHint>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::const_member_start(const state_type& st,
                                                                  const char** key_end) const
    -> const char* {
  if constexpr (!detail::plain_member_key(Key.view())) return nullptr;
  if (st.error_flag || !in_object(st)) return nullptr;
  const char* p = st.pos;
  bool comma{};
  if constexpr (CommaHint == 1) {
    if (st.expect != JsonFastExpect::comma_delimiter || st.current.length == unresolved_length)
      return nullptr;
    comma = true;
  } else if constexpr (CommaHint == 0) {
    if (st.expect != JsonFastExpect::key_or_end) return nullptr;
    comma = false;
  } else {
    comma = st.expect == JsonFastExpect::comma_delimiter;
    if (comma) {
      if (st.current.length == unresolved_length) return nullptr;
    } else if (st.expect != JsonFastExpect::key_or_end)
      return nullptr;
  }
  constexpr auto& punctuated = detail::member_prefix<Key>;
  if constexpr (Mode != WhitespaceMode::Pretty) {
    const auto prefix_size = punctuated.size() - (comma ? 0 : 1);
    if (std::size_t(st.end - p) >= prefix_size &&
        (comma ? std::memcmp(p, punctuated.data(), punctuated.size()) == 0
               : std::memcmp(p, punctuated.data() + 1, punctuated.size() - 1) == 0)) {
      p += prefix_size;
      if (key_end) *key_end = p - 1;
      if (!skip_whitespace(p, st.end)) return nullptr;
      return p;
    }
    if constexpr (Mode == WhitespaceMode::Compact && CommaHint == 1) {
      if (st.end - p >= 2 && p[0] == ',' && p[1] == '"' &&
          (Key.size() == 0 || (st.end - p >= 3 && p[2] != Key.value[0])))
        return nullptr;
    } else if constexpr (Mode == WhitespaceMode::Compact && CommaHint == 0) {
      if (st.end - p >= 2 && p[0] == '"' && (Key.size() == 0 || p[1] != Key.value[0]))
        return nullptr;
    }
  }
  if (comma) {
    if (!skip_whitespace(p, st.end) || *p != ',') return nullptr;
    ++p;
  }
  if (!skip_whitespace(p, st.end)) return nullptr;
  constexpr auto quoted_size = Key.size() + 2;
  if (std::size_t(st.end - p) < quoted_size ||
      std::memcmp(p, punctuated.data() + 1, quoted_size) != 0)
    return nullptr;
  p += quoted_size;
  if (key_end) *key_end = p;
  if (!skip_whitespace(p, st.end) || *p != ':') return nullptr;
  ++p;
  if (!skip_whitespace(p, st.end)) return nullptr;
  return p;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
consteval auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::builtin_member_skip() -> bool {
  if constexpr (requires {
                  typename ext::ScanScalar<FastReader>::member_skip_reader;
                  typename ext::DecodeSkipValue<FastReader>::member_skip_reader;
                }) {
    return std::same_as<typename ext::ScanScalar<FastReader>::member_skip_reader, FastReader> &&
           std::same_as<typename ext::DecodeSkipValue<FastReader>::member_skip_reader, FastReader>;
  }
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::select_projection_key(
    state_type& st, const char* first, std::size_t length) const -> void {
  st.current = make_tok(off(st, first), length, TokenType::Scalar, kStrCtx);
  st.pos = first + length + 1;
  st.expect = JsonFastExpect::colon_delimiter;
  clear_success_error(st);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <StringLiteral Key, int CommaHint>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_read_const_member(state_type& st) const -> bool {
  const char* p = const_member_start<Key, CommaHint>(st);
  if (!p) return false;
  const char c = *p;
  if (c == '{' || c == '[') {
    if (st.ctx_size == MaxDepth) return false;
    st.ctx_stack[st.ctx_size++] = c == '{' ? 1 : 0;
    st.pos = p + 1;
    st.current =
        make_tok(off(st, p), 1, c == '{' ? TokenType::ObjectBegin : TokenType::ArrayBegin, kNoneCtx);
    st.expect = c == '{' ? JsonFastExpect::key_or_end : JsonFastExpect::value_or_end;
  } else {
    if (c != '"' && !is_num_start(c) && c != 't' && c != 'f' && c != 'n') return false;
    const bool string = c == '"';
    st.pos = p + (string ? 1 : 0);
    st.current = lazy_scalar(off(st, st.pos), string ? kStrCtx : kLitCtx);
    st.expect = JsonFastExpect::comma_delimiter;
  }
  clear_success_error(st);
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <StringLiteral Key, bool Projected, int CommaHint>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::begin_const_scalar_member(state_type& st) const
    -> bool {
  const char* key_end{};
  const char* p = const_member_start<Key, CommaHint>(st, Projected ? &key_end : nullptr);
  if (!p || (*p != '"' && !is_num_start(*p) && *p != 't' && *p != 'f' && *p != 'n')) return false;
  if constexpr (Projected) {
    // Match the key state exposed to the ordinary matched-member pipeline.
    select_projection_key(st, key_end - 1 - Key.size(), Key.size());
  }
  st.pos = p;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::begin_projection_scalar_member(state_type& st,
                                                                              const char* p) const
    -> bool {
  if constexpr (Mode == WhitespaceMode::Compact) {
    if (st.end - p >= 2 && *p == ':') {
      const char c = p[1];
      if (c == '"' || is_num_start(c) || c == 't' || c == 'f' || c == 'n') {
        st.pos = p + 1;
        return true;
      }
    }
  }
  if (!skip_whitespace(p, st.end) || *p != ':') return false;
  ++p;
  if (!skip_whitespace(p, st.end)) return false;
  if (*p != '"' && !is_num_start(*p) && *p != 't' && *p != 'f' && *p != 'n') return false;
  st.pos = p;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::begin_projection_container_member(state_type& st,
                                                                                 const char* p) const
    -> bool {
  if constexpr (Mode == WhitespaceMode::Compact) {
    if (st.end - p >= 2 && *p == ':') {
      const char c = p[1];
      if (c == '{' || c == '[') {
        if (st.ctx_size == MaxDepth) return false;
        st.ctx_stack[st.ctx_size++] = c == '{' ? 1 : 0;
        st.pos = p + 2;
        st.current = make_tok(off(st, p + 1), 1,
                              c == '{' ? TokenType::ObjectBegin : TokenType::ArrayBegin, kNoneCtx);
        st.expect = c == '{' ? JsonFastExpect::key_or_end : JsonFastExpect::value_or_end;
        return true;
      }
    }
  }
  if (!skip_whitespace(p, st.end) || *p != ':') return false;
  ++p;
  if (!skip_whitespace(p, st.end)) return false;
  const char c = *p;
  if (c == '{' || c == '[') {
    if (st.ctx_size == MaxDepth) return false;
    st.ctx_stack[st.ctx_size++] = c == '{' ? 1 : 0;
    st.pos = p + 1;
    st.current =
        make_tok(off(st, p), 1, c == '{' ? TokenType::ObjectBegin : TokenType::ArrayBegin, kNoneCtx);
    st.expect = c == '{' ? JsonFastExpect::key_or_end : JsonFastExpect::value_or_end;
    return true;
  }
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE void FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::materialize_scalar_member(state_type& st) const {
  const bool string = *st.pos == '"';
  st.pos += string ? 1 : 0;
  st.current = lazy_scalar(off(st, st.pos), string ? kStrCtx : kLitCtx);
  st.expect = JsonFastExpect::comma_delimiter;
  clear_success_error(st);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::try_read_member_string_view(
    state_type& st, std::string_view& value) const -> bool {
  const char* p = st.pos;

  const char c = *p;

  const bool string = c == '"';
  const char* const first = p + (string ? 1 : 0);
  if (string) {
    p = string_end(first, st.end);
    if (p == st.end) return false;
  } else {
    p = json::detail::literal_end<Padding>(first, st.end);
  }

  const auto length = static_cast<std::size_t>(p - first);
  const auto parsed = std::string_view(first, length);
  st.current = make_tok(off(st, first), length, TokenType::Scalar, string ? kStrCtx : kLitCtx);
  st.pos = p + (string ? 1 : 0);
  st.expect = JsonFastExpect::comma_delimiter;
  clear_success_error(st);
  value = parsed;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_read_member_boolean(state_type& st,
                                                                       bool& value) const -> bool {
  const char* p = st.pos;

  const bool string = *p == '"';
  const char* const first = p + (string ? 1 : 0);
  p = detail::boolean_end(first, st.end, string);
  if (!p) return false;
  st.current = make_tok(off(st, first), static_cast<std::size_t>(p - first), TokenType::Scalar,
                        string ? kStrCtx : kLitCtx);
  st.pos = p + (string ? 1 : 0);
  st.expect = JsonFastExpect::comma_delimiter;
  clear_success_error(st);
  value = *first == 't';
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_read_member_number(state_type& st, T& value) const
    -> bool {
  const char* p = st.pos;
  const bool string = *p == '"';
  const char* first = p + (string ? 1 : 0);
  T parsed{};
  const auto result = parse_number(first, st.end, parsed);
  if (result.ec != std::errc{}) return false;
  p = result.ptr;
  const bool complete =
      string ? p < st.end && *p == '"' : p == st.end || detail::scalar_terminator(*p);
  if (!complete) return false;
  st.current = make_tok(off(st, first), static_cast<std::size_t>(p - first), TokenType::Scalar,
                        string ? kStrCtx : kLitCtx);
  st.pos = p + (string ? 1 : 0);
  st.expect = JsonFastExpect::comma_delimiter;
  clear_success_error(st);
  value = parsed;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T, std::size_t N>
  requires decode::detail::Number<T>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_read_number_array(state_type& st,
                                                                     std::array<T, N>& value) const
    -> bool {
  if (st.error_flag || st.expect != JsonFastExpect::value_or_end || st.ctx_size == 0 ||
      st.ctx_stack[st.ctx_size - 1] != 0 || st.current.type != TokenType::ArrayBegin) {
    return false;
  }

  const char* p = st.pos;
  std::array<T, N> parsed{};

  for (std::size_t index = 0; index < N; ++index) {
    if (!skip_whitespace(p, st.end)) return false;

    const bool string = *p == '"';
    if constexpr (!std::integral<T>) {
      if (!string && !is_num_start(*p)) return false;
    }
    const char* first = p + (string ? 1 : 0);
    const auto result = parse_number(first, st.end, parsed[index]);
    if (result.ec != std::errc{}) return false;

    p = result.ptr;
    if (string) {
      if (p == st.end || *p != '"') return false;
      ++p;
    }

    if (!skip_whitespace(p, st.end)) return false;
    if (index + 1 < N) {
      if (*p != ',') return false;
      ++p;
    }
  }

  if constexpr (N == 0) {
    if (!skip_whitespace(p, st.end)) return false;
  }
  if (*p != ']') return false;

  value = parsed;
  st.current = make_tok(off(st, p), 1, TokenType::ArrayEnd, kNoneCtx);
  st.pos = p + 1;
  pop_ctx(st);
  st.expect = JsonFastExpect::comma_delimiter;
  clear_success_error(st);
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class Handlers, class ScanKey, bool DeferredKey>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::match_schema_key(
    state_type& st, Handlers& handlers, ScanKey& scan_key, std::bool_constant<DeferredKey>) const
    -> bool {
  using Metadata = typename meta::detail::HandlerKeys<Handlers>::type;
  constexpr bool plain_keys =
      std::all_of(Metadata::keys.begin(), Metadata::keys.end(), detail::plain_member_key);
  if constexpr (plain_keys) {
    auto& tok = st.current;
    if (!st.error_flag && tok.type == TokenType::Scalar && tok.context == kStrCtx &&
        tok.length == unresolved_length) {
      for (;;) {
        const char* first = st.begin + tok.offset;
        auto commit = [&](std::size_t length) -> auto {
          tok.length = length;
          st.pos = first + length + 1;
        };
        if (meta::match_terminated<'"'>(std::string_view(first, st.end - first), handlers, commit))
          return true;
        const char* end = plain_key_end(first, st.end);
        if (end == st.end || *end != '"') break;
        if constexpr (DeferredKey) {
          // Only the standard skip pair permits bypassing its callbacks.
          // Continue at the next key; a final member or uncertain prefix
          // stays on the ordinary path, including its exact error handling.
          if constexpr (builtin_member_skip()) {
            if (try_skip_scalar_member(st, end + 1)) continue;
          }
        } else {
          (void)scan_key();
        }
        return false;
      }
    }
  }
  const std::string_view raw = scan_key();
  if (raw.find('\\') == std::string_view::npos) {
    return meta::match(raw, handlers);
  }
  if constexpr (StorageMode == FrameStorage::fixed) {
    // A key larger than every schema key cannot match. Still finish
    // validating its escapes, without retaining overflow bytes.
    constexpr auto capacity = []() -> auto {
      std::size_t longest = 1;
      for (auto key : Metadata::keys) longest = std::max(longest, key.size());
      return longest;
    }();

    struct Scratch {
      std::array<char, capacity> bytes{};
      std::size_t size = 0;
      bool overflow = false;

      void append(const char* data, std::size_t n) {
        if (overflow || n > capacity - size) {
          overflow = true;
          return;
        }
        std::memcpy(bytes.data() + size, data, n);
        size += n;
      }
    } unescaped;

    if (!::hosq::detail::string_codec::read_escaped_string<false, CheckUtf8>(
            raw.data(), raw.data(), raw.data() + raw.size(), unescaped)) {
      report_error(st, {ErrorCode::invalid_escape, st.current.offset, "invalid JSON member name"});
      return false;
    }
    return !unescaped.overflow &&
           meta::match(std::string_view(unescaped.bytes.data(), unescaped.size), handlers);
  } else {
    std::string unescaped;
    if (!::hosq::detail::string_codec::unescape_json_string<CheckUtf8>(raw, unescaped)) {
      report_error(st, {ErrorCode::invalid_escape, st.current.offset, "invalid JSON member name"});
      return false;
    }
    return meta::match(unescaped, handlers);
  }
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::is_round_to_nearest() noexcept
    -> bool {
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  std::uint64_t fpcr = 0;
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
  // ARMv8 FPCR.RMode [23:22]: 00 = RN (FE_TONEAREST).
  return (fpcr & (std::uint64_t{3} << 22)) == 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  unsigned int mxcsr = 0;
  asm volatile("stmxcsr %0" : "=m"(mxcsr));
  // x86 MXCSR.RC [14:13]: 00 = FE_TONEAREST.
  return (mxcsr & 0x6000u) == 0;
#elif defined(FE_TONEAREST)
  return std::fegetround() == FE_TONEAREST;
#else
  return false;
#endif
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::try_parse_short_decimal(
    const char* first, const char* end, double& out, const char*& parsed_end) noexcept -> bool {
  if (first >= end) return false;
  const char* p = first;
  const bool negative = *p == '-';
  if (negative) {
    ++p;
    if (p >= end) return false;
  }
  std::uint64_t mantissa = 0;
  int digits = 0;
  if (*p == '0') {
    ++p;
    if (p < end && static_cast<unsigned char>(*p - '0') <= 9) return false;
  } else {
    const unsigned d0 = static_cast<unsigned char>(*p) - '0';
    if (d0 > 9) return false;
    mantissa = d0;
    digits = 1;
    ++p;
    while (p < end) {
      const unsigned d = static_cast<unsigned char>(*p) - '0';
      if (d > 9) break;
      if (++digits > 15) return false;
      mantissa = mantissa * 10 + d;
      ++p;
    }
  }
  if (p >= end || *p != '.') return false;
  ++p;
  const char* const frac_start = p;
  while (p < end) {
    const unsigned d = static_cast<unsigned char>(*p) - '0';
    if (d > 9) break;
    if (mantissa != 0 || d != 0) {
      if (++digits > 15) return false;
    }
    mantissa = mantissa * 10 + d;
    ++p;
  }
  const auto frac_digits = static_cast<std::size_t>(p - frac_start);
  if (frac_digits == 0 || frac_digits > 15) return false;
  if (p < end && (*p == 'e' || *p == 'E')) return false;
  if (!is_round_to_nearest()) [[unlikely]]
    return false;
  const double value = static_cast<double>(mantissa) / json::detail::kPow10[frac_digits];
  out = negative ? -value : value;
  parsed_end = p;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::parse_number(const char* first, const char* end,
                                                            T& out) -> std::from_chars_result {
  if constexpr (std::integral<T> && sizeof(T) <= sizeof(uint64_t)) {
    const char* p = first;
    bool negative = false;
    if constexpr (std::is_signed_v<T>) {
      if (p != end && *p == '-') {
        negative = true;
        ++p;
      }
    }
    const char* digits = p;
    const uint64_t limit = uint64_t(std::numeric_limits<T>::max()) + static_cast<uint64_t>(negative);
    uint64_t number = 0;
#if HOSQ_USE_FAST_FLOAT && defined(FASTFLOAT_HOSQ_SWAR_PREFIX)
    // Keep whole blocks within the guaranteed range. The scalar tail
    // below checks the last possible digit without rescanning the prefix.
    if constexpr (sizeof(T) >= 4) {
      constexpr auto width = std::numeric_limits<T>::digits10 / 8 * 8;
      const auto block_end = end - p > width ? p + width : end;
      fast_float::loop_parse_if_eight_digits(p, block_end, number);
    }
#else
    if constexpr (sizeof(T) >= 4 && std::endian::native == std::endian::little) {
      // Every group within digits10 fits without an overflow check.
      for (int group_index = 0; group_index < std::numeric_limits<T>::digits10 / 8; ++group_index) {
        if (padding_bytes < 8 && end - p < 8) break;
        uint64_t bytes{};
        std::memcpy(&bytes, p, 8);
        if (detail::non_digit_mask(bytes)) break;
        number = number * 100000000ULL + detail::swar_digits(bytes, 8);
        p += 8;
      }
    }
#endif
    constexpr std::ptrdiff_t safe_digits = std::numeric_limits<T>::digits10;
    // One more digit can still fit. Leave longer runs (including leading
    // zeroes) to the backend without scanning them twice.
    const char* stop =
        digits + (end - digits < (safe_digits + 1) ? end - digits : (safe_digits + 1));
    uint64_t prefix = number;
    while (p != stop) {
      const auto digit = static_cast<unsigned>(static_cast<unsigned char>(*p)) - '0';
      if (digit > 9) break;
      prefix = number;
      number = number * 10 + digit;
      ++p;
    }
    const auto count = p - digits;
    // At the first possibly overflowing length the prefix still fits.
    if (count == 0 ||
        (count > safe_digits &&
         ((p != end && static_cast<unsigned>(static_cast<unsigned char>(*p)) - '0' <= 9) ||
          prefix > limit / 10 ||
          (prefix == limit / 10 && static_cast<unsigned>(p[-1] - '0') > limit % 10))))
      return hosq::detail::number_from_chars<T, true>(first, end, out);
    if constexpr (std::is_signed_v<T>) {
      if (negative && number != 0)
        out = T(-static_cast<T>(number - 1) - 1);
      else
        out = static_cast<T>(number);
    } else {
      out = static_cast<T>(number);
    }
    return {.ptr = p, .ec = std::errc{}};
  } else {
#if !HOSQ_USE_FAST_FLOAT || !defined(FASTFLOAT_HOSQ_SWAR_PREFIX)
    // With the SWAR backend a preliminary scan can double the work.
    if constexpr (std::same_as<T, double>) {
      const char* parsed_end = nullptr;
      if (try_parse_short_decimal(first, end, out, parsed_end)) [[likely]] {
        return {.ptr = parsed_end, .ec = std::errc{}};
      }
    }
#endif
    return hosq::detail::number_from_chars<T, true>(first, end, out);
  }
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_read_binary64(const char* first, const char* end,
                                                                 double& out,
                                                                 const char*& parsed_end) -> bool {
  double value{};
  const auto result = json::detail::binary64_prefix(first, end, value);
  if (result.ec != std::errc{} ||
      (result.ptr != end && !json::detail::scalar_terminator(*result.ptr)))
    return false;
  out = value;
  parsed_end = result.ptr;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T, bool Floating>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::try_parse_typed_number(
    const char* first, const char* end, T& out, const char*& parsed_end) -> bool {
  if constexpr (!Floating) {
    if (first >= end) return false;
    const bool negative = *first == '-';
    if constexpr (std::unsigned_integral<T>) {
      if (negative) return false;
    }
    const char* digits = first + negative;
    if (digits >= end) return false;
    if (*digits == '0') {
      if (digits + 1 < end && !json::detail::scalar_terminator(digits[1])) return false;
      out = 0;
      parsed_end = digits + 1;
      return true;
    }
    if (*digits < '1' || *digits > '9') return false;
    T val{};
    const auto res = parse_number(first, end, val);
    if (res.ec != std::errc{}) return false;
    const char* q = res.ptr;
    if (q < end && !json::detail::scalar_terminator(*q)) return false;
    out = val;
    parsed_end = q;
    return true;
  } else if constexpr (std::same_as<T, double>) {
    return try_read_binary64(first, end, out, parsed_end);
  }
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::read_number_impl(const state_type& st, T& value) const
    -> bool {
  const auto& tok = current_token(st);
  if (tok.type == TokenType::Scalar && tok.length == unresolved_length &&
      (tok.context == kStrCtx || tok.context == kLitCtx)) {
    const char* first = st.begin + tok.offset;
    T parsed{};
    const auto result = parse_number(first, st.end, parsed);
    if (result.ec == std::errc{}) {
      const char* p = result.ptr;
      const bool string = tok.context == kStrCtx;
      const bool complete = string ? p < st.end && *p == '"'
                                   : p == st.end || static_cast<unsigned char>(*p) <= ' ' ||
                                         *p == ',' || *p == '}' || *p == ']' || *p == ':';
      if (complete) {
        tok.length = static_cast<std::size_t>(p - first);
        st.pos = p + (string ? 1 : 0);
        value = parsed;
        return true;
      }
    }
  }
  return read_number_fallback<T>(st, value);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <class T>
HOSQ_COLD_NOINLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::read_number_fallback(const state_type& st,
                                                                    T& value) const -> bool {
  (void)ext::ScanScalar<FastReader>::resolved(*this, st);
  value = ext::DecodeNumberDefault<FastReader>::template read<T>(*this, st);
  return hosq::detail::reader_error(*this, st).is_ok();
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_COLD_NOINLINE void inline FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                          CheckUtf8>::report_error(const state_type& st,
                                                                   Error err) const noexcept {
  if (!st.error_flag) {
    st.last_error = err;
    st.error_flag = true;
  }
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
inline void FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::clear_error(
    const state_type& st) const noexcept {
  st.error_flag = false;
  st.last_error = Error::ok();
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::current_token(const state_type& st) const noexcept
    -> const Token& {
  if (st.error_flag) [[unlikely]]
    return st.error_token;
  return st.current;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::current_token(state_type& st) const noexcept
    -> Token& {
  if (st.error_flag) [[unlikely]]
    return st.error_token;
  return st.current;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::error(
    const state_type& st) const noexcept -> Error {
  return st.last_error;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::input(
    const state_type& st) const noexcept -> BytesView {
  return BytesView::from_string_view(st.input_view);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::string_end(
    const char* p, const char* end) noexcept -> const char* {
  constexpr std::size_t width = 16;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  while (end - p >= static_cast<std::ptrdiff_t>(width)) {
    const auto bytes = vld1q_u8(::hosq::detail::byte_data(p));
    const auto flags = vorrq_u8(vceqq_u8(bytes, vdupq_n_u8('"')), vceqq_u8(bytes, vdupq_n_u8('\\')));
    if (vmaxvq_u8(flags) == 0) {
      p += width;
      continue;
    }
    const auto nibbles = vshrn_n_u16(vreinterpretq_u16_u8(flags), 4);
    p += std::countr_zero(vget_lane_u64(vreinterpret_u64_u8(nibbles), 0)) / 4;
    if (*p == '"') return p;
    if (end - p < 2) return end;
    p += 2;
  }
#elif defined(__SSE2__)
  while (end - p >= static_cast<std::ptrdiff_t>(width)) {
    __m128i bytes;
    std::memcpy(&bytes, p, sizeof(bytes));
    const auto flags = _mm_or_si128(_mm_cmpeq_epi8(bytes, _mm_set1_epi8('"')),
                                    _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\')));
    const auto mask = static_cast<std::uint32_t>(_mm_movemask_epi8(flags));
    if (mask == 0) {
      p += width;
      continue;
    }
    p += std::countr_zero(mask);
    if (*p == '"') return p;
    if (end - p < 2) return end;
    p += 2;
  }
#else
  while (end - p >= static_cast<std::ptrdiff_t>(width)) {
    // A local copy makes independence from the input explicit to the
    // optimizer. The optimized loop keeps these bytes in registers.
    std::array<unsigned char, width> matches;
    std::memcpy(matches.data(), p, width);
#if defined(__clang__)
    // Early scalar unrolling prevents loop vectorization in Clang.
#pragma clang loop unroll(disable)
#endif
    for (auto& byte : matches) {
      byte = static_cast<unsigned char>(-int((byte == '"') | (byte == '\\')));
    }
    const auto words = std::bit_cast<std::array<uint64_t, 2>>(matches);
    const uint64_t bits = words[0] ? words[0] : words[1];
    if (bits == 0) {
      p += width;
      continue;
    }
    std::size_t offset = words[0] ? 0 : 8;
    if constexpr (std::endian::native == std::endian::little) {
      offset += std::countr_zero(bits) / 8;
    } else if constexpr (std::endian::native == std::endian::big) {
      offset += std::countl_zero(bits) / 8;
    } else {
      offset = 0;
      while (!matches[offset]) ++offset;
    }
    p += offset;
    if (*p == '"') return p;
    if (end - p < 2) return end;
    p += 2;
  }
#endif
  while (p < end) {
    if (*p == '"') return p;
    if (*p == '\\') {
      if (end - p < 2) return end;
      p += 2;
    } else {
      ++p;
    }
  }
  return end;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::resolve_skip(state_type& st) const noexcept -> bool {
  if (st.current.length != unresolved_length) return true;
  if (st.current.context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
    const char* p = string_end(st.begin + st.current.offset, st.end);
    if (p != st.end) {
      st.current.length = static_cast<std::size_t>(p - (st.begin + st.current.offset));
      st.pos = p + 1;
      return true;
    }
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_eof,
                                            .offset = static_cast<std::size_t>(st.end - st.begin),
                                            .detail = "unterminated string while skipping scalar"};
    return false;
  } else {
    // literal
    const char* p = detail::literal_end<Padding>(st.begin + st.current.offset, st.end);
    st.current.length = static_cast<std::size_t>(p - (st.begin + st.current.offset));
    st.pos = p;
    return true;
  }
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
inline auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::plain_key_end(
    const char* first, const char* end) noexcept -> const char* {
  return first + ::hosq::detail::string_codec::find_plain_prefix_simd<true>(
                     first, static_cast<std::size_t>(end - first));
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::try_skip_scalar_member(state_type& st,
                                                                      const char* p) const noexcept
    -> bool {
  if (!skip_whitespace(p, st.end) || *p != ':') return false;
  ++p;
  if (!skip_whitespace(p, st.end)) return false;
  if (*p == '"') {
    p = string_end(p + 1, st.end);
    if (p == st.end) return false;
    ++p;
  } else {
    if (!is_num_start(*p) && *p != 't' && *p != 'f' && *p != 'n') return false;
    ++p;
    while (p != st.end && !detail::scalar_terminator(*p)) ++p;
  }
  if (!skip_whitespace(p, st.end) || *p != ',') return false;
  ++p;
  if (!skip_whitespace(p, st.end) || *p != '"') return false;

  // No state is changed until both this scalar member and the next key's
  // opening quote are known. Containers and errors use the existing fallback.
  st.pos = p + 1;
  st.current = lazy_scalar(off(st, p + 1), kStrCtx);
  st.expect = JsonFastExpect::colon_delimiter;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::is_ws(
    char c) noexcept -> bool {
  return (detail::fast_byte_classes[static_cast<unsigned char>(c)] & 1) != 0;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::skip_ws_generic(const char*& p,
                                                               const char* end) noexcept -> bool {
  if constexpr (Padding != InputPadding::none) {
    while (is_ws(*p)) ++p;
  } else {
    while (p < end && is_ws(*p)) ++p;
  }
  return p < end;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
inline auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::skip_ws_pretty_slow(
    const char*& p, const char* end) noexcept -> bool {
  if constexpr (Padding != InputPadding::none) {
    if (*p == '\n') ++p;
    if (*p == ' ') {
      if constexpr (padding_bytes >= 8) {
        while (std::memcmp(p, "        ", 8) == 0) p += 8;
      } else {
        while (end - p >= 8 && std::memcmp(p, "        ", 8) == 0) p += 8;
      }
      if (std::memcmp(p, "    ", 4) == 0) p += 4;
    }
    while (is_ws(*p)) ++p;
  } else {
    if (*p == '\n') {
      ++p;
      if (p == end) return false;
    }
    if (*p == ' ') {
      while (end - p >= 8 && std::memcmp(p, "        ", 8) == 0) p += 8;
      if (end - p >= 4 && std::memcmp(p, "    ", 4) == 0) p += 4;
    }
    while (p < end && is_ws(*p)) ++p;
  }
  return p < end;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::skip_ws_pretty(const char*& p,
                                                              const char* end) noexcept -> bool {
  if (!is_ws(*p)) return true;
  if (*p == ' ' && p + 1 < end && !is_ws(p[1])) {
    ++p;
    return true;
  }
  return skip_ws_pretty_slow(p, end);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::skip_whitespace(const char*& p,
                                                               const char* end) noexcept -> bool {
  if (p >= end) return false;
  if constexpr (Mode == WhitespaceMode::Compact) {
    return is_ws(*p) ? skip_ws_generic(p, end) : true;
  } else if constexpr (Mode == WhitespaceMode::Pretty) {
    return skip_ws_pretty(p, end);
  } else {
    // Auto makes a local choice from the byte we had to inspect anyway.
    return is_ws(*p) ? skip_ws_pretty(p, end) : true;
  }
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::off(
    const state_type& st, const char* p) noexcept -> std::size_t {
  return static_cast<std::size_t>(p - st.begin);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::is_num_start(char c) noexcept
    -> bool {
  return c == '-' || (c >= '0' && c <= '9');
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::make_tok(
    std::size_t o, std::size_t len, TokenType type, std::uint8_t ctx) noexcept -> Token {
  return {.offset = o, .length = len, .type = type, .context = ctx};
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::lazy_scalar(std::size_t content_off,
                                                           std::uint8_t ctx) noexcept -> Token {
  return make_tok(content_off, unresolved_length, TokenType::Scalar, ctx);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::push_ctx(
    state_type& st, std::uint8_t kind, std::size_t err_off) const noexcept -> bool {
  if (st.ctx_size >= MaxDepth) [[unlikely]] {
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::depth_limit_exceeded,
                                            .offset = err_off,
                                            .detail = "fast reader container depth limit"};
    return false;
  }
  st.ctx_stack[st.ctx_size++] = kind;
  return true;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::pop_ctx(
    state_type& st) const noexcept -> void {
  if (st.ctx_size > 0) --st.ctx_size;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>

HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::in_object(
    const state_type& st) const noexcept -> bool {
  return st.ctx_size > 0 && st.ctx_stack[st.ctx_size - 1] == 1;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
inline auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::read_one(
    state_type& st, Token& out) const noexcept -> bool {
  switch (st.expect)
    [[likely]] {
      case JsonFastExpect::value:
        return read_value(st, out);
      case JsonFastExpect::value_or_end:
        return read_value_or_array_end(st, out);
      case JsonFastExpect::key_or_end:
        return read_key(st, true, out);
      case JsonFastExpect::colon_delimiter:
        return read_colon_then_value(st, out);
      case JsonFastExpect::comma_delimiter:
        return read_comma_or_close(st, out);
    }
  st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::invalid_state,
                                          .detail = "unknown fast reader expectation state"};
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <JsonTokenContext Kind>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::read_value(
    state_type& st, Token& out) const noexcept -> bool {
  const char* p = st.pos;

  if (!skip_whitespace(p, st.end)) [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{
        .code = ErrorCode::unexpected_eof, .offset = off(st, p), .detail = "expected JSON value"};
    return false;
  }

  const char c = *p;

  auto string_value = [&]() -> auto {
    const auto o = off(st, p);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p + 1;

    out.offset = o + 1;
    out.length = unresolved_length;
    out.type = TokenType::Scalar;
    out.context = kStrCtx;
    return true;
  };
  auto literal_value = [&]() -> auto {
    const auto o = off(st, p);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p;

    out.offset = o;
    out.length = unresolved_length;
    out.type = TokenType::Scalar;
    out.context = kLitCtx;
    return true;
  };
  if constexpr (Kind == JsonTokenContext::literal) {
    if (is_num_start(c) || c == 't' || c == 'f' || c == 'n') return literal_value();
    if (c == '"') return string_value();
  } else {
    if (c == '"') return string_value();
    if (is_num_start(c) || c == 't' || c == 'f' || c == 'n') return literal_value();
  }

  if (c == '{') {
    const auto o = off(st, p);
    if (!push_ctx(st, 1, o)) [[unlikely]] {
      return false;
    }
    st.expect = JsonFastExpect::key_or_end;
    st.pos = p + 1;

    out.offset = o;
    out.length = 1;
    out.type = TokenType::ObjectBegin;
    out.context = kNoneCtx;
    return true;
  }

  if (c == '[') {
    const auto o = off(st, p);
    if (!push_ctx(st, 0, o)) [[unlikely]] {
      return false;
    }
    st.expect = JsonFastExpect::value_or_end;
    st.pos = p + 1;

    out.offset = o;
    out.length = 1;
    out.type = TokenType::ArrayBegin;
    out.context = kNoneCtx;
    return true;
  }

  const auto o = off(st, p);
  st.pos = p;
  st.last_error = hosq::detail::ErrorInfo{
      .code = ErrorCode::unexpected_token, .offset = o, .detail = "expected JSON value"};
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <JsonTokenContext Kind>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::read_value_or_array_end(state_type& st,
                                                                       Token& out) const noexcept
    -> bool {
  const char* p = st.pos;
  if (!skip_whitespace(p, st.end)) [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_eof,
                                            .offset = off(st, p),
                                            .detail = "expected array value or end"};
    return false;
  }
  if (*p == ']') {
    pop_ctx(st);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p + 1;
    out = make_tok(off(st, p), 1, TokenType::ArrayEnd, kNoneCtx);
    return true;
  }
  st.pos = p;
  return read_value<Kind>(st, out);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>::read_key(
    state_type& st, bool allow_end, Token& out) const noexcept -> bool {
  const char* p = st.pos;
  if (!skip_whitespace(p, st.end)) [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_eof,
                                            .offset = off(st, p),
                                            .detail = "expected object key or end"};
    return false;
  }

  const char c = *p;
  const std::size_t o = off(st, p);

  if (c == '"') {
    st.expect = JsonFastExpect::colon_delimiter;
    st.pos = p + 1;
    out = lazy_scalar(o + 1, kStrCtx);
    return true;
  }

  if (allow_end && c == '}') {
    pop_ctx(st);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p + 1;
    out = make_tok(o, 1, TokenType::ObjectEnd, kNoneCtx);
    return true;
  }

  st.pos = p;
  st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_token,
                                          .offset = o,
                                          .detail = "expected object key string or object end"};
  return false;
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <JsonTokenContext Kind>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::read_colon_then_value(state_type& st,
                                                                     Token& out) const noexcept
    -> bool {
  if (st.current.length == unresolved_length) {
    if (!resolve_skip(st)) [[unlikely]]
      return false;
  }
  const char* p = st.pos;
  if (!skip_whitespace(p, st.end)) [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_eof,
                                            .offset = off(st, p),
                                            .detail = "expected ':' after object key"};
    return false;
  }
  if (*p != ':') [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_token,
                                            .offset = off(st, p),
                                            .detail = "expected ':' after object key"};
    return false;
  }
  ++p;
  st.expect = JsonFastExpect::value;
  st.pos = p;
  return read_value<Kind>(st, out);
}

template <std::size_t MaxDepth, InputPadding Padding, WhitespaceMode Mode, FrameStorage StorageMode,
          bool Jit, bool CheckUtf8>
template <JsonTokenContext Kind>
HOSQ_ALWAYS_INLINE auto FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                   CheckUtf8>::read_comma_or_close(state_type& st,
                                                                   Token& out) const noexcept
    -> bool {
  if (st.current.length == unresolved_length) {
    if (!resolve_skip(st)) [[unlikely]]
      return false;
  }
  const char* p = st.pos;
  if (!skip_whitespace(p, st.end)) {
    st.pos = p;
    if (st.ctx_size == 0) {
      out = make_tok(off(st, p), 0, TokenType::End, kNoneCtx);
      return true;
    }
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_eof,
                                            .offset = off(st, p),
                                            .detail = "expected comma or container end"};
    return false;
  }

  const char c = *p;
  const std::size_t o = off(st, p);

  if (st.ctx_size == 0) [[unlikely]] {
    st.pos = p;
    st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::trailing_data,
                                            .offset = o,
                                            .detail = "non-whitespace data after root value"};
    return false;
  }

  if (c == ',') {
    st.pos = p + 1;
    if (in_object(st)) {
      return read_key(st, false, out);
    } else {
      return read_value<Kind>(st, out);
    }
  }

  if (c == '}') {
    if (!in_object(st)) [[unlikely]] {
      st.pos = p;
      st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_token,
                                              .offset = o,
                                              .detail = "expected array end, found object end"};
      return false;
    }
    pop_ctx(st);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p + 1;
    out = make_tok(o, 1, TokenType::ObjectEnd, kNoneCtx);
    return true;
  }

  if (c == ']') {
    if (in_object(st)) [[unlikely]] {
      st.pos = p;
      st.last_error = hosq::detail::ErrorInfo{.code = ErrorCode::unexpected_token,
                                              .offset = o,
                                              .detail = "expected object end, found array end"};
      return false;
    }
    pop_ctx(st);
    st.expect = JsonFastExpect::comma_delimiter;
    st.pos = p + 1;
    out = make_tok(o, 1, TokenType::ArrayEnd, kNoneCtx);
    return true;
  }

  st.pos = p;
  st.last_error = hosq::detail::ErrorInfo{
      .code = ErrorCode::unexpected_token, .offset = o, .detail = "expected comma or container end"};
  return false;
}

}  // namespace hosq::json

namespace hosq::detail {

template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
inline auto
DiagnosticReplayReader<json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    next_token(type& reader, typename type::state_type& state) -> bool {
  return reader.next_token(state) &&
         (reader.current_token(state).type != TokenType::Scalar || reader.resolve_skip(state));
}

template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
inline auto
ReaderErrorAccess<json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::get(
    const Reader&, const typename Reader::state_type& state) -> ErrorState {
  return {state.last_error.code};
}

template <std::size_t MaxDepth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
inline void
ReaderErrorAccess<json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::report(
    const Reader&, const typename Reader::state_type& state, ErrorInfo error) {
  if (!state.error_flag) {
    state.last_error = error;
    state.error_flag = true;
  }
}

}  // namespace hosq::detail

namespace hosq::ext {

template <std::size_t Depth, json::InputPadding Padding, FrameStorage StorageMode, bool Jit,
          bool CheckUtf8>
template <class Function>
HOSQ_ALWAYS_INLINE auto ReaderDispatch<
    json::FastReader<Depth, Padding, json::WhitespaceMode::Auto, StorageMode, Jit, CheckUtf8>>::
operator()(json::FastReader<Depth, Padding, json::WhitespaceMode::Auto, StorageMode, Jit, CheckUtf8>&
               reader,
           json::JsonFastReaderState<Depth, StorageMode>& state, Function&& function) const
    -> decltype(auto) {
  return reader.with_reader(state, std::forward<Function>(function));
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
ScanScalar<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    json::detail::MemberInput<Reader, Key>, Context&) const
    -> json::detail::MemberInput<Reader, Key, true> {
  return {};
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
ScanScalar<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    const DecodeContext<T, Reader, Phase>&) const -> json::detail::ScalarInput<Reader> {
  return {};
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
ScanScalar<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::resolved(
    const DecodeContext<T, Reader, Phase>& ctx) -> ScalarView {
  return resolved(ctx.reader(), ctx.reader_state());
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
ScanScalar<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::resolved(
    const Reader& reader, const State& st) -> ScalarView {
  auto& tok = reader.current_token(st);

  if (tok.type != TokenType::Scalar) [[unlikely]] {
    hosq::detail::report_reader_error(
        reader, st,
        hosq::detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                                .offset = tok.offset,
                                .detail = "fast scan scalar expected scalar token"});
    return {};
  }

  if (tok.length == unresolved_length) {
    resolve_scalar(reader, st, tok);
  } else {
    advance_resolved(st, tok);
  }
  return {};
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto ScanScalar<hosq::json::FastReader<
    MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::advance_resolved(const State& st,
                                                                             const Token& tok)
    -> void {
  if (tok.context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
    st.pos = st.begin + tok.offset + tok.length + 1;
    return;
  }
  st.pos = st.begin + tok.offset + tok.length;
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto ScanScalar<hosq::json::FastReader<
    MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::resolve_scalar(const Reader& reader,
                                                                           const State& st,
                                                                           const Token& tok)
    -> void {
  if (tok.context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
    const char* const content = st.begin + tok.offset;
    const char* p = Reader::string_end(content, st.end);
    if (p != st.end) {
      tok.length = static_cast<std::size_t>(p - content);
      st.pos = p + 1;
      return;
    }
  } else if (tok.context == static_cast<std::uint8_t>(JsonTokenContext::literal)) {
    const char* const lit_start = st.begin + tok.offset;
    const char* p = json::detail::literal_end<Padding>(lit_start, st.end);
    tok.length = static_cast<std::size_t>(p - lit_start);
    st.pos = p;
    return;
  } else {
    hosq::detail::report_reader_error(
        reader, st,
        hosq::detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                                .offset = tok.offset,
                                .detail = "fast scalar resolver found unknown context"});
    return;
  }

  hosq::detail::report_reader_error(reader, st,
                                    hosq::detail::ErrorInfo{
                                        .code = ErrorCode::unexpected_eof,
                                        .offset = static_cast<std::size_t>(st.end - st.begin),
                                        .detail = "unterminated string while resolving scalar",
                                    });
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(const ScalarView&, DecodeContext<T, Reader, Phase>&) const -> void {}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  skip_container(ctx, TokenType::ObjectBegin, '}');
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx) const -> void {
  skip_container(ctx, TokenType::ArrayBegin, ']');
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(DecodeContext<T, Reader, Phase>& ctx) const -> void {
  auto& reader = ctx.reader();
  auto& st = ctx.reader_state();
  if constexpr (Phase == TryPhase::normal) {
    if (!reader.next_token(st)) [[unlikely]] {
      return;
    }
  }

  const auto& tok = reader.current_token(st);
  if (tok.type == TokenType::Scalar) {
    skip_scalar(reader, st, tok);
    return;
  }
  if (tok.type == TokenType::ObjectBegin) {
    skip_container(ctx, TokenType::ObjectBegin, '}');
    return;
  }
  if (tok.type == TokenType::ArrayBegin) {
    skip_container(ctx, TokenType::ArrayBegin, ']');
    return;
  }
  hosq::detail::report_reader_error(
      reader, st,
      hosq::detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                              .offset = tok.offset,
                              .detail = "fast decode::skip expected scalar, array, or object"});
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto DecodeSkipValue<hosq::json::FastReader<
    MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::skip_scalar(const Reader& reader,
                                                                        State& st, const Token& tok)
    -> void {
  if (tok.length == unresolved_length) {
    (void)reader.resolve_skip(st);
    return;
  }
  if (tok.context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
    st.pos = st.begin + tok.offset + tok.length + 1;
    return;
  }
  st.pos = st.begin + tok.offset + tok.length;
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
inline void DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit,
                                                   CheckUtf8>>::skip_error(State& st, ErrorCode code,
                                                                           std::size_t offset,
                                                                           const char* detail) {
  st.last_error = hosq::detail::ErrorInfo{.code = code, .offset = offset, .detail = detail};
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto DecodeSkipValue<hosq::json::FastReader<
    MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::next_bracket(const char* p,
                                                                         const char* end) -> const
    char* {
  const auto bracket = [](unsigned char c) -> auto {
    const auto folded = c | 0x20;
    return folded == '{' || folded == '}';
  };
  while (p != end) {
    if (bracket(*p)) return p;
    if constexpr (std::endian::native == std::endian::little) {
      constexpr uint64_t lanes = 0x0101010101010101ULL;
      bool quoted = false;
      while (end - p >= 8) {
        // Bytes from ',' through '9' include digits and numeric separators.
        // None affect quoting or nesting, including inside a string.
        if (end - p >= 16) {
          std::array<unsigned char, 16> bytes{};
          std::memcpy(bytes.data(), p, bytes.size());
          unsigned char maximum = 0;
          for (const auto c : bytes) {
            const auto d = static_cast<unsigned char>(c - ',');
            if (d > maximum) maximum = d;
          }
          if (maximum <= '9' - ',') {
            p += bytes.size();
            continue;
          }
        }
        std::array<unsigned char, 8> flags{};
        std::memcpy(flags.data(), p, flags.size());
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (auto& c : flags) c = (c == '"') | (bracket(c) << 1) | ((c == '\\') << 2);
        const auto word = std::bit_cast<uint64_t>(flags);
        if (word & (lanes << 2)) break;
        const auto parity = ((word & lanes) * lanes) ^ -static_cast<uint64_t>(quoted);
        const auto outside = (word >> 1) & lanes & ~parity;
        if (outside) return p + std::countr_zero(outside) / 8;
        quoted = (parity >> 56) & 1;
        p += 8;
      }
      if (quoted) {
        p = Reader::string_end(p, end);
        if (p == end) break;
        ++p;
        continue;
      }
    }
    // Handle an escape-containing block or a short tail. string_end
    // consumes escape pairs, even if one straddles the block boundary.
    const char* stop = p + (end - p < 8 ? end - p : 8);
    while (p < stop) {
      if (bracket(*p)) return p;
      if (*p++ == '"') {
        p = Reader::string_end(p, end);
        if (p == end) return end;
        ++p;
      }
    }
  }
  return end;
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeSkipValue<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    skip_container(DecodeContext<T, Reader, Phase>& ctx, TokenType expected_type,
                   char expected_close) -> void {
  auto& reader = ctx.reader();
  auto& st = ctx.reader_state();
  const auto& tok = reader.current_token(st);
  if (tok.type != expected_type) [[unlikely]] {
    hosq::detail::report_reader_error(
        reader, st,
        hosq::detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                                .offset = tok.offset,
                                .detail = "fast skip_container got wrong opening token"});
    return;
  }

  // Keep the active close in a local; save only parents when nesting.
  std::array<char, MaxDepth> close_stack{};
  std::size_t depth = 1;
  const char* p = st.pos;
  while ((p = next_bracket(p, st.end)) != st.end) {
    const char c = *p++;
    if (c == '{' || c == '[') {
      if (depth >= MaxDepth) [[unlikely]] {
        skip_error(st, ErrorCode::depth_limit_exceeded, static_cast<std::size_t>(p - 1 - st.begin),
                   c == '{' ? "fast skip object depth limit" : "fast skip array depth limit");
        return;
      }
      close_stack[depth - 1] = expected_close;
      ++depth;
      expected_close = c == '{' ? '}' : ']';
    } else {
      if (c != expected_close) [[unlikely]] {
        skip_error(st, ErrorCode::unexpected_token, static_cast<std::size_t>(p - 1 - st.begin),
                   "fast skip found mismatched container close");
        return;
      }
      if (--depth == 0) {
        st.pos = p;
        st.expect = hosq::json::JsonFastExpect::comma_delimiter;
        if (st.ctx_size > 0) --st.ctx_size;
        return;
      }
      expected_close = close_stack[depth - 1];
    }
  }

  skip_error(st, ErrorCode::unexpected_eof, static_cast<std::size_t>(st.end - st.begin),
             "fast skip reached EOF inside container");
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::operator()(const ObjectView&, DecodeContext<T, Reader, Phase>& ctx,
                                             std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth, destination(ctx));
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::operator()(const ArrayView&, DecodeContext<T, Reader, Phase>& ctx,
                                             std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth, destination(ctx));
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::operator()(const ScalarView&, DecodeContext<T, Reader, Phase>& ctx,
                                             std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth, destination(ctx));
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::operator()(const ScalarView&,
                                             const DecodeContext<T, Reader, Phase>& ctx,
                                             std::size_t max_depth) const -> Dom {
  auto& reader = const_cast<Reader&>(ctx.reader());
  auto& st = const_cast<typename Reader::state_type&>(ctx.reader_state());
  return capture(reader, st, max_depth, destination(ctx));
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::operator()(DecodeContext<T, Reader, Phase>& ctx,
                                             std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth, destination(ctx));
}

// ── Direct DOM decoding ──────────────────────────────────────────────────────

namespace json_dom_detail {

using ::hosq::detail::kDomPlainJsonString;

inline auto fast_key_hash(const char* p, std::uint32_t len) noexcept -> std::uint32_t {
  std::uint64_t h = len;
  if (len >= 8) {
    std::uint64_t w0 = 0;
    std::uint64_t w1 = 0;
    std::memcpy(&w0, p, 8);
    std::memcpy(&w1, p + len - 8, 8);
    h ^= w0 ^ (w1 * 0x9e3779b185ebca87ULL);
    // Include interior differences when both ends share a common affix.
    std::uint32_t middle{};
    std::memcpy(&middle, p + (len - 4) / 2, 4);
    h ^= middle;
  } else if (len >= 4) {
    std::uint32_t w0 = 0;
    std::uint32_t w1 = 0;
    std::memcpy(&w0, p, 4);
    std::memcpy(&w1, p + len - 4, 4);
    h ^= static_cast<std::uint64_t>(w0) | (static_cast<std::uint64_t>(w1) << 32);
  } else if (len != 0) {
    std::uint64_t w = static_cast<unsigned char>(p[0]);
    if (len > 1) w |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[1])) << 8;
    if (len > 2) w |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[2])) << 16;
    h ^= w;
  }
  // Feed high product bits into the low bits used by the table mask.
  h *= 0x9e3779b185ebca87ULL;
  return static_cast<std::uint32_t>((h >> 56) ^ (h >> 24));
}

// Validate an escape and count the bytes removed when it is eventually decoded.
inline auto inspect_escape(const char* p, const char* end, std::size_t& saved) noexcept -> const
    char* {
  if (end - p < 2) return nullptr;
  const char* next = p + 2;
  const auto c = static_cast<unsigned char>(p[1]);
  const auto& escapes = ::hosq::detail::string_codec::simple_escapes;
  if (c < escapes.size() && escapes[c]) {
    ++saved;
    return next;
  }
  if (c != 'u') return nullptr;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  // ASCII escapes remove five bytes. Validate the final hex digit
  // without constructing a code point or inspecting surrogate ranges.
  if (end - next >= 4 && next[0] == '0' && next[1] == '0' &&
      (static_cast<unsigned char>(next[2]) & 0xf8U) == '0') {
    const auto last = static_cast<unsigned char>(next[3]);
    if ((last < '0' || last > '9') && ((last | 32U) < 'a' || (last | 32U) > 'f')) return nullptr;
    saved += 5;
    return next + 4;
  }
#endif
  std::uint32_t code{};
  if (!::hosq::detail::string_codec::read_escaped_codepoint(next, end, code)) return nullptr;
  const auto width = 1 + (code >= 0x80) + (code >= 0x800) + (code >= 0x10000);
  saved += static_cast<std::size_t>(next - p - width);
  return next;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
HOSQ_ALWAYS_INLINE auto simple_escape_mask(uint8x16_t bytes) noexcept -> uint8x16_t {
  // One bit per high nibble (2, 6, 7). The low nibble selects the
  // allowed set for simple escapes other than backslash itself.
  static constexpr uint8x16_t low = {0, 0, 13, 0, 8, 0, 4, 0, 0, 0, 0, 0, 0, 0, 4, 1};
  static constexpr uint8x16_t high = {0, 0, 1, 0, 0, 0, 4, 8, 0, 0, 0, 0, 0, 0, 0, 0};
  return vtstq_u8(vqtbl1q_u8(low, vandq_u8(bytes, vdupq_n_u8(15))),
                  vqtbl1q_u8(high, vshrq_n_u8(bytes, 4)));
}

// Consume whole ASCII blocks with simple escapes. Stop before a block
// containing a delimiter, a non-ASCII byte or a more complex escape.
template <bool Pairs = false>
[[gnu::noinline]] inline auto scan_ascii_escapes(const char* p, const char* end,
                                                 std::size_t& saved) noexcept -> const char* {
  namespace codec = ::hosq::detail::string_codec;
  const auto zero = vdupq_n_u8(0);
  auto prev = zero;  // Last lane carries an unfinished escape.
  std::size_t count = 0;
  const auto finish = [&]() -> const char* {
    const auto pending = vgetq_lane_u8(prev, 15) >> 7;
    saved += count - pending;
    return p - pending;
  };
  while (end - p >= 16) {
    const auto v = vld1q_u8(::hosq::detail::byte_data(p));
    const auto slash = vceqq_u8(v, vdupq_n_u8('\\'));
    auto leads = slash;
    if constexpr (Pairs) {
      // Mark the first and third backslashes of each run. A fifth
      // unaccounted byte sends this block back to the ordinary scanner.
      const auto first = vbicq_u8(slash, vextq_u8(prev, slash, 15));
      const auto rest = vbicq_u8(slash, vorrq_u8(first, vextq_u8(prev, first, 15)));
      leads = vorrq_u8(first, vbicq_u8(rest, vextq_u8(zero, rest, 15)));
    }
    const auto escaped = vextq_u8(prev, leads, 15);
    const auto simple = simple_escape_mask(v);
    const auto invalid = vcgtq_u8(vsubq_u8(v, vdupq_n_u8(32)), vdupq_n_u8(94));
    const auto closing = vbicq_u8(vceqq_u8(v, vdupq_n_u8('"')), escaped);
    auto extra = zero;
    auto ok = simple;
    if constexpr (Pairs) {
      extra = vbicq_u8(slash, vorrq_u8(escaped, leads));
      ok = vorrq_u8(simple, slash);
    }
    const auto bad = vbicq_u8(escaped, ok);
    if (codec::has_special_byte(vorrq_u8(vorrq_u8(invalid, closing), vorrq_u8(extra, bad)))) {
      if constexpr (Pairs) {
        // Sixteen consecutive backslashes preserve the incoming parity.
        if (vminvq_u8(slash)) {
          count += 8;
          p += 16;
          continue;
        }
      } else {
        if (codec::has_special_byte(vandq_u8(escaped, slash))) {
          return scan_ascii_escapes<true>(finish(), end, saved);
        }
      }
      break;
    }
    count += vaddvq_u8(vshrq_n_u8(leads, 7));
    prev = leads;
    p += 16;
  }
  return finish();
}

// Continue a string with simple escapes across vector boundaries. On exit
// leave any incomplete UTF-8 sequence or escape for the ordinary scanner.
[[gnu::noinline]] inline auto scan_mixed_prefix(const char* p, const char* end,
                                                std::size_t& saved) noexcept -> const char* {
  namespace codec = ::hosq::detail::string_codec;
  auto prev = vdupq_n_u8(0);
  auto prev_slash = prev;
  const auto* const start = p;
  // Switch back to wide validation after two clean 64-byte blocks.
  unsigned clean = 0;
  while (end - p >= 16) {
    const auto bytes = vld1q_u8(::hosq::detail::byte_data(p));
    const auto slash = vceqq_u8(bytes, vdupq_n_u8('\\'));
    const auto escaped = vextq_u8(prev_slash, slash, 15);
    const auto simple = simple_escape_mask(bytes);
    const auto quote = vbicq_u8(vceqq_u8(bytes, vdupq_n_u8('"')), escaped);
    const auto bad = vorrq_u8(codec::json_block_errors(bytes, prev), vbicq_u8(escaped, simple));
    if (codec::has_special_byte(vorrq_u8(quote, bad))) {
      // Bytes beyond the closing quote can belong to another token.
      // Normalize nonzero UTF-8 errors before taking their positions.
      const auto invalid = vtstq_u8(bad, bad);
      const auto pos = codec::first_special_byte(quote);
      if (pos < codec::first_special_byte(invalid)) {
        const auto bits = vshrn_n_u16(vreinterpretq_u16_u8(slash), 4);
        const auto mask = vget_lane_u64(vreinterpret_u64_u8(bits), 0);
        saved += std::popcount(mask & ((1ULL << (4 * pos)) - 1)) / 4;
        return p + pos;
      }
      break;
    }
    const auto count = vaddvq_u8(vshrq_n_u8(slash, 7));
    saved += count;
    clean = count ? 0 : clean + 1;
    prev = bytes;
    prev_slash = slash;
    p += 16;
    if (clean == 8) break;
  }
  if (p == start) return p;
  if (p[-1] == '\\') {
    --saved;
    return p - 1;
  }
  if (static_cast<unsigned char>(p[-1]) >= 0xc0) return p - 1;
  if (static_cast<unsigned char>(p[-2]) >= 0xe0) return p - 2;
  if (static_cast<unsigned char>(p[-3]) >= 0xf0) return p - 3;
  return p;
}
#endif

#if HOSQ_X86_AVX2_AVAILABLE
HOSQ_TARGET_AVX2 inline auto stop_bits(__m256i x) noexcept -> std::uint32_t {
  const auto table =
      _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 92, 0, 0, 127));
  const auto special =
      _mm256_or_si256(_mm256_cmpeq_epi8(x, _mm256_shuffle_epi8(table, x)),
                      _mm256_cmpeq_epi8(x, _mm256_min_epu8(x, _mm256_set1_epi8(31))));
  return static_cast<std::uint32_t>(_mm256_movemask_epi8(special));
}

HOSQ_TARGET_AVX2 inline auto check_chunk(const char* p, __m256i x) noexcept -> __m256i {
  using namespace ::hosq::detail::x86_avx2;
  constexpr auto t = ::hosq::detail::utf8_pair_tables();
  return utf8_check_block(x, load32(p - 1), load32(p - 2), load32(p - 3),
                          _mm256_broadcastsi128_si256(load16(t[0].data())),
                          _mm256_broadcastsi128_si256(load16(t[1].data())),
                          _mm256_broadcastsi128_si256(load16(t[2].data())), _mm256_set1_epi8(15),
                          _mm256_set1_epi8(-128));
}

// Resume at the start of a code point that crosses the last full vector.
inline auto complete_prefix(const char* p) noexcept -> const char* {
  if (static_cast<unsigned char>(p[-1]) >= 0xc0) return p - 1;
  if (static_cast<unsigned char>(p[-2]) >= 0xe0) return p - 2;
  if (static_cast<unsigned char>(p[-3]) >= 0xf0) return p - 3;
  return p;
}

// The caller starts at a character boundary and supplies at least 32 bytes.
// No preceding input is needed for the first UTF-8 check.
[[gnu::noinline]] HOSQ_TARGET_AVX2 inline auto scan_text(const char* p, const char* end,
                                                         std::size_t& saved) noexcept -> const
    char* {
  using namespace ::hosq::detail::x86_avx2;
  auto x = load32(p);
  if (!stop_bits(x)) {
    if (end - p < 128) return p;
    alignas(32) std::array<char, 64> head{};
    std::memcpy(head.data() + 32, p, 32);
    auto error = check_chunk(head.data() + 32, x);
    p += 32;
    while (end - p >= 32) {
      x = load32(p);
      if (stop_bits(x)) break;
      error = _mm256_or_si256(error, check_chunk(p, x));
      p += 32;
    }
    if (!_mm256_testz_si256(error, error)) return nullptr;
    return complete_prefix(p);
  }
  // Only escaped quotes and pairs of backslashes are handled here. Leave
  // other escapes, longer runs and ambiguous boundaries to inspect_string.
  auto prev = _mm256_setzero_si256();
  const auto* start = p;
  constexpr auto t = ::hosq::detail::utf8_pair_tables();
  while (end - p >= 32) {
    x = load32(p);
    const auto joins = _mm256_permute2x128_si256(prev, x, 0x21);
    const auto bad = utf8_check_block(
        x, _mm256_alignr_epi8(x, joins, 15), _mm256_alignr_epi8(x, joins, 14),
        _mm256_alignr_epi8(x, joins, 13), _mm256_broadcastsi128_si256(load16(t[0].data())),
        _mm256_broadcastsi128_si256(load16(t[1].data())),
        _mm256_broadcastsi128_si256(load16(t[2].data())), _mm256_set1_epi8(15),
        _mm256_set1_epi8(-128));
    const auto ctrl = _mm256_or_si256(_mm256_cmpeq_epi8(x, _mm256_min_epu8(x, _mm256_set1_epi8(31))),
                                      _mm256_cmpeq_epi8(x, _mm256_set1_epi8(127)));
    const auto slash =
        static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_set1_epi8('\\'))));
    const auto quote =
        static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_set1_epi8('"'))));
    const auto pairs = slash & (slash << 1);
    const auto leads = slash ^ pairs;
    const auto closing = quote & ~(leads << 1);
    const auto errors = _mm256_or_si256(bad, ctrl);
    if (!_mm256_testz_si256(errors, errors) || (pairs & (pairs << 1)) ||
        ((leads << 1) & ~(slash | quote)))
      break;
    if (closing) {
      saved += std::popcount(leads & ((closing & -closing) - 1));
      return p + std::countr_zero(closing);
    }
    saved += std::popcount(leads);
    if (leads >> 31) {
      --saved;
      return p + 31;
    }
    p += 32;
    prev = x;
  }
  return p == start ? p : complete_prefix(p);
}
#endif

// A bounded scan counts decoded bytes without constructing the string.
// All SIMD loads are limited to the caller's span, including its last byte.
template <bool CheckUtf8 = true>
inline auto inspect_string(const char* body, const char* p, const char* end, std::uint32_t& length,
                           std::uint8_t& hint) noexcept -> const char* {
  namespace codec = ::hosq::detail::string_codec;
  std::size_t saved = 0;
  while (p != end) {
    // A previous block may already have stopped at a special byte.
    // Only start a vector scan when the plain prefix is nonempty.
    if constexpr (!CheckUtf8) {
      p += codec::find_plain_utf8_prefix_simd(p, static_cast<std::size_t>(end - p));
    } else if (!codec::needs_escape_or_validation<false>(static_cast<unsigned char>(*p))) {
      p += codec::find_plain_prefix_simd<true>(p, static_cast<std::size_t>(end - p));
    }
    if (p == end) return nullptr;
    if (CheckUtf8 && static_cast<unsigned char>(*p) >= 0x80) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
      // Use the decoded length adjustment as a proxy for escape density.
      // Keep isolated escapes on the ordinary wide UTF-8 path.
      if (saved >= 2 && static_cast<std::size_t>(p - body) / 64 < saved && end - p >= 32) {
        p = scan_mixed_prefix(p, end, saved);
        if (p == end) return nullptr;
        if (*p == '"') continue;
      }
      while (end - p >= 16) {
        const auto room = static_cast<std::size_t>(end - p);
        if (room >= 128 && !codec::has_special_byte(codec::scan_plain_utf8_block(p))) {
          const auto run = ::hosq::detail::plain_utf8_prefix<false>({p, room}, nullptr);
          if (run) {
            p += run;
            continue;
          }
        }
        const auto bytes = vld1q_u8(::hosq::detail::byte_data(p));
        if (static_cast<unsigned char>(p[15]) >= 0x80 ||
            codec::has_special_byte(codec::json_block_errors(bytes, vdupq_n_u8(0))))
          break;
        const auto positions = [](uint8x16_t flags) -> std::uint64_t {
          const auto pairs = vshrn_n_u16(vreinterpretq_u16_u8(flags), 4);
          return vget_lane_u64(vreinterpret_u64_u8(pairs), 0) & 0x1111111111111111ULL;
        };
        const auto slash = positions(vceqq_u8(bytes, vdupq_n_u8('\\')));
        const auto quote = positions(vceqq_u8(bytes, vdupq_n_u8('"')));
        // Each byte occupies one nibble. In a pair of backslashes, only
        // the first introduces an escape. Longer runs use the scalar path.
        const auto pairs = slash & (slash << 4);
        const auto leads = slash ^ pairs;
        if ((pairs & (pairs << 4)) || (leads >> 60) || ((leads << 4) & ~(slash | quote))) break;
        const auto closing = quote & ~(leads << 4);
        // Count only escape pairs belonging to the current string.
        const auto escapes = leads & ((closing & -closing) - 1);
        if (escapes) {
          saved += std::popcount(escapes);
          hint = ::hosq::detail::kDomDeferredString;
        }
        if (closing) {
          p += std::countr_zero(closing) / 4;
          break;
        }
        p += 16;
      }
      if (p == end) return nullptr;
#elif HOSQ_X86_AVX2_AVAILABLE
      if (end - p >= 32 && ::hosq::detail::cpu_supports_avx2()) {
        const auto* q = scan_text(p, end, saved);
        if (!q) return nullptr;
        if (saved) hint = ::hosq::detail::kDomDeferredString;
        if (q != p) {
          p = q;
          continue;
        }
      }
#endif
      const auto c = static_cast<unsigned char>(*p);
      if (c < 0x80) continue;
      const auto remaining = static_cast<std::size_t>(end - p);
      if (c < 0xe0) {
        if (!codec::copy_utf8_sequence<2>(nullptr, p, remaining)) return nullptr;
        p += 2;
      } else if (c < 0xf0) {
        if (!codec::copy_utf8_sequence<3>(nullptr, p, remaining)) return nullptr;
        p += 3;
      } else {
        if (!codec::copy_utf8_sequence<4>(nullptr, p, remaining)) return nullptr;
        p += 4;
      }
      continue;
    }
    if (*p == '"') {
      auto size = static_cast<std::size_t>(p - body) - saved;
      if (!std::in_range<std::uint32_t>(size)) return nullptr;
      length = static_cast<std::uint32_t>(size);
      return p + 1;
    }
    if (*p == 0x7f) {
      if (hint == ::hosq::detail::kDomPlainJsonString) hint = 0;
      ++p;
      continue;
    }
    if (*p != '\\') return nullptr;
    p = inspect_escape(p, end, saved);
    if (!p) return nullptr;
    hint = ::hosq::detail::kDomDeferredString;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    // Try once after three nearby one-byte reductions. Long plain runs
    // and isolated escapes stay on the wider prefix scanner.
    if (saved == 3 && p - body <= 128 && end - p >= 32) p = scan_ascii_escapes(p, end, saved);
#endif
  }
  return nullptr;
}

// The parser already validated each escape and the exact output length.
// memmove also supports decoding into the original, overlapping range.
template <bool Separate = false>
inline void restore_string(const char* src, const char* end, char* dst, std::size_t size) noexcept {
  char* const finish = dst + size;
  while (dst != finish) {
    const auto left = static_cast<std::size_t>(finish - dst);
    std::size_t run{};
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    if (Separate && left >= 16) {
      const auto block = vld1q_u8(::hosq::detail::byte_data(src));
      const auto match = vceqq_u8(block, vdupq_n_u8('\\'));
      // Source and destination are disjoint. Bytes past an escape are
      // overwritten by the next iteration, within the decoded output size.
      vst1q_u8(::hosq::detail::byte_data(dst), block);
      const auto pairs = vshrn_n_u16(vreinterpretq_u16_u8(match), 4);
      const auto mask = vget_lane_u64(vreinterpret_u64_u8(pairs), 0);
      if (mask == 0) {
        src += 16;
        dst += 16;
        continue;
      }
      run = static_cast<std::size_t>(std::countr_zero(mask)) / 4;
    } else if (!Separate) {
      // The decoded range may overlap the source. Only commit whole
      // blocks without escapes, then copy up to the next escape in order.
      if (left >= 16) {
        namespace codec = ::hosq::detail::string_codec;
        const auto* p = ::hosq::detail::byte_data(src);
        const auto block = vld1q_u8(p);
        const auto slash = vdupq_n_u8('\\');
        if (!codec::has_special_byte(vceqq_u8(block, slash))) {
          if (left >= 64) {
            const auto a = vceqq_u8(vld1q_u8(p + 16), slash);
            const auto b = vceqq_u8(vld1q_u8(p + 32), slash);
            const auto c = vceqq_u8(vld1q_u8(p + 48), slash);
            if (!codec::has_special_byte(vorrq_u8(vorrq_u8(a, b), c))) {
              std::memmove(dst, src, 64);
              src += 64;
              dst += 64;
              continue;
            }
          }
          vst1q_u8(::hosq::detail::byte_data(dst), block);
          src += 16;
          dst += 16;
          continue;
        }
      }
      while (dst != finish && *src != '\\') *dst++ = *src++;
      if (dst == finish) break;
    } else
#endif
    {
      const auto* slash = static_cast<const char*>(std::memchr(src, '\\', left));
      run = slash ? static_cast<std::size_t>(slash - src) : left;
      std::memmove(dst, src, run);
      if (!slash) break;
    }
    dst += run;
    src += run;
    const auto escaped = src[1];
    src += 2;
    if (escaped == 'u') {
      const auto cp = ::hosq::detail::string_codec::decode_unicode_escape(src, end, dst);
      src = cp.next;
      dst = cp.dst;
    } else {
      // The scanner already checked that this is a simple ASCII escape.
      *dst++ = ::hosq::detail::string_codec::simple_escapes[static_cast<unsigned char>(escaped)];
    }
  }
}

// The opening quote is outside every exposed string view. Reuse it as the
// decoded marker, even when the first decoded character is a NUL.
inline void materialize_string(const char* body, const char* end, char* dst,
                               std::size_t size) noexcept {
  if (body[-1] != 0) {
    if (dst == body) {
      restore_string(body, end, dst, size);
      dst[-1] = 0;
    } else {
      restore_string<true>(body, end, dst, size);
    }
  } else if (dst != body) {
    std::memcpy(dst, body, size);
  }
}

// Keep the input and the initial node slab together for small documents.
// A larger input uses separate buffers to allow independent growth.
inline auto copy_dom_input(::hosq::detail::DomData& data, const char* src, std::size_t remaining)
    -> char* {
  // Keys count as nodes. Compact records tend to be denser than the
  // default estimate, while long string bodies need very few slots.
  // Sample beyond the first few fields. A miss only affects capacity.
  std::size_t bytes_per_node = 6;
  if (remaining >= 65536 && !data.nodes.capacity()) {
    if (!std::memchr(src + 512, '"', 512) && !std::memchr(src + 512, ',', 512))
      bytes_per_node = 64;
    else if (src[0] == '{' && src[1] == '"')
      bytes_per_node = 5;
  }
  const auto slots = remaining / bytes_per_node + (remaining < 32 ? 4 : 16);
  if (auto* dst = data.try_prepare_block(remaining + 16, slots)) {
    std::memcpy(dst, src, remaining);
    std::memset(dst + remaining, 0, 16);
    return dst;
  }
  const std::size_t arena_len = remaining + 16;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  data.arena.resize_and_overwrite(arena_len,
                                  [src, remaining](char* dst, std::size_t) noexcept -> std::size_t {
                                    std::memcpy(dst, src, remaining);
                                    std::memset(dst + remaining, 0, 16);
                                    return remaining + 16;
                                  });
#else
  data.arena.reserve(arena_len);
  data.arena.assign(src, remaining);
  data.arena.append(16, '\0');
#endif
  // Initial estimate only. Dense arrays grow in grow_nodes_slab().
  if (!data.nodes.capacity()) data.nodes.reserve(slots);

  return data.arena.data();
}

// Each slot holds a key node index, never a pointer into a growable buffer.
// Keys from closed siblings have indices below the current object. Reusing
// their slots needs neither a table clear nor an object generation counter.
struct JsonObjectKeys {
  using Node = ::hosq::detail::DomNode;
  std::array<std::uint32_t, 32> local{};
  std::vector<std::uint32_t> grown;
  std::string current, previous;

  static auto text(const Node& node, std::string_view wire, std::string& scratch)
      -> std::string_view {
    const auto* body = wire.data() + node.offset();
    if (node.aux != ::hosq::detail::kDomDeferredString) return {body, node.count};
    scratch.resize(node.count);
    restore_string<true>(body, wire.data() + wire.size(), scratch.data(), node.count);
    return scratch;
  }

  [[gnu::noinline]] void grow(const Node* nodes, std::string_view wire, std::uint32_t owner,
                              std::span<const std::uint32_t> old) {
    std::vector<std::uint32_t> next(old.size() * 2);
    const auto mask = next.size() - 1;
    for (auto index : old) {
      if (index <= owner) continue;
      const auto key = text(nodes[index], wire, previous);
      auto pos = fast_key_hash(key.data(), static_cast<std::uint32_t>(key.size())) & mask;
      while (next[pos]) pos = (pos + 1) & mask;
      next[pos] = index;
    }
    grown = std::move(next);
  }

  auto insert(const Node* nodes, std::string_view wire, std::uint32_t owner, std::uint32_t count,
              std::uint32_t index) -> bool {
    std::span<std::uint32_t> slots = local;
    if (!grown.empty()) slots = grown;
    if (count >= slots.size() / 2) {
      grow(nodes, wire, owner, slots);
      slots = grown;
    }
    const auto key = text(nodes[index], wire, current);
    const auto mask = slots.size() - 1;
    auto pos = fast_key_hash(key.data(), static_cast<std::uint32_t>(key.size())) & mask;
    while (slots[pos] > owner) {
      const auto& candidate = nodes[slots[pos]];
      if (candidate.count == key.size() && text(candidate, wire, previous) == key) return false;
      pos = (pos + 1) & mask;
    }
    slots[pos] = index;
    return true;
  }
};

// The token fallback constructs a separate set for every open object.
struct JsonTokenKeys {
  JsonObjectKeys keys;
  std::uint32_t count{};

  auto insert(const ::hosq::detail::DomData& data, std::uint32_t key) -> bool {
    return keys.insert(data.nodes.data(), data.bytes(), 0, count++, key);
  }
};

struct JsonKeyTables {
  JsonObjectKeys root;
  std::vector<JsonObjectKeys> children;

  auto at(std::size_t depth) -> JsonObjectKeys& {
    if (!depth) return root;
    if (depth > children.size()) children.resize(depth);
    return children[depth - 1];
  }
};

// A container occupies a contiguous range in the node slab. Keep its
// provisional sibling link until the parent closes and detaches its tail.
HOSQ_ALWAYS_INLINE void finish_container(::hosq::detail::DomNode* nodes, DomKind kind,
                                         std::uint32_t root, std::uint32_t next, std::uint32_t count,
                                         std::uint32_t last) noexcept {
  constexpr auto none = ::hosq::detail::kDomNullIdx;
  nodes[root] = {.kind = kind, .next_sibling = next, .count = count};
  nodes[root].set_children(count ? root + 1 : none, last);
  if (count) nodes[last].next_sibling = none;
}

// Ordered scalar records only need a linear list of key masks. The
// permutation tables, nested records and native row decoder stay at eight.
inline constexpr unsigned kOrderedMembers = 16;
inline constexpr unsigned kGeneralMembers = 8;

struct RecordMember {
  std::uint64_t prefix{}, suffix{};
  std::uint64_t prefix_mask{}, suffix_mask{};
  unsigned length{}, key_len{};
  DomKind kind{};
  DomKind elem_kind{};
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && defined(__aarch64__)
  ::hosq::json::detail::DomArrayReaderJit* array_kernel{};
#endif

  [[nodiscard]] HOSQ_ALWAYS_INLINE auto matches(const char* wire) const noexcept -> bool {
    std::uint64_t lo{}, hi{};
    std::memcpy(&lo, wire, 8);
    std::memcpy(&hi, wire + 8, 8);
    return (((lo ^ prefix) & prefix_mask) | ((hi ^ suffix) & suffix_mask)) == 0;
  }
};

// The first byte only selects a candidate. Compare the whole key even on
// the common path. The seen mask belongs to a single object.
struct RecordOrder {
  std::array<unsigned char, 32> slots{};

  explicit RecordOrder(const RecordMember* members, unsigned size) {
    for (unsigned i = 0; i < size; ++i)
      slots[(members[i].prefix >> 8) & 31] = static_cast<unsigned char>(i);
  }

  auto select(const char* wire, const RecordMember* members, unsigned size) const noexcept
      -> unsigned {
    const auto m = slots[wire[1] & 31];
    if (members[m].matches(wire)) [[likely]]
      return m;
    for (unsigned i = 0; i < size; ++i)
      if (members[i].matches(wire)) return i;
    return ::hosq::detail::kDomNullIdx;
  }
};

// Only a complete row advances the committed wire and node positions.
// Slab growth is independent of commit, so a mismatch still retains the
// new allocation and all previously decoded rows.
struct RecordCursor {
  char* cur;
  ::hosq::detail::DomNode* nodes;
  std::uint32_t count;
  std::uint32_t capacity;
  std::uint32_t last;

  void commit(char* after, std::uint32_t next, std::uint32_t tail, unsigned fields) noexcept {
    finish_container(nodes, DomKind::Object, count, next, fields, tail);
    last = count;
    count = next;
    cur = after;
  }

  void commit_scalars(char* after, unsigned fields) noexcept {
    const auto next = count + 1 + fields * 2;
    commit(after, next, next - 1, fields);
  }
};

inline constexpr std::size_t kStackCap = 128;

// Only the UTF-8 indexed loop keeps a document-local cache.
// Nodes refer to the original wire bytes until the DOM is published.
// Store indices so growing the node slab cannot invalidate an entry.
struct RepeatedObjects {
  using Node = ::hosq::detail::DomNode;
  static constexpr auto kNone = ::hosq::detail::kDomNullIdx;
  static constexpr unsigned kMinBytes = 128;
  static constexpr unsigned kMissLimit = 64;

  struct Entry {
    std::uint32_t pos, bytes, root, count, depth;
  };

  std::array<Entry, 128> entries{};
  std::array<std::uint32_t, kStackCap> starts;
  std::array<std::uint32_t, kStackCap> misses{};
  std::size_t budget;

  // Each start is written on container entry before its matching exit.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  explicit RepeatedObjects(std::size_t size) : budget(4 * size) {}

  // Samples only select a candidate. Always verify the entire object.
  auto slot(const char* p, unsigned depth) noexcept -> Entry& {
    std::uint64_t a{}, b{};
    std::memcpy(&a, p + 12, 8);
    std::memcpy(&b, p + 48, 8);
    return entries[((a ^ b ^ depth) * 0x9e3779b185ebca87ULL) >> 57];
  }

  void remember(const char* base, std::uint32_t end, unsigned depth, std::uint32_t root,
                std::uint32_t count) noexcept {
    const auto pos = starts[depth];
    if (misses[depth] < kMissLimit && end - pos >= kMinBytes)
      slot(base + pos, depth) = {
          .pos = pos, .bytes = end - pos, .root = root, .count = count, .depth = depth};
  }

#if HOSQ_X86_AVX2_AVAILABLE
  HOSQ_TARGET_AVX2 static auto relocate_pairs(Node* to, const Node* from, unsigned n, unsigned bytes,
                                              unsigned delta) noexcept -> unsigned {
    static_assert(sizeof(Node) == 16 && offsetof(Node, next_sibling) == 4 &&
                  offsetof(Node, index) == 12);
    using K = DomKind;
    const auto node = _mm256_set1_epi32(std::bit_cast<int>(delta));
    const auto wire = _mm256_set1_epi32(std::bit_cast<int>(bytes));
    const auto none = _mm256_set1_epi32(-1);
    unsigned i = 0;
    for (; i + 2 <= n; i += 2) {
      __m256i x;
      std::memcpy(&x, from + i, sizeof(x));
      auto k = _mm256_and_si256(_mm256_shuffle_epi32(x, 0), _mm256_set1_epi32(255));
      auto str = _mm256_cmpeq_epi32(k, _mm256_set1_epi32(static_cast<int>(K::String)));
      auto group =
          _mm256_or_si256(_mm256_cmpeq_epi32(k, _mm256_set1_epi32(static_cast<int>(K::Array))),
                          _mm256_cmpeq_epi32(k, _mm256_set1_epi32(static_cast<int>(K::Object))));
      auto count = _mm256_shuffle_epi32(x, 0xaa);
      group = _mm256_andnot_si256(_mm256_cmpeq_epi32(count, _mm256_setzero_si256()), group);
      auto move = _mm256_or_si256(_mm256_and_si256(str, wire), _mm256_and_si256(group, node));
      auto add = _mm256_blend_epi32(_mm256_setzero_si256(), move, 0x88);
      add = _mm256_blend_epi32(add, _mm256_andnot_si256(_mm256_cmpeq_epi32(x, none), node), 0x22);
      auto y = _mm256_add_epi32(x, add);
      std::memcpy(to + i, &y, sizeof(y));
    }
    return i;
  }
#endif
  static HOSQ_ALWAYS_INLINE void relocate(Node* nodes, std::uint32_t out, const Entry& old,
                                          std::uint32_t byte_delta) noexcept {
    // Source and destination are disjoint. Relocate siblings, string
    // offsets and first-child indices, preserving numeric payloads,
    // null links and relative tail distances. Deferred strings point
    // to their own copy of the wire bytes.
    const auto node_delta = out - old.root;

    unsigned i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    static_assert(sizeof(Node) == 16 && offsetof(Node, kind) == 0 &&
                  offsetof(Node, next_sibling) == 4 && offsetof(Node, index) == 12);
    for (; i + 4 <= old.count; i += 4) {
      std::array<std::uint32_t, 16> words{};
      std::memcpy(words.data(), nodes + old.root + i, 4 * sizeof(Node));
      auto x = vld4q_u32(words.data());
      auto kind = vandq_u32(x.val[0], vdupq_n_u32(255));
      auto str = vceqq_u32(kind, vdupq_n_u32(static_cast<unsigned>(DomKind::String)));
      auto group = vorrq_u32(vceqq_u32(kind, vdupq_n_u32(static_cast<unsigned>(DomKind::Array))),
                             vceqq_u32(kind, vdupq_n_u32(static_cast<unsigned>(DomKind::Object))));
      auto move = vbslq_u32(str, vdupq_n_u32(byte_delta), vandq_u32(group, vdupq_n_u32(node_delta)));
      x.val[3] = vaddq_u32(x.val[3], vbicq_u32(move, vceqq_u32(x.val[3], vdupq_n_u32(kNone))));
      x.val[1] = vaddq_u32(
          x.val[1], vbicq_u32(vdupq_n_u32(node_delta), vceqq_u32(x.val[1], vdupq_n_u32(kNone))));
      vst4q_u32(words.data(), x);
      std::memcpy(nodes + out + i, words.data(), 4 * sizeof(Node));
    }
#elif HOSQ_X86_AVX2_AVAILABLE
    if (::hosq::detail::cpu_supports_avx2())
      i = relocate_pairs(nodes + out, nodes + old.root, old.count, byte_delta, node_delta);
#endif
    for (; i < old.count; ++i) {
      auto n = nodes[old.root + i];
      if (n.next_sibling != kNone) n.next_sibling += node_delta;
      if (n.kind == DomKind::String) n.index += byte_delta;
      if ((n.kind == DomKind::Array || n.kind == DomKind::Object) && n.count) n.index += node_delta;
      nodes[out + i] = n;
    }

    // The original may have ended its parent. This parent will clear
    // the link when it closes if this copy is also its last child.
    nodes[out].next_sibling = out + old.count;
  }

  HOSQ_ALWAYS_INLINE auto try_copy(const char* base, const char* end, char*& cur, unsigned depth,
                                   Node* nodes, std::uint32_t& out, std::uint32_t capacity) noexcept
      -> bool {
    if (misses[depth] >= kMissLimit || end - cur < kMinBytes) return false;
    ++misses[depth];
    const auto& old = slot(cur, depth);
    // Only closed objects at this depth have the same remaining depth
    // limit. Depth zero is never probed and marks an unused entry.
    if (old.depth != depth || end - cur < old.bytes || capacity - out < old.count ||
        budget < old.bytes)
      return false;
    const char* src = base + old.pos;
    if (std::memcmp(src + old.bytes - 8, cur + old.bytes - 8, 8) != 0) return false;
    // Bound the total full comparisons even for nested common prefixes.
    budget -= old.bytes;
    if (std::memcmp(src, cur, old.bytes) != 0) return false;
    misses[depth] = 0;
    relocate(nodes, out, old, static_cast<std::uint32_t>(cur - base) - old.pos);
    out += old.count;
    cur += old.bytes;
    return true;
  }
};

// Depth is a runtime limit here. Padding and frame storage have already
// been resolved into Bounded and Fixed. Whitespace selection belongs to
// the entry points, so Auto shares both loops with Compact and Pretty.
template <bool Jit, bool CheckUtf8, bool Bounded, bool CheckDuplication, bool Fixed>
struct DirectJsonDomParserImpl {
#if defined(__SSE2__) && defined(__x86_64__)
  static auto load_unaligned_16(const char* p) noexcept -> __m128i {
    __m128i value{};
    std::memcpy(&value, p, sizeof(value));
    return value;
  }
#endif
  using Node = ::hosq::detail::DomNode;
  static constexpr std::uint32_t kNone = ::hosq::detail::kDomNullIdx;

  ::hosq::detail::DomData* data{};
  char* base{};
  const char* end{};
  std::size_t max_depth{};

  std::uint32_t node_count = 0;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
  ::hosq::json::detail::DomJitBudget jit_budget{};
#endif

  // When a child closes it is always the parent's last value.
  struct Frame {
    std::uint32_t container_idx;
    std::uint32_t count;
    bool is_object;
    std::uint8_t probe_skip;
  };

  struct NodeSlab {
    Node* nodes;
    std::uint32_t capacity;
  };

  [[gnu::noinline]] auto grow_nodes_slab(std::uint32_t node_count_local) -> NodeSlab {
    static_assert(!Fixed, "fixed DOMs cannot grow the node slab");
    data->nodes.set_size_unchecked(node_count_local);
    data->nodes.grow(static_cast<std::size_t>(node_count_local) + 2);
    Node* nodes = data->nodes.data();
    return {nodes, static_cast<std::uint32_t>(data->nodes.capacity())};
  }

  HOSQ_ALWAYS_INLINE void reserve_record_nodes(Node*& nodes, std::uint32_t& capacity,
                                               std::uint32_t pos, std::uint32_t slots) {
    if (capacity - pos < slots) [[unlikely]] {
      const auto slab = grow_nodes_slab(pos);
      nodes = slab.nodes;
      capacity = slab.capacity;
    }
  }

  HOSQ_ALWAYS_INLINE auto has_bytes(const char* p, std::size_t n) const noexcept -> bool {
    if constexpr (Bounded) return std::cmp_greater_equal(end - p, n);
    return true;
  }

  HOSQ_ALWAYS_INLINE auto peek(const char* p) const noexcept -> char {
    if constexpr (Bounded) {
      if (p == end) return 0;
    }
    return *p;
  }

  HOSQ_ALWAYS_INLINE auto skip_ws_ptr(char* cur) const noexcept -> char* {
    if constexpr (std::endian::native == std::endian::little) {
      if (peek(cur) == '\n' && has_bytes(cur + 1, 8)) {
        std::uint64_t word{};
        ++cur;
        std::memcpy(&word, cur, sizeof(word));
        // Full words of indentation need no bit scan. Consume the next
        // indentation level when present, then handle any remaining whitespace.
        if (word == 0x2020202020202020ULL) {
          cur += 8;
          if (has_bytes(cur, 2) && cur[0] == ' ' && cur[1] == ' ') cur += 2;
        } else {
          cur += std::countr_zero(word ^ 0x2020202020202020ULL) / 8;
        }
      }
    }
    while (static_cast<unsigned char>(peek(cur)) <= ' ') {
      const char c = peek(cur);
      if (c != ' ' && c != '\n' && c != '\t' && c != '\r') break;
      ++cur;
    }
    return cur;
  }

  static HOSQ_ALWAYS_INLINE auto double_node(std::uint32_t next, double value,
                                             bool millionths = false) noexcept -> Node {
    Node node{
        .kind = DomKind::Double, .aux = static_cast<std::uint8_t>(millionths), .next_sibling = next};
    node.set_bits(std::bit_cast<std::uint64_t>(value));
    return node;
  }

  HOSQ_ALWAYS_INLINE auto read_real_slow(char*& wire, Node& node, std::uint32_t next) const -> bool {
    double value{};
    const char* stop = nullptr;
    if (!json::FastReader<>::try_read_binary64(wire, end, value, stop)) return false;
    wire = base + (stop - base);
    node = double_node(next, value);
    return true;
  }

  // A general number probes short decimals first. For a known floating
  // field, try the eight-digit fraction immediately. Both paths retry
  // exponents and long significands from the original cursor.
  template <bool Record>
  HOSQ_ALWAYS_INLINE auto read_fraction(char*& cur, Node& node, std::uint32_t next, const char* r,
                                        bool neg, std::uint64_t acc, std::size_t digits) const
      -> bool {
    const unsigned f0 = static_cast<unsigned char>(*r) - '0';
    if (f0 > 9) [[unlikely]]
      return false;
    std::uint64_t sig = acc * 10 + f0;
    std::size_t frac = 1;
    // A comma after a short fraction rules out an exponent or more digits.
    // Keep the same conversion and writer hint for all bounded significands.
    auto finish = [&](std::uint64_t significand, std::size_t places)
                      HOSQ_ALWAYS_INLINE_ATTR -> bool {
      const double value = static_cast<double>(significand) / json::detail::kPow10[places];
      const bool millionths = places <= 6 && acc < 4294 && value >= 0.001;
      node = double_node(next, neg ? -value : value, millionths);
      cur = base + (r - base) + places;
      return true;
    };
    if constexpr (!Record) {
      if (digits <= 12 && has_bytes(r, 4)) {
        if (r[1] == ',') return finish(sig, 1);
        const unsigned f1 = static_cast<unsigned char>(r[1]) - '0';
        const unsigned f2 = static_cast<unsigned char>(r[2]) - '0';
        if (f1 < 10) {
          if (r[2] == ',') return finish(sig * 10 + f1, 2);
          if (f2 < 10 && r[3] == ',')
            return finish(sig * 100 + static_cast<std::uint64_t>(f1 * 10) + f2, 3);
        }
      }
    }
    if constexpr (!Record && std::endian::native == std::endian::little) {
      std::uint32_t bytes{};
      if (has_bytes(r, 7)) std::memcpy(&bytes, r, sizeof(bytes));
      std::uint32_t value{};
      if (digits <= 11 && json::detail::read_four_digits(bytes, value)) {
        sig = acc * 10000 + value;
        frac = 4;
        // Six-place decimals can be converted directly from millionths.
        const unsigned d4 = static_cast<unsigned char>(r[4]) - '0';
        const unsigned d5 = static_cast<unsigned char>(r[5]) - '0';
        if (digits <= 3 && d4 < 10 && d5 < 10 &&
            (static_cast<unsigned char>(r[6]) - '0' > 9u && r[6] != 'e' && r[6] != 'E')) {
          const auto fixed = static_cast<std::uint32_t>(sig) * 100 + d4 * 10 + d5;
          const auto value6 = static_cast<double>(fixed) / 1000000.0;
          cur = base + (r - base) + 6;
          node = double_node(next, neg ? -value6 : value6, fixed >= 1000);
          return true;
        }
      }
    }
#if HOSQ_USE_FAST_FLOAT
    if ((Record || frac == 4) && has_bytes(r, 8)) {
      const char* stop = r;
      const auto block = fast_float::read8_to_u64(stop);
      if (fast_float::is_made_of_eight_digits_fast(block)) {
        double value{};
        if (!json::detail::long_fraction<Bounded>(stop, end, neg, acc, block, value))
          return read_real_slow(cur, node, next);
        cur = base + (stop - base);
        node = double_node(next, value);
        return true;
      }
    }
#endif
    const char* p = r + frac;
    while (digits + frac < 15) {
      const unsigned d = static_cast<unsigned char>(*p) - '0';
      if (d > 9) break;
      sig = sig * 10 + d;
      ++frac;
      ++p;
    }
    if (*p == 'e' || *p == 'E' || static_cast<unsigned char>(*p) - '0' <= 9u) [[unlikely]]
      return read_real_slow(cur, node, next);
    return finish(sig, frac);
  }

  // The first digit is nonzero. Consume the entire integer prefix even
  // when its magnitude does not fit, so the fallback sees the same span.
  template <bool Tree>
  HOSQ_ALWAYS_INLINE void read_integer_tail(char*& q, std::uint64_t& acc, std::size_t& digits,
                                            bool& overflow) const {
#if HOSQ_USE_FAST_FLOAT
    // Padded input permits two full groups starting at the first
    // digit. Shorter runs and overflow share the scalar tail below.
    if constexpr (Tree) {
      const auto chunk = fast_float::read8_to_u64(q - 1);
      if (fast_float::is_made_of_eight_digits_fast(chunk)) {
        acc = fast_float::parse_eight_digits_unrolled(chunk);
        q += 7;
        digits = 8;
        const auto next = fast_float::read8_to_u64(q);
        if (fast_float::is_made_of_eight_digits_fast(next)) {
          acc = acc * 100000000ULL + fast_float::parse_eight_digits_unrolled(next);
          q += 8;
          digits = 16;
        }
      }
    } else
#endif
    {
      acc = acc * 10 + (static_cast<unsigned char>(*q) - '0');
      ++digits;
      ++q;
#if HOSQ_USE_FAST_FLOAT
      // Two digits consumed. The padded input permits an eight-byte
      // load, and up to 19 decimal digits always fit in uint64_t.
      if (static_cast<unsigned char>(*q) - '0' <= 9u) {
        while (digits <= 11 && has_bytes(q, 8)) {
          const auto chunk = fast_float::read8_to_u64(q);
          if (!fast_float::is_made_of_eight_digits_fast(chunk)) {
            if constexpr (std::endian::native == std::endian::little) {
              const auto bytes = static_cast<std::uint32_t>(chunk);
              std::uint32_t value{};
              if (json::detail::read_four_digits(bytes, value)) {
                acc = acc * 10000 + value;
                digits += 4;
                q += 4;
              }
            }
            break;
          }
          acc = acc * 100000000ULL + fast_float::parse_eight_digits_unrolled(chunk);
          digits += 8;
          q += 8;
        }
      }
#endif
    }
    while (digits < 19) {
      const unsigned digit = static_cast<unsigned char>(*q) - '0';
      if (digit > 9) break;
      acc = acc * 10 + digit;
      ++digits;
      ++q;
    }
    if (digits == 19) [[unlikely]] {
      for (;;) {
        const unsigned digit = static_cast<unsigned char>(*q) - '0';
        if (digit > 9) break;
        if (acc > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
          overflow = true;
        else
          acc = acc * 10 + digit;
        ++digits;
        ++q;
      }
    }
  }

  template <bool Tree>
  HOSQ_ALWAYS_INLINE auto read_number(char*& cur, Node& node, std::uint32_t next) const -> bool {
    char* const start = cur;
    const bool neg = *cur == '-';
    char* q = cur + neg;
    const unsigned first = static_cast<unsigned char>(*q++) - '0';
    if (first > 9) [[unlikely]]
      return false;
    std::uint64_t acc = first;
    std::size_t digits = 1;
    bool overflow = false;
    if (static_cast<unsigned char>(*q) - '0' <= 9u) {
      if (first == 0) [[unlikely]]
        return false;
      read_integer_tail<Tree>(q, acc, digits, overflow);
    }
    if (*q == '.' && digits < 15)
      return read_fraction<false>(cur, node, next, q + 1, neg, acc, digits);
    if (*q == '.' || *q == 'e' || *q == 'E') return read_real_slow(cur, node, next);

    cur = q;
    constexpr auto max_signed = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (!overflow && (!neg || acc <= max_signed + 1)) [[likely]] {
      const auto kind = neg || acc <= max_signed ? DomKind::Int64 : DomKind::Uint64;
      node = Node::leaf(kind, 0, next, 0, neg ? 0ULL - acc : acc);
      return true;
    }
    double value{};
    const auto result = ::hosq::detail::number_from_chars<double, true>(start, q, value);
    if (result.ec != std::errc{} || result.ptr != q) return false;
    node = double_node(next, value);
    return true;
  }

  HOSQ_ALWAYS_INLINE auto read_short_decimal(char*& cursor, Node& node, std::uint32_t next,
                                             char close = ']') const noexcept -> bool {
    if constexpr (std::endian::native != std::endian::little) return false;
    // Optional sign, three integral digits, point, six digits, delimiter.
    if (!has_bytes(cursor, 12)) return false;
    double value{};
    std::uint32_t millionths{};
    if (!json::detail::short_decimal(cursor, value, millionths, close)) return false;
    node = double_node(next, value, millionths >= 1000);
    return true;
  }

  // Return the delimiter of the last complete number. A type mismatch or
  // a full slab leaves the next element to the regular array loop.
  struct DecimalRun {
    char* stop;
    std::uint32_t size;
  };

  [[gnu::noinline]] auto read_decimal_run(char* p, Node* nodes, std::uint32_t pos,
                                          std::uint32_t capacity) const noexcept -> DecimalRun {
    const auto first = pos;
    char* stop = p;
    while (pos < capacity && read_short_decimal(p, nodes[pos], pos + 1)) {
      ++pos;
      stop = p;
      if (*p == ']') break;
      p = skip_ws_ptr(p + 1);
    }
    return {stop, pos - first};
  }

  // Decode a complete pair into locals. Leave the cursor and the slab
  // untouched if either decimal, the comma or the closing bracket misses.
  HOSQ_ALWAYS_INLINE auto read_pair(char*& cur, Node* nodes, std::uint32_t& count,
                                    std::uint32_t capacity) const noexcept -> bool {
    // Opening bracket plus two signed decimals with their delimiters.
    if (capacity - count < 3 || !has_bytes(cur, 1 + 2 * 12)) return false;
    char* p = cur + 1;
    double x{}, y{};
    std::uint32_t a{}, b{};
    if (!json::detail::short_decimal(p, x, a, ']') || *p != ',') return false;
    ++p;
    if (!json::detail::short_decimal(p, y, b, ']') || *p != ']') return false;
    ++p;

    const auto first = count + 1;
    nodes[count] = Node{.kind = DomKind::Array, .next_sibling = count + 3, .count = 2};
    nodes[count].set_children(first, first + 1);
    nodes[first] = double_node(first + 1, x, a >= 1000);
    nodes[first + 1] = double_node(kNone, y, b >= 1000);
    count += 3;
    cur = p;
    return true;
  }

  // A small homogeneous array can be emitted without saving the parent frame.
  // Probe at most four unused node slots so a mixed or long array has bounded
  // fallback cost. Commit the cursor and node count only on the closing ']'.
  HOSQ_ALWAYS_INLINE auto read_short_decimal_array(char*& cursor, Node* nodes, std::uint32_t& count,
                                                   std::uint32_t capacity) const noexcept -> bool {
    if (read_pair(cursor, nodes, count, capacity)) return true;
    const auto first = count + 1;
    const auto limit = first + std::min(capacity - first, std::uint32_t{4});
    char* p = cursor + 1;
    for (auto index = first; index < limit; ++index) {
      if (!read_short_decimal(p, nodes[index], index + 1)) return false;
      if (*p++ == ']') {
        finish_container(nodes, DomKind::Array, count, index + 1, index - first + 1, index);
        count = index + 1;
        cursor = p;
        return true;
      }
    }
    return false;
  }

#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
  static_assert(sizeof(Node) == 16 && offsetof(Node, kind) == 0 && offsetof(Node, aux) == 1 &&
                offsetof(Node, extra) == 2 && offsetof(Node, next_sibling) == 4 &&
                offsetof(Node, count) == 8 && offsetof(Node, index) == 12);
#endif

  // ── DOM records ────────────────────────────────────────────────────────────

  // Derive member order from a complete object. Match
  // the entire wire spelling (including quote, colon, and optional space)
  // on each new row.
  template <std::size_t N>
  auto record_members(const Node* nodes, std::uint32_t root, std::array<RecordMember, N>& members,
                      bool& all_scalar) const -> unsigned {
    if constexpr (std::endian::native != std::endian::little) return 0;
    const auto size = nodes[root].count;
    if (size == 0 || size > members.size()) return 0;
    const auto byte_mask = [](unsigned bytes) -> auto {
      return bytes >= 8 ? ~std::uint64_t{} : (std::uint64_t{1} << (8 * bytes)) - 1;
    };
    all_scalar = true;
    std::uint32_t k_idx = ::hosq::detail::dom_first_child(nodes[root]);
    for (unsigned i = 0; i < size; ++i) {
      if (k_idx == kNone) return 0;
      const auto& key = nodes[k_idx];
      const std::uint32_t v_idx = key.next_sibling;
      if (v_idx == kNone) return 0;
      const auto& val = nodes[v_idx];
      const auto kind = val.kind;
      if (key.kind != DomKind::String || key.aux != kDomPlainJsonString ||
          (kind != DomKind::String && kind != DomKind::Double && kind != DomKind::Int64 &&
           kind != DomKind::Uint64 && kind != DomKind::Bool && kind != DomKind::Null &&
           kind != DomKind::Array))
        return 0;
      auto elem_kind = DomKind::Null;
      if (kind == DomKind::Array) {
        all_scalar = false;
        if (val.count > 0) {
          elem_kind = nodes[::hosq::detail::dom_first_child(val)].kind;
          if (elem_kind == DomKind::Array) return 0;
        }
      }
      const char* wire = base + key.offset() - 1;
      if (key.count == 0 || key.count > 12 || !has_bytes(wire, 16) || wire[0] != '"' ||
          wire[key.count + 1] != '"' || wire[key.count + 2] != ':')
        return 0;
      unsigned len = key.count + 3;
      if (wire[len] == ' ') ++len;
      auto& m = members[i];
      m.kind = kind;
      m.elem_kind = elem_kind;
      m.key_len = key.count;
      m.length = len;
      m.prefix_mask = byte_mask(len);
      m.suffix_mask = byte_mask(len > 8 ? len - 8 : 0);
      std::memcpy(&m.prefix, wire, 8);
      std::memcpy(&m.suffix, wire + 8, 8);
      m.prefix &= m.prefix_mask;
      m.suffix &= m.suffix_mask;
      k_idx = val.next_sibling;
    }
    return size;
  }

  // Handle 1..19 digit signed/unsigned 64-bit integers.
  HOSQ_ALWAYS_INLINE auto record_integer(char*& cur, Node& node, std::uint32_t next) const -> bool {
    if constexpr (std::endian::native != std::endian::little) return false;
    if (!has_bytes(cur, 9)) return false;
    std::uint64_t word{};
    std::memcpy(&word, cur, 8);
    const bool negative = static_cast<unsigned char>(word) == '-';
    const char* digits = cur + negative;
    // Normalize the sign lane before classifying digits. The first load then
    // determines both the value and the next input address.
    if (negative) word ^= static_cast<std::uint64_t>('-' ^ '0');
    const auto stop = json::detail::non_digit_mask(word);
    if (stop) {
      const auto n = static_cast<unsigned>(std::countr_zero(stop)) / 8;
      if (n <= negative || (n > 1U + negative && *digits == '0')) return false;
      const auto value = json::detail::swar_digits(word, n);
      node = Node{.kind = DomKind::Int64, .next_sibling = next};
      node.set_bits(negative ? 0ULL - value : value);
      cur += n;
      return true;
    }
    if (*digits == '0') return false;
    std::uint64_t value = json::detail::swar_digits(word, 8);
    const char* p = cur + 8;
    if (has_bytes(p, 8)) {
      std::uint64_t word2{};
      std::memcpy(&word2, p, sizeof(word2));
      const auto stop2 = json::detail::non_digit_mask(word2);
      const auto n2 = stop2 != 0 ? static_cast<unsigned>(std::countr_zero(stop2)) / 8 : 8U;
      if (n2 > 0) {
        value = value * json::detail::kPow10U64[n2] + json::detail::swar_digits(word2, n2);
        p += n2;
      }
      if (n2 == 8) {
        while (p < end) {
          const unsigned d = static_cast<unsigned char>(*p) - '0';
          if (d > 9) break;
          if (p - digits == 19) return false;
          value = value * 10 + d;
          ++p;
        }
      }
    }
    if (negative) {
      if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL)
        return false;
      node = Node{.kind = DomKind::Int64, .next_sibling = next};
      node.set_bits(0ULL - value);
    } else {
      const auto kind = value <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                            ? DomKind::Int64
                            : DomKind::Uint64;
      node = Node{.kind = kind, .next_sibling = next};
      node.set_bits(value);
    }
    cur = base + (p - base);
    return true;
  }

  // Test four printable ASCII bytes together. A borrow between lanes
  // can only occur after a byte already failed the range or equality test.
  static HOSQ_ALWAYS_INLINE auto plain_word(const char* p) noexcept -> bool {
    std::uint32_t w{};
    std::memcpy(&w, p, sizeof(w));
    const auto zero = [](std::uint32_t x) -> auto { return (x - 0x01010101u) & ~x; };
    return ((w | (w - 0x20202020u) | (w + 0x01010101u) | zero(w ^ 0x22222222u) |
             zero(w ^ 0x5c5c5c5cu)) &
            0x80808080u) == 0;
  }

  template <bool ProbeShort = false, bool Compact = false>
  HOSQ_ALWAYS_INLINE auto record_string(char*& cur, Node& node, std::uint32_t sibling) const
      -> bool {
    // Only the padded compact loop has both a checked opening quote and
    // a padded input. Record probes still have to check the token type.
    static_assert(!Compact || !Bounded);
    if (!Compact && peek(cur) != '"') return false;
    char* const body = cur + 1;
    const char* stop = body;
    // Repeated fields and string arrays often contain short codes. Check
    // a word and its closing quote without computing a delimiter position.
    if (ProbeShort && has_bytes(body, 5) && body[4] == '"' && plain_word(body))
      stop += 4;
    else if (has_bytes(body, 16))
      stop += json::detail::find_special_16(body);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
    namespace codec = ::hosq::detail::string_codec;
    if (stop - body == 16 && has_bytes(stop, 16)) stop += json::detail::find_special_16(stop);
    // Finish short keys and values before the long-string and UTF-8 loops.
    if constexpr (Compact) {
      if (*stop == '"') [[likely]] {
        node = Node{.kind = DomKind::String,
                    .aux = kDomPlainJsonString,
                    .next_sibling = sibling,
                    .count = static_cast<std::uint32_t>(stop - body),
                    .index = static_cast<std::uint32_t>(body - base)};
        cur = base + (stop - base) + 1;
        return true;
      }
    }
    if (stop - body == 32) {
      while (end - stop >= 64) {
        const auto a = codec::scan_plain_block(stop);
        const auto b = codec::scan_plain_block(stop + 16);
        const auto c = codec::scan_plain_block(stop + 32);
        const auto d = codec::scan_plain_block(stop + 48);
        if (codec::has_special_byte(vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d)))) break;
        stop += 64;
      }
    } else if (CheckUtf8 && stop == body && stop != end &&
               static_cast<unsigned char>(*stop) >= 0xe0u) {
      // A short run of three-byte UTF-8 code points often ends at the quote.
      for (unsigned i = 0; i < 8 && has_bytes(stop, 4); ++i) {
        std::uint32_t u{};
        std::memcpy(&u, stop, 4);
        if ((u & 0x00c0c0f0u) != 0x008080e0u) break;
        const auto range = u & 0x0000200fu;
        if (range == 0 || range == 0x0000200du) break;
        stop += 3;
      }
    }
#endif
    std::uint32_t length{};
    std::uint8_t hint = ::hosq::detail::kDomPlainJsonString;
    if (stop != end && *stop == '"') {
      length = static_cast<std::uint32_t>(stop - body);
      ++stop;
    } else {
      stop = inspect_string<CheckUtf8>(body, stop, end, length, hint);
      if (!stop) return false;
    }
    if constexpr (!Bounded) {
      if (hint == ::hosq::detail::kDomDeferredString) data->wire.restore = materialize_string;
    }
    node = Node{.kind = DomKind::String,
                .aux = hint,
                .next_sibling = sibling,
                .count = length,
                .index = static_cast<std::uint32_t>(body - base)};
    cur = base + (stop - base);
    return true;
  }

  HOSQ_ALWAYS_INLINE auto record_double(char*& wire, Node& value, std::uint32_t next) const -> bool {
    const char* p = wire;
    const bool neg = peek(p) == '-';
    p += neg;
    const unsigned first = static_cast<unsigned char>(peek(p)) - '0';
    if (first > 9u) return false;
    std::uint64_t integer = first;
    std::size_t digits = 1;
    ++p;
    if (first == 0) {
      if (static_cast<unsigned char>(*p) - '0' <= 9u) return false;
    } else {
      while (digits < 15 && static_cast<unsigned char>(*p) - '0' <= 9u) {
        integer = integer * 10 + static_cast<unsigned>(*p - '0');
        ++digits;
        ++p;
      }
    }
    if (*p == '.' && digits < 15) [[likely]]
      return read_fraction<true>(wire, value, next, p + 1, neg, integer, digits);
    if (*p != '.' && *p != 'e' && *p != 'E') return false;
    return read_real_slow(wire, value, next);
  }

  template <std::size_t N>
  // Deduce the length from the literal, including its terminator.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  HOSQ_ALWAYS_INLINE auto consume_literal(char*& p, const char (&word)[N]) const -> bool {
    constexpr auto length = N - 1;
    if (!has_bytes(p, length) || std::memcmp(p, &word[0], length) != 0) return false;
    p += length;
    return true;
  }

  auto record_literal(char*& cursor, Node& node, std::uint32_t next, DomKind kind) const -> bool {
    bool is_true = false;
    unsigned length = 4;
    if (kind == DomKind::Null) {
      if (!has_bytes(cursor, 4) || std::memcmp(cursor, "null", 4) != 0) return false;
    } else if (peek(cursor) == 't') {
      if (!has_bytes(cursor, 4) || std::memcmp(cursor + 1, "rue", 3) != 0) return false;
      is_true = true;
    } else {
      if (!has_bytes(cursor, 5) || std::memcmp(cursor, "false", 5) != 0) return false;
      length = 5;
    }
    node = Node{
        .kind = kind, .aux = static_cast<std::uint8_t>(is_true), .next_sibling = next, .index = 0};
    cursor += length;
    return true;
  }

  HOSQ_ALWAYS_INLINE auto record_array(char*& wire, Node*& nodes, std::uint32_t& output_pos,
                                       std::uint32_t& capacity, DomKind& elem_kind) -> bool {
    auto pos = output_pos;
    if (peek(wire) != '[') return false;
    const std::uint32_t arr_idx = pos++;
    char* p = skip_ws_ptr(wire + 1);
    if (peek(p) == ']') {
      finish_container(nodes, DomKind::Array, arr_idx, pos, 0, kNone);
      wire = p + 1;
      output_pos = pos;
      return true;
    }
    DomKind kind = elem_kind;
    if (kind == DomKind::Null) {
      const char c = peek(p);
      if (c == '"')
        kind = DomKind::String;
      else if (c == '-' || static_cast<unsigned char>(c - '0') <= 9u) {
        // Peek ahead past digits to distinguish Int64 vs Double.
        const char* q = p + (c == '-');
        while (q < end && static_cast<unsigned char>(*q - '0') <= 9u) ++q;
        kind = (q < end && (*q == '.' || *q == 'e' || *q == 'E')) ? DomKind::Double : DomKind::Int64;
      } else {
        return false;
      }
      elem_kind = kind;
    }
    const std::uint32_t first = pos;
    auto read_many = [&]<DomKind K>() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      for (;;) {
        reserve_record_nodes(nodes, capacity, pos, 1);
        const std::uint32_t idx = pos;
        bool ok = false;
        if constexpr (K == DomKind::Int64 || K == DomKind::Uint64) {
          ok = record_integer(p, nodes[idx], idx + 1);
        } else if constexpr (K == DomKind::Double) {
          ok = record_double(p, nodes[idx], idx + 1);
        } else if constexpr (K == DomKind::String) {
          ok = record_string<true>(p, nodes[idx], idx + 1);
        } else {
          return false;
        }
        if (!ok) return false;
        ++pos;
        if (peek(p) == ',') {
          ++p;
          if (static_cast<unsigned char>(peek(p)) <= 0x20) p = skip_ws_ptr(p);
          continue;
        }
        if (static_cast<unsigned char>(peek(p)) <= 0x20) {
          p = skip_ws_ptr(p);
          if (peek(p) == ',') {
            p = skip_ws_ptr(p + 1);
            continue;
          }
        }
        return peek(p) == ']';
      }
    };
    switch (kind) {
      case DomKind::Int64:
      case DomKind::Uint64:
        if (!read_many.template operator()<DomKind::Int64>()) return false;
        break;
      case DomKind::Double:
        if (!read_many.template operator()<DomKind::Double>()) return false;
        break;
      case DomKind::String:
        if (!read_many.template operator()<DomKind::String>()) return false;
        break;
      default:
        return false;
    }
    finish_container(nodes, DomKind::Array, arr_idx, pos, pos - first, pos - 1);
    wire = p + 1;
    output_pos = pos;
    return true;
  }

  // Share the value decoder between ordered and permuted record loops.
  [[gnu::noinline]] auto read_matched_record_field(char*& wire, Node*& nodes, std::uint32_t& pos,
                                                   std::uint32_t& capacity, RecordMember& member)
      -> bool {
    reserve_record_nodes(nodes, capacity, pos, 2);
    const std::uint32_t key_idx = pos;
    const std::uint32_t val_idx = pos + 1;
    nodes[key_idx] = Node{.kind = DomKind::String,
                          .aux = kDomPlainJsonString,
                          .next_sibling = val_idx,
                          .count = member.key_len,
                          .index = static_cast<std::uint32_t>(wire + 1 - base)};
    wire += member.length;
    if (member.kind == DomKind::Array) {
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && defined(__aarch64__)
      if (member.array_kernel) {
        const auto first = val_idx + 1;
        const auto n = member.array_kernel->read(
            wire, end, base, nodes + first, first, capacity - first,
            static_cast<unsigned>(DomKind::String) | (kDomPlainJsonString << 8));
        if (n) {
          pos = first + n;
          finish_container(nodes, DomKind::Array, val_idx, pos, n, pos - 1);
          return true;
        }
      }
#endif
      pos = val_idx;
      return record_array(wire, nodes, pos, capacity, member.elem_kind);
    }
    pos = val_idx + 1;
    auto& value = nodes[val_idx];
    const auto next = pos;
    if (peek(wire) == 'n') return record_literal(wire, value, next, DomKind::Null);
    switch (member.kind) {
      case DomKind::String:
        return record_string(wire, value, next);
      case DomKind::Double:
        return record_double(wire, value, next);
      case DomKind::Int64:
      case DomKind::Uint64:
        return record_integer(wire, value, next);
      case DomKind::Bool:
        return record_literal(wire, value, next, DomKind::Bool);
      default:
        break;
    }
    // A template null can learn its first non-null scalar type.
    if (peek(wire) == '"') {
      if (!record_string(wire, value, next)) return false;
      member.kind = DomKind::String;
      return true;
    }
    if (peek(wire) == 't' || peek(wire) == 'f') {
      if (!record_literal(wire, value, next, DomKind::Bool)) return false;
      member.kind = DomKind::Bool;
      return true;
    }
    if (peek(wire) == '-' || static_cast<unsigned char>(peek(wire) - '0') <= 9u) {
      auto* integer_end = wire;
      if (record_integer(integer_end, value, next) &&
          (peek(integer_end) == ',' || peek(integer_end) == '}' ||
           static_cast<unsigned char>(peek(integer_end)) <= ' ')) {
        wire = integer_end;
        member.kind = value.kind;
        return true;
      }
      if (record_double(wire, value, next)) {
        member.kind = DomKind::Double;
        return true;
      }
    }
    return false;
  }

  static constexpr auto record_bucket(unsigned first, unsigned second) noexcept -> unsigned {
    return ((first * 5U) ^ second) & 31U;
  }

#if defined(__ARM_NEON) && defined(__AARCH64EL__)
  template <class Match>
  static HOSQ_ALWAYS_INLINE auto mask64(const char* block, Match match) noexcept -> std::uint64_t {
    // Each adjacent group of four bytes contributes four disjoint bits.
    // Pack two such nibbles per byte to retain input order.
    const auto pairs = [&](const char* p) -> uint8x16_t {
      const auto bits = vreinterpretq_u8_u32(vdupq_n_u32(0x88442211));
      return vpaddq_u8(vandq_u8(match(p), bits), vandq_u8(match(p + 16), bits));
    };
    const auto nibbles = vpaddq_u8(pairs(block), pairs(block + 32));
    return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(nibbles), 4)), 0);
  }
#endif

  // One bit per byte. Commas and braces in quoted strings are candidates too:
  // only the regular scalar decoder can confirm the end of a field.
  static auto record_delimiters(const char* block) noexcept -> std::uint64_t {
#if defined(__ARM_NEON) && defined(__AARCH64EL__)
    const auto match = [](const char* p) -> uint8x16_t {
      const auto bytes = vld1q_u8(::hosq::detail::byte_data(p));
      return vorrq_u8(vceqq_u8(bytes, vdupq_n_u8(',')), vceqq_u8(bytes, vdupq_n_u8('}')));
    };
    return mask64(block, match);
#elif defined(__SSE2__)
    const auto mask16 = [](const char* p) -> std::uint64_t {
      __m128i bytes;
      std::memcpy(&bytes, p, sizeof(bytes));
      const auto commas = _mm_cmpeq_epi8(bytes, _mm_set1_epi8(','));
      const auto braces = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('}'));
      return static_cast<unsigned>(_mm_movemask_epi8(_mm_or_si128(commas, braces)));
    };
    return mask16(block) | (mask16(block + 16) << 16) | (mask16(block + 32) << 32) |
           (mask16(block + 48) << 48);
#else
    std::uint64_t mask{};
    for (unsigned i = 0; i < 64; ++i)
      if (block[i] == ',' || block[i] == '}') mask |= std::uint64_t{1} << i;
    return mask;
#endif
  }

  // The caller guarantees 17 readable bytes including the opening quote.
  static HOSQ_ALWAYS_INLINE auto plain_record_key(const char* wire, unsigned& len) noexcept -> bool {
    if (*wire != '"') return false;
    len = static_cast<unsigned>(json::detail::find_special_16(wire + 1));
    return len <= 12 && wire[len + 1] == '"' && wire[len + 2] == ':';
  }

  // Compact rows can fall back to the full decimal reader on a miss.
  template <bool Compact = true, bool KeyMatched = false, bool NestedPermutation = false>
  HOSQ_ALWAYS_INLINE auto read_scalar_field(char*& wire, Node* nodes, std::uint32_t index,
                                            const RecordMember& member, bool single = false) const
      -> bool {
    auto key_len = member.key_len;
    auto length = member.length;
    if (!KeyMatched && !member.matches(wire)) {
      // A one-member object cannot contain a duplicate. Read its actual
      // plain key and require the closing brace before publishing the row.
      if (!single || !has_bytes(wire, 17) || !plain_record_key(wire, key_len)) return false;
      length = key_len + 3;
    }
    nodes[index] = Node{.kind = DomKind::String,
                        .aux = kDomPlainJsonString,
                        .next_sibling = index + 1,
                        .count = key_len,
                        .index = static_cast<std::uint32_t>(wire + 1 - base)};
    wire += length;
    auto& value = nodes[index + 1];
    const auto next = index + 2;
    if (member.kind == DomKind::String) return record_string<!Compact>(wire, value, next);
    if (member.kind == DomKind::Double) {
      if constexpr (Compact) return read_short_decimal(wire, value, next, '}');
      return record_double(wire, value, next);
    }
    if (member.kind == DomKind::Int64 || member.kind == DomKind::Uint64) {
      // A cheap bound keeps long integers on the word-at-a-time path.
      // The caller checks the delimiter before publishing the row.
      constexpr unsigned limit = NestedPermutation ? 4 : 1;
      const unsigned digit = static_cast<unsigned char>(peek(wire)) - '0';
      if (digit <= 9 && has_bytes(wire, limit + 1) &&
          static_cast<unsigned char>(wire[limit]) - '0' > 9u) {
        unsigned number = digit;
        unsigned n = 1;
        for (; n < limit; ++n) {
          const unsigned d = static_cast<unsigned char>(wire[n]) - '0';
          if (d > 9) break;
          if (!digit) return false;
          number = number * 10 + d;
        }
        value = Node{.kind = DomKind::Int64, .next_sibling = next};
        value.set_bits(number);
        wire += n;
        return true;
      }
      return record_integer(wire, value, next);
    }
    return record_literal(wire, value, next, member.kind);
  }

  // The caller reserves the whole object and commits it only after '}'.
  template <bool Compact = false, bool Permuted = false, bool NestedPermutation = false>
  HOSQ_ALWAYS_INLINE auto read_scalar_members(char*& wire, Node* nodes, std::uint32_t first,
                                              const RecordMember* members, unsigned size,
                                              const RecordOrder* order = nullptr) const -> bool {
    unsigned seen{};
    // In a reordered child, find candidate separators independently of
    // key lookup and value decoding. Only probe the first complete block
    // immediately after the opening brace.
    char* const block = wire;
    std::uint64_t bits{};
    if constexpr (NestedPermutation) {
      if (wire[-1] == '{' && end - wire >= 64) bits = record_delimiters(wire);
    }
    for (unsigned i = 0; i < size; ++i) {
      if (!has_bytes(wire, 16)) return false;
      unsigned m = i;
      if constexpr (Permuted) {
        m = order->select(wire, members, size);
        if (m == kNone) return false;
        seen |= 1U << m;
      }
      if (!read_scalar_field<Compact, Permuted, NestedPermutation>(wire, nodes, first + 2 * i,
                                                                   members[m], size == 1))
        return false;
      const char delimiter = i + 1 == size ? '}' : ',';
      if constexpr (NestedPermutation) {
        if (bits) {
          // A string can contain either punctuation byte. Trust the hint
          // only when the decoder ended there and the next token is valid.
          auto* stop = block + std::countr_zero(bits);
          bits &= bits - 1;
          if (wire == stop && *stop == delimiter && (i + 1 == size || peek(stop + 1) == '"')) {
            wire = stop + 1;
            continue;
          }
          bits = 0;
        }
      }
      if (peek(wire) != delimiter) {
        if constexpr (Compact) return false;
        wire = skip_ws_ptr(wire);
        if (peek(wire) != delimiter) return false;
      }
      ++wire;
      if constexpr (!Compact) {
        if (i + 1 < size && peek(wire) != '"') wire = skip_ws_ptr(wire);
      }
    }
    if constexpr (Permuted) return seen == (1U << size) - 1;
    return true;
  }

  HOSQ_ALWAYS_INLINE auto starts_compact_record(const char* p) const noexcept -> bool {
    return has_bytes(p, 2) && p[0] == ',' && p[1] == '{';
  }

  [[gnu::noinline]] auto read_permuted_records(RecordCursor& rc, const RecordMember* members,
                                               unsigned size) -> unsigned {
    auto& [cursor, nodes, count, capacity, last] = rc;
    std::array<unsigned, 32> buckets{};
    for (unsigned i = 0; i < size; ++i) {
      const auto prefix = static_cast<unsigned>(members[i].prefix);
      buckets[record_bucket(prefix >> 8, prefix >> 16)] |= 1U << i;
    }

    struct FieldSpan {
      char* start{};
      char* stop{};
      unsigned position{};
    };

#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
    static_assert(sizeof(FieldSpan) == 24 && offsetof(FieldSpan, position) == 16);
    ::hosq::json::detail::DomRowJit native_row;
    constexpr auto native_tail = decltype(native_row)::safe_tail_bytes;
    const char* const native_start = cursor;
    bool native_ready = false;
#endif
    std::array<FieldSpan, kGeneralMembers> spans{};
    unsigned rows{};
    while (starts_compact_record(cursor)) {
      reserve_record_nodes(nodes, capacity, count, 1 + 2 * size);
      char* start = cursor + 2;
      char* block = start;
      unsigned seen{};
      unsigned position{};
      while (position < size) {
        if (end - block < 64) return rows;
        auto bits = record_delimiters(block);
        while (bits && position < size) {
          char* stop = block + std::countr_zero(bits);
          bits &= bits - 1;
          if (stop - start < 4 || !has_bytes(start, 16) ||
              *stop != (position + 1 == size ? '}' : ','))
            return rows;
          auto candidates = buckets[record_bucket(static_cast<unsigned char>(start[1]),
                                                  static_cast<unsigned char>(start[2]))];
          // Only colliding prefixes need full comparisons in this pass.
          while (candidates && !std::has_single_bit(candidates) &&
                 !members[std::countr_zero(candidates)].matches(start))
            candidates &= candidates - 1;
          if (!candidates) return rows;
          const auto member = std::countr_zero(candidates);
          seen |= 1U << member;
          spans[member] = {.start = start, .stop = stop, .position = position++};
          start = stop + 1;
        }
        block += 64;
      }
      if (seen != (1U << size) - 1) return rows;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
      if (Jit && native_row.worthwhile(rows, native_start, cursor, end)) {
        native_ready = native_row.prepare(jit_budget, members, size, kDomPlainJsonString, true);
      }
      if (native_ready && end - cursor >= native_tail &&
          native_row.try_row(spans.data(), end - native_tail, nodes + count + 1, count + 2, base)) {
        rc.commit_scalars(start, size);
        ++rows;
        continue;
      }
#endif
      // Decode in a stable type order, storing key/value siblings in wire order.
      for (unsigned i = 0; i < size; ++i) {
        const auto& span = spans[i];
        auto* wire = span.start;
        if (span.stop - wire <= static_cast<std::ptrdiff_t>(members[i].length) ||
            !read_scalar_field(wire, nodes, count + 1 + 2 * span.position, members[i]) ||
            wire != span.stop)
          return rows;
      }
      rc.commit_scalars(start, size);
      ++rows;
    }
    return rows;
  }

  // Consume each key and its value together. Only publish complete rows so a
  // schema mismatch can resume from the last committed cursor.
  [[gnu::noinline]] auto read_permuted_mixed_records(RecordCursor& rc, RecordMember* members,
                                                     unsigned size) -> unsigned {
    auto& [cursor, nodes, count, capacity, last] = rc;

    struct alignas(64) Bucket {
      RecordMember member{};
      unsigned bit{};
      unsigned others{};
      unsigned previous_width{};
    };

    std::array<Bucket, 32> buckets{};
    for (unsigned i = 0; i < size; ++i) {
      const auto prefix = static_cast<unsigned>(members[i].prefix);
      auto& bucket = buckets[record_bucket(prefix >> 8, prefix >> 16)];
      if (bucket.bit)
        bucket.others |= 1U << i;
      else {
        bucket.member = members[i];
        bucket.bit = 1U << i;
      }
    }
    unsigned rows = 0;
    while (starts_compact_record(cursor)) {
      char* wire = cursor + 2;
      reserve_record_nodes(nodes, capacity, count, 3);
      auto pos = count + 1;
      std::uint32_t last_value{};
      unsigned seen{};
      Bucket* predicted = nullptr;
      for (unsigned field = 0; field < size; ++field) {
        if (!has_bytes(wire, 16)) return rows;
        auto select_bucket = [&](const char* p) -> Bucket* {
          return &buckets[record_bucket(static_cast<unsigned char>(p[1]),
                                        static_cast<unsigned char>(p[2]))];
        };
        RecordMember* member{};
        unsigned bit{};
        Bucket* bucket = predicted;
        if (bucket && bucket->bit && bucket->member.matches(wire)) {
          member = &bucket->member;
          bit = bucket->bit;
        } else {
          bucket = select_bucket(wire);
          member = &bucket->member;
          bit = bucket->bit;
          if (!bit) return rows;
          if (!member->matches(wire)) {
            auto others = bucket->others;
            while (true) {
              if (!others) return rows;
              bit = others & (0U - others);
              member = &members[std::countr_zero(bit)];
              others ^= bit;
              if (member->matches(wire)) break;
            }
          }
        }
        // Use the last observed width to look up the next candidate while the
        // current value is decoded. Only the real cursor can confirm a match.
        const char* field_start = wire;
        predicted = nullptr;
        if (std::cmp_less_equal(bucket->previous_width, end - wire - 3))
          predicted = select_bucket(wire + bucket->previous_width);
        seen |= bit;
        last_value = pos + 1;
        if (!read_matched_record_field(wire, nodes, pos, capacity, *member)) return rows;
        if (peek(wire) != (field + 1 == size ? '}' : ',')) return rows;
        ++wire;
        bucket->previous_width = static_cast<unsigned>(wire - field_start);
      }
      if (seen != (1U << size) - 1) return rows;
      rc.commit(wire, pos, last_value, size);
      ++rows;
    }
    return rows;
  }

#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
  // Commit complete compact scalar objects in wire order. The kernel assigns
  // each recognized spelling a distinct bit, and the ordinary spelling check
  // handles unrecognized keys. An escaped key or a scalar outside this path
  // leaves the row for the regular reader.
  template <bool Training, bool Predict = false>
  [[gnu::noinline]] auto read_adaptive_scalar_records(RecordCursor& rc,
                                                      ::hosq::json::detail::DomKeyJit& keys)
      -> unsigned {
    unsigned rows{};
    while (end - rc.cur >= 2 && rc.cur[0] == ',' && rc.cur[1] == '{') {
      constexpr unsigned max_fields = kGeneralMembers;
      reserve_record_nodes(rc.nodes, rc.capacity, rc.count, 1 + max_fields * 2);
      char* wire = rc.cur + 2;
      const auto first = rc.count + 1;
      unsigned unknown{};
      unsigned seen{};
      for (unsigned i = 0; i < max_fields; ++i) {
        if (end - wire < 17) return rows;
        unsigned field{};
        if constexpr (Predict)
          field = keys.predict(wire, i);
        else if constexpr (!Training)
          field = keys.match(wire);
        unsigned len{};
        auto* const nodes = rc.nodes;
        const auto index = first + i * 2;
        if (field == 0) {
          if (!plain_record_key(wire, len)) return rows;
          for (auto pending = unknown; pending != 0; pending &= pending - 1) {
            const auto& key = nodes[first + 2 * std::countr_zero(pending)];
            if (key.count == len && std::memcmp(base + key.offset(), wire + 1, len) == 0)
              return rows;
          }
          unknown |= 1U << i;
          if constexpr (Training) keys.observe(wire, len + 3, i);
        } else {
          len = (field & 15) - 3;
          const auto bit = 1U << (field >> 4);
          if (seen & bit) return rows;
          seen |= bit;
        }
        nodes[index] = Node{.kind = DomKind::String,
                            .aux = kDomPlainJsonString,
                            .next_sibling = index + 1,
                            .count = len,
                            .index = static_cast<std::uint32_t>(wire + 1 - base)};
        wire += len + 3;
        auto& value = nodes[index + 1];
        const auto next = index + 2;
        const auto c = static_cast<unsigned char>(*wire);
        if (c - '0' <= 9u || c == '-') {
          // A fixed digit run lets the next key load start independently
          // of the numeric reduction. The general path handles signs,
          // other widths, leading zeros and the bounded tail.
          // A three-digit final value also has a comma at offset 4.
          if (has_bytes(wire, 5) && static_cast<unsigned>(wire[3] - '0') < 10u &&
              (wire[4] == ',' || wire[4] == '}') && static_cast<unsigned>(c - '1') < 9u) {
            std::uint32_t digits;
            std::memcpy(&digits, wire, 4);
            std::uint32_t number;
            if (!json::detail::read_four_digits(digits, number)) return rows;
            value = Node{.kind = DomKind::Int64, .next_sibling = next};
            value.set_bits(number);
            wire += 4;
          } else if (!record_integer(wire, value, next)) {
            return rows;
          }
        } else if (c == '"') {
          if (!record_string(wire, value, next)) return rows;
        } else if (c == 't' || c == 'f') {
          if (!record_literal(wire, value, next, DomKind::Bool)) return rows;
        } else if (c == 'n') {
          if (!record_literal(wire, value, next, DomKind::Null)) return rows;
        } else {
          return rows;
        }
        const auto sep = peek(wire);
        if (sep == '}') {
          rc.commit_scalars(wire + 1, i + 1);
          ++rows;
          if constexpr (Training) {
            if (rows == keys.training_rows) return rows;
          }
          break;
        }
        if (sep != ',' || i + 1 == max_fields) return rows;
        ++wire;
      }
    }
    return rows;
  }
#endif

  // Only complete rows are committed by read_records. Temporarily turn the
  // last 16 bytes into a sentinel for its wide loads. Resume at the first
  // unfinished row with the original bytes and the bounded document loop.
  [[gnu::noinline]] auto read_record_prefix(RecordCursor& rc) -> unsigned {
    if (end - rc.cur < 64) return 0;

    // A local scope guard restores the borrowed bytes on every return.
    // NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
    struct Tail {
      char* ptr;
      std::array<char, 16> saved;

      ~Tail() { std::memcpy(ptr, saved.data(), saved.size()); }
    } tail{rc.cur + (end - rc.cur - 16), {}};

    std::memcpy(tail.saved.data(), tail.ptr, tail.saved.size());
    std::memset(tail.ptr, 0, tail.saved.size());
    DirectJsonDomParserImpl<Jit, CheckUtf8, false, CheckDuplication, false> prefix{
        .data = data, .base = base, .end = tail.ptr, .max_depth = max_depth};
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
    prefix.jit_budget = jit_budget;
    const auto rows = prefix.read_records(rc);
    jit_budget = prefix.jit_budget;
    return rows;
#else
    return prefix.read_records(rc);
#endif
  }

  // Keep training and executable mappings out of the document scanner.
  [[gnu::noinline]] auto read_records(RecordCursor& rc) -> unsigned {
    const auto width = rc.nodes[rc.last].count;
    const auto rows = width <= kGeneralMembers   ? read_fixed_records(rc)
                      : width <= kOrderedMembers ? read_ordered_records(rc)
                                                 : 0u;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
    if (Jit && end - rc.cur >= 2 && rc.cur[0] == ',' && rc.cur[1] == '{' &&
        ::hosq::json::detail::DomKeyJit::worthwhile(rc.cur, static_cast<std::size_t>(end - rc.cur)))
      return rows + read_changing_records(rc);
#endif
    return rows;
  }

#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
  [[gnu::noinline]] auto read_changing_records(RecordCursor& rc) -> unsigned {
    if (!jit_budget.attempts) return 0;
    ::hosq::json::detail::DomKeyJit keys;
    auto rows = read_adaptive_scalar_records<true>(rc, keys);
    if (rows == keys.training_rows) {
      keys.publish(jit_budget);
      if (keys.ready()) {
        rows += keys.predictable() ? read_adaptive_scalar_records<false, true>(rc, keys)
                                   : read_adaptive_scalar_records<false>(rc, keys);
      }
    }
    return rows;
  }
#endif

  // Wider objects only need the ordered scalar loop. A mismatch resumes
  // normal parsing at the first uncommitted object.
  [[gnu::noinline]] auto read_ordered_records(RecordCursor& rc) -> unsigned {
    std::array<RecordMember, kOrderedMembers> members;
    bool all_scalar = true;
    const auto size = record_members(rc.nodes, rc.last, members, all_scalar);
    if (!size || !all_scalar) return 0;
    unsigned rows{};
    while (starts_compact_record(rc.cur)) {
      const auto slots = 1 + 2 * size;
      reserve_record_nodes(rc.nodes, rc.capacity, rc.count, slots);
      char* wire = rc.cur + 2;
      if (!read_scalar_members<true>(wire, rc.nodes, rc.count + 1, members.data(), size)) break;
      rc.commit_scalars(wire, size);
      ++rows;
    }
    return rows;
  }

  // Use the learned order until the first mismatch. From then on the
  // lookup table chooses a candidate and the full key verifies it.
  template <bool Nested>
  HOSQ_ALWAYS_INLINE auto read_reorderable_members(char*& wire, Node* nodes, std::uint32_t first,
                                                   const RecordMember* members, unsigned size,
                                                   std::optional<RecordOrder>& order) const -> bool {
    if (!order) {
      auto* start = wire;
      if (read_scalar_members(wire, nodes, first, members, size)) return true;
      order.emplace(members, size);
      wire = start;
    }
    return read_scalar_members<false, true, Nested>(wire, nodes, first, members, size, &*order);
  }

  // Scalar rows have a fixed node stride. Try the compact declaration
  // order first, then resume at the first uncommitted row.
  HOSQ_ALWAYS_INLINE auto read_scalar_records(RecordCursor& rc,
                                              std::array<RecordMember, kGeneralMembers>& members,
                                              unsigned size) -> unsigned {
    auto& [cursor, nodes, count, capacity, last] = rc;
    std::optional<RecordOrder> scalar_order;
    unsigned rows{};
    if (starts_compact_record(cursor)) {
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
      ::hosq::json::detail::DomRowJit native_row;
      constexpr auto native_tail = decltype(native_row)::safe_tail_bytes;
      const char* const native_start = cursor;
      bool native_ready = false;
#endif
      while (starts_compact_record(cursor)) {
        reserve_record_nodes(nodes, capacity, count, 1 + 2 * size);
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
        if (Jit && native_row.worthwhile(rows, native_start, cursor, end)) [[unlikely]] {
          native_ready = native_row.prepare_ordered(jit_budget, members.data(), size,
                                                    kDomPlainJsonString, nodes + last, base, cursor);
        }
        if (native_ready && end - cursor >= native_tail) [[unlikely]] {
#if defined(__aarch64__)
          static_assert(sizeof(Node) == 16);
          const unsigned stride = 1 + 2 * size;
          const unsigned limit = (capacity - count) / stride;
          const auto done = native_row.try_batch(cursor + 2, end - native_tail, nodes + count + 1,
                                                 count + 2, base, limit);
          if (done.next) {
            const auto completed = limit - static_cast<unsigned>(done.remaining);
            count += completed * stride;
            last = count - stride;
            cursor = done.next;
            rows += completed;
            // A partial batch already rejected the next row. Skip a
            // second attempt at the same input and use the C++ reader.
            if (!done.remaining || !starts_compact_record(cursor)) continue;
          }
#else
          if (auto* next = native_row.try_row(cursor + 2, end - native_tail, nodes + count + 1,
                                              count + 2, base)) {
            rc.commit_scalars(next, size);
            ++rows;
            continue;
          }
#endif
        }
#endif
        char* wire = cursor + 2;
        if (!read_scalar_members<true>(wire, nodes, count + 1, members.data(), size)) {
          rows += read_permuted_records(rc, members.data(), size);
          break;
        }
        rc.commit_scalars(wire, size);
        ++rows;
      }
    }
    // Resume at the first uncommitted row. This loop also handles compact
    // records whose decimals exceed the short decoder's six-place limit.
    for (;;) {
      if (peek(cursor) != ',') break;
      char* wire = skip_ws_ptr(cursor + 1);
      if (peek(wire) != '{') break;
      wire = skip_ws_ptr(wire + 1);
      reserve_record_nodes(nodes, capacity, count, 1 + 2 * size);
      if (!read_reorderable_members<false>(wire, nodes, count + 1, members.data(), size,
                                           scalar_order))
        return rows;
      rc.commit_scalars(wire, size);
      ++rows;
    }
    return rows;
  }

  // Infer the next row from the last complete object. A mixed layout can
  // contain one array of scalar objects in addition to plain scalar arrays.
  [[gnu::noinline]] auto read_fixed_records(RecordCursor& rc) -> unsigned {
    auto& [cursor, nodes, count, capacity, last] = rc;
    std::array<RecordMember, kGeneralMembers> members;
    bool all_scalar = true;
    const auto size = record_members(nodes, last, members, all_scalar);
    if (size == 0) return 0;
    if (all_scalar) return read_scalar_records(rc, members, size);

    std::array<RecordMember, kGeneralMembers> sub_members;
    unsigned sub_size = 0;
    int sub_field = -1;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && defined(__aarch64__)
    ::hosq::json::detail::DomArrayReaderJit array_kernel;
    bool array_selected = false;
#endif
    std::uint32_t k_idx = ::hosq::detail::dom_first_child(nodes[last]);
    for (unsigned i = 0; i < size; ++i) {
      const std::uint32_t v_idx = nodes[k_idx].next_sibling;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && defined(__aarch64__)
      if (Jit && !array_selected && members[i].kind == DomKind::Array &&
          members[i].elem_kind == DomKind::String && nodes[v_idx].count >= 8 &&
          end - cursor >= 65536 && jit_budget.attempts && cursor[0] == ',' && cursor[1] == '{') {
        array_kernel.prepare(jit_budget, nodes[v_idx + 1].count, nodes[v_idx].count);
        members[i].array_kernel = &array_kernel;
        array_selected = true;
      }
#endif
      if (members[i].kind == DomKind::Array && members[i].elem_kind == DomKind::Object) {
        if (sub_field >= 0) return 0;
        bool sub_scalar = true;
        sub_size = record_members(nodes, ::hosq::detail::dom_first_child(nodes[v_idx]), sub_members,
                                  sub_scalar);
        if (sub_size == 0 || !sub_scalar) return 0;
        sub_field = static_cast<int>(i);
      }
      k_idx = nodes[v_idx].next_sibling;
    }
    // Keep the ordered scan inline. Switch only the failing layout.
    std::optional<RecordOrder> scalar_order;
    unsigned rows{};
    if (sub_field < 0 && starts_compact_record(cursor)) {
      // Compact mixed-record arrays (scalars + nested arrays): check if the
      // next row starts with the first template key; if not, jump directly to
      // the wire-order decoder.
      if (!has_bytes(cursor + 2, 16) || !members[0].matches(cursor + 2)) {
        return read_permuted_mixed_records(rc, members.data(), size);
      }
    }
    auto read_sub_object_array = [&](char*& wire, std::uint32_t& pos) -> bool {
      if (peek(wire) != '[') return false;
      const std::uint32_t arr_idx = pos++;
      char* p = skip_ws_ptr(wire + 1);
      if (peek(p) == ']') {
        finish_container(nodes, DomKind::Array, arr_idx, pos, 0, kNone);
        wire = p + 1;
        return true;
      }
      std::uint32_t last_obj = kNone;
      std::uint32_t obj_count = 0;
      for (;;) {
        if (peek(p) != '{') return false;
        p = skip_ws_ptr(p + 1);
        reserve_record_nodes(nodes, capacity, pos, 1 + 2 * sub_size);
        if (!read_reorderable_members<true>(p, nodes, pos + 1, sub_members.data(), sub_size,
                                            scalar_order))
          return false;
        const auto row_end = pos + 1 + 2 * sub_size;
        finish_container(nodes, DomKind::Object, pos, row_end, sub_size, row_end - 1);
        last_obj = pos;
        pos = row_end;
        ++obj_count;
        p = skip_ws_ptr(p);
        if (peek(p) == ',') {
          p = skip_ws_ptr(p + 1);
          continue;
        }
        if (peek(p) != ']') return false;
        finish_container(nodes, DomKind::Array, arr_idx, pos, obj_count, last_obj);
        wire = p + 1;
        return true;
      }
    };
    std::optional<RecordOrder> parent_order;
    for (;;) {
      if (peek(cursor) != ',') break;
      char* wire = skip_ws_ptr(cursor + 1);
      if (peek(wire) != '{') break;
      wire = skip_ws_ptr(wire + 1);
      reserve_record_nodes(nodes, capacity, count, 1 + 2 * size);
      std::uint32_t pos = count + 1;
      std::uint32_t last_val_idx = pos;
      unsigned seen{};
      for (unsigned i = 0; i < size; ++i) {
        if (!has_bytes(wire, 16)) return rows;
        unsigned m = i;
        if (sub_field >= 0 && (parent_order || !members[i].matches(wire))) {
          if (!parent_order) [[unlikely]] {
            // Earlier keys already matched their original positions.
            parent_order.emplace(members.data(), size);
            seen = (1U << i) - 1;
          }
          m = parent_order->select(wire, members.data(), size);
          if (m == kNone) return rows;
          seen |= 1U << m;
        }
        last_val_idx = pos + 1;
        bool ok_field = false;
        if (std::cmp_equal(m, sub_field)) {
          reserve_record_nodes(nodes, capacity, pos, 2);
          const std::uint32_t key_idx = pos;
          const std::uint32_t val_idx = pos + 1;
          nodes[key_idx] = Node{.kind = DomKind::String,
                                .aux = kDomPlainJsonString,
                                .next_sibling = val_idx,
                                .count = members[m].key_len,
                                .index = static_cast<std::uint32_t>(wire + 1 - base)};
          wire += members[m].length;
          pos = val_idx;
          ok_field = read_sub_object_array(wire, pos);
        } else {
          ok_field = (sub_field >= 0 || members[m].matches(wire)) &&
                     read_matched_record_field(wire, nodes, pos, capacity, members[m]);
        }
        if (ok_field) wire = skip_ws_ptr(wire);
        if (!ok_field || peek(wire) != (i + 1 == size ? '}' : ',')) {
          if (sub_field < 0 && starts_compact_record(cursor))
            return rows + read_permuted_mixed_records(rc, members.data(), size);
          return rows;
        }
        ++wire;
        if (i + 1 < size) wire = skip_ws_ptr(wire);
      }
      if (parent_order && seen != (1U << size) - 1) return rows;
      rc.commit(wire, pos, last_val_idx, size);
      ++rows;
    }
    return rows;
  }

#if (defined(__ARM_NEON) && defined(__AARCH64EL__)) || (defined(__SSE2__) && defined(__x86_64__))
  // Plain ASCII or a short run of ordinary three-byte UTF-8 sequences.
  // All other spellings use the regular string decoder.
  static auto plain_map_value(const char* value, unsigned length, const char* base,
                              const char* end) noexcept -> bool {
    if (length >= 16) return false;
    if (static_cast<unsigned char>(*value) < 0x80) {
      if (end - value >= 16) return map_plain_prefix(value) == length;
      return ::hosq::detail::string_codec::find_plain_prefix_simd<true>(value, length) == length;
    }
    // Right-align whole triples at the closing quote. E1..EC take any two
    // continuation bytes; all other leads use the regular UTF-8 validator.
    if (value + length - base < 16 || length % 3 != 0) return false;
#if defined(__ARM_NEON) && defined(__AARCH64EL__)
    const auto v = vld1q_u8(::hosq::detail::byte_data(value + length - 16));
    constexpr uint8x16_t lo = {128, 0xe1, 128,  128, 0xe1, 128,  128, 0xe1,
                               128, 128,  0xe1, 128, 128,  0xe1, 128, 128};
    constexpr uint8x16_t hi = {63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63};
    constexpr uint8x16_t offsets = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    const auto bad = vcgtq_u8(vsubq_u8(v, lo), hi);
    return vmaxvq_u8(
               vandq_u8(bad, vcltq_u8(offsets, vdupq_n_u8(static_cast<std::uint8_t>(length))))) == 0;
#else
    const auto v = load_unaligned_16(value + length - 16);
    const auto lo = _mm_setr_epi8(-128, -31, -128, -128, -31, -128, -128, -31, -128, -128, -31, -128,
                                  -128, -31, -128, -128);
    const auto hi = _mm_setr_epi8(63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63, 11, 63, 63);
    const auto bad = _mm_subs_epu8(_mm_sub_epi8(v, lo), hi);
    const auto ok =
        static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(bad, _mm_setzero_si128())));
    return ((~ok & 65535u) >> (16 - length)) == 0;
#endif
  }

  static auto map_plain_prefix(const char* p) noexcept -> unsigned {
#if defined(__SSE2__) && defined(__x86_64__)
    return static_cast<unsigned>(json::detail::find_special_16(p));
#else
    namespace codec = ::hosq::detail::string_codec;
    return static_cast<unsigned>(codec::first_special_byte(codec::scan_plain_block(p)));
#endif
  }

  // Build a bounded object of plain string pairs. Uncommitted slots are
  // scratch until the closing brace. On a miss the normal object loop
  // retains the original cursor, node count and duplicate-key state.
  template <bool Nested>
  auto read_string_map(char*& cursor, Node* nodes, std::uint32_t& pos, std::uint32_t capacity,
                       std::uint32_t& count, std::uint32_t& last_value) const -> bool {
    static constexpr unsigned max_members = 128;
    [[maybe_unused]] std::conditional_t<CheckDuplication, JsonObjectKeys,
                                        ::hosq::detail::PreserveDomKeys> keys;
    char* p = cursor;
    char* block = p;
    std::uint64_t mask = 0;
    auto out = pos;
    for (unsigned members = 1; members <= max_members && capacity - out >= 2; ++members) {
      while (!mask && end - block >= 64 && block - p < 128) {
        mask = record_delimiters(block);
        block += 64;
      }
      char* sep = nullptr;
      if (mask) {
        sep = block - 64 + std::countr_zero(mask);
        mask &= mask - 1;
      } else {
        if (block - p >= 128) return false;
        sep = block;
        while (sep < end && *sep != ',' && *sep != '}') ++sep;
        if (sep == end) return false;
        block = sep + 1;
      }
      if (sep - p < 5 || *p != '"') return false;
      char* const key = p + 1;
      unsigned length{};
      if (end - key >= 16) {
        length = map_plain_prefix(key);
        if (length == 16) {
          if (end - key < 32) return false;
          length += map_plain_prefix(key + 16);
        }
      } else {
        length = static_cast<unsigned>(::hosq::detail::string_codec::find_plain_prefix_simd<true>(
            key, static_cast<std::size_t>(end - key)));
      }
      if (sep - key <= length + 1 || key[length] != '"' || key[length + 1] != ':') return false;
      auto* value = key + length + 2;
      if (*value == ' ') ++value;
      nodes[out] = Node{.kind = DomKind::String,
                        .aux = kDomPlainJsonString,
                        .next_sibling = out + 1,
                        .count = length,
                        .index = static_cast<std::uint32_t>(key - base)};
      if constexpr (CheckDuplication) {
        if (!keys.insert(nodes, {base, static_cast<std::size_t>(end - base)}, pos - 1, members - 1,
                         out))
          return false;
      }
      const auto member_value = out + 1;
      if (!Nested || *value != '{') {
        auto* close = sep;
        if (*sep == '}') {
          while (close > value &&
                 (close[-1] == ' ' || close[-1] == '\n' || close[-1] == '\t' || close[-1] == '\r'))
            --close;
        }
        if (close - value < 2 || *value != '"' || close[-1] != '"') return false;
        ++value;
        const auto size = static_cast<unsigned>(close - 1 - value);
        if (!plain_map_value(value, size, base, end)) return false;
        nodes[out + 1] = Node{.kind = DomKind::String,
                              .aux = kDomPlainJsonString,
                              .next_sibling = out + 2,
                              .count = size,
                              .index = static_cast<std::uint32_t>(value - base)};
        out += 2;
      } else if constexpr (Nested) {
        if (max_depth < 2) return false;
        auto* child = skip_ws_ptr(value + 1);
        auto child_end = out + 2;
        std::uint32_t fields{};
        std::uint32_t last_child{};
        if (!read_string_map<false>(child, nodes, child_end, capacity, fields, last_child))
          return false;
        finish_container(nodes, DomKind::Object, out + 1, child_end, fields, last_child);
        out = child_end;
        sep = skip_ws_ptr(child + 1);
        if (peek(sep) != ',' && peek(sep) != '}') return false;
        block = sep + 1;
        mask = 0;
      }
      if (*sep == '}') {
        cursor = sep;
        pos = out;
        count = members;
        last_value = member_value;
        return true;
      }
      p = skip_ws_ptr(sep + 1);
    }
    return false;
  }

  // Sample 64 bytes for repeated string values before trying
  // the string-map decoder. The decoder validates every candidate itself.
  static auto looks_like_string_map(const char* p) noexcept -> bool {
#if defined(__ARM_NEON) && defined(__AARCH64EL__)
    auto endings = [](const char* q) -> uint8x16_t {
      const auto previous = vld1q_u8(::hosq::detail::byte_data(q - 1));
      const auto current = vld1q_u8(::hosq::detail::byte_data(q));
      return vandq_u8(vceqq_u8(previous, vdupq_n_u8('"')), vceqq_u8(current, vdupq_n_u8(',')));
    };
    auto pairs =
        vaddq_u8(vaddq_u8(endings(p), endings(p + 16)), vaddq_u8(endings(p + 32), endings(p + 48)));
    return static_cast<std::uint8_t>(0 - vaddvq_u8(pairs)) >= 2;
#else
    unsigned count = 0;
    for (unsigned i = 0; i < 64; i += 16) {
      const auto before = load_unaligned_16(p + i - 1);
      const auto current = load_unaligned_16(p + i);
      const auto pairs = _mm_and_si128(_mm_cmpeq_epi8(before, _mm_set1_epi8('"')),
                                       _mm_cmpeq_epi8(current, _mm_set1_epi8(',')));
      count += std::popcount(static_cast<unsigned>(_mm_movemask_epi8(pairs)));
    }
    return count >= 2;
#endif
  }

  [[gnu::noinline]] auto try_string_maps(char*& cursor) -> bool {
    auto* p = skip_ws_ptr(cursor);
    auto* nodes = data->nodes.data();
    const auto capacity = static_cast<std::uint32_t>(data->nodes.capacity());
    std::uint32_t used = 1, count = 0, last = 0;
    if (!read_string_map<true>(p, nodes, used, capacity, count, last)) return false;
    finish_container(nodes, DomKind::Object, 0, used, count, last);
    node_count = used;
    cursor = p + 1;
    return true;
  }
#endif
  [[gnu::noinline]] auto skip_slow(char* p) const noexcept -> char* { return skip_ws_ptr(p); }

#if defined(__ARM_NEON) && defined(__AARCH64EL__) &&  \
    defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  // Use the same sparse-input and escape-density heuristic as AVX2.
  static auto prefer_index(const char* p, std::size_t n) noexcept -> bool {
    unsigned slashes = 0, quotes = 0, high = 0;
    for (unsigned j = 0; j < 8; ++j) {
      const auto* q = ::hosq::detail::byte_data(p + j * (n / 8));
      auto sc = vdupq_n_u8(0), qc = sc, hc = sc;
      for (unsigned i = 0; i < 128; i += 16) {
        const auto v = vld1q_u8(q + i);
        sc = vsubq_u8(sc, vceqq_u8(v, vdupq_n_u8(92)));
        qc = vsubq_u8(qc, vceqq_u8(v, vdupq_n_u8(34)));
        hc = vaddq_u8(hc, vshrq_n_u8(v, 7));
      }
      slashes += vaddvq_u8(sc);
      quotes += vaddvq_u8(qc);
      high += vaddvq_u8(hc);
    }
    return slashes * 2 < quotes && (high >= 16 || quotes >= 128);
  }

  // Emit one bit per quote, backslash, control or DEL while checking UTF-8.
  // A borrowed window starts with the previous vector so that a code point
  // crossing the boundary is checked by the next window.
  static constexpr std::uint32_t kWindow = 8192;
  static constexpr std::size_t kMinIndexedBytes = 65536;
  // Limit the fused copy bitmap and keep the same scan choice for
  // documents that are already padded.
  static constexpr std::size_t kMaxIndexBytes = std::size_t{128} * 1024;

  static constexpr auto index_bytes(std::size_t n) noexcept -> std::size_t {
    return (n / 64 + 2) * sizeof(std::uint64_t);
  }

  template <bool Copy>
  static auto scan_stops(char* __restrict dst, std::size_t mark, const char* src,
                         std::size_t remaining, uint8x16_t prev) noexcept -> bool {
    using V = uint8x16_t;
    const auto zero = vdupq_n_u8(0);
    V error = zero;
    constexpr auto tbl = ::hosq::detail::utf8_pair_tables();
    const auto hi = vld1q_u8(tbl[0].data()), lo = vld1q_u8(tbl[1].data()),
               next = vld1q_u8(tbl[2].data());
    auto check = [&](V v, V last) -> V {
      V one = vextq_u8(last, v, 15), two = vextq_u8(last, v, 14), three = vextq_u8(last, v, 13);
      V bad = vandq_u8(vqtbl1q_u8(hi, vshrq_n_u8(one, 4)),
                       vandq_u8(vqtbl1q_u8(lo, vandq_u8(one, vdupq_n_u8(15))),
                                vqtbl1q_u8(next, vshrq_n_u8(v, 4))));
      V more = vorrq_u8(vcgeq_u8(two, vdupq_n_u8(224)), vcgeq_u8(three, vdupq_n_u8(240)));
      return veorq_u8(bad, vandq_u8(more, vdupq_n_u8(128)));
    };
    const auto scan = [&](const char* q, std::size_t i) -> void {
      auto* p = ::hosq::detail::byte_data(q);
      V v0 = vld1q_u8(p), v1 = vld1q_u8(p + 16), v2 = vld1q_u8(p + 32), v3 = vld1q_u8(p + 48);
      if constexpr (Copy) {
        auto* d = ::hosq::detail::byte_data(dst + i);
        vst1q_u8(d, v0);
        vst1q_u8(d + 16, v1);
        vst1q_u8(d + 32, v2);
        vst1q_u8(d + 48, v3);
      }
      V high = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
      if (vmaxvq_u8(high) >= 128) {
        auto err = vorrq_u8(vorrq_u8(check(v0, prev), check(v1, v0)),
                            vorrq_u8(check(v2, v1), check(v3, v2)));
        error = vorrq_u8(error, err);
      } else
        error = vorrq_u8(error, vcgeq_u8(prev, V{255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                                                 255, 255, 255, 240, 224, 192}));
      prev = v3;
      const auto pick = [&](V v) -> V {
        constexpr V table = {0, 0, 34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 92, 0, 0, 127};
        V e = vceqq_u8(v, vqtbl1q_u8(table, vandq_u8(v, vdupq_n_u8(15))));
        return vandq_u8(vorrq_u8(vcltq_u8(v, vdupq_n_u8(32)), e),
                        vreinterpretq_u8_u32(vdupq_n_u32(0x88442211)));
      };
      auto a = vpaddq_u8(pick(v0), pick(v1)), b = vpaddq_u8(pick(v2), pick(v3));
      auto word = vshrn_n_u16(vreinterpretq_u16_u8(vpaddq_u8(a, b)), 4);
      vst1_u8(::hosq::detail::byte_data(dst + mark + i / 8), word);
    };
    auto stop = remaining & ~std::size_t{63};
    for (std::size_t i = 0; i < stop; i += 64) scan(src + i, i);
    if constexpr (!Copy) {
      if (stop == kWindow) {
        // Pad the bitmap, never the input. A full window can end
        // inside a code point. A valid container ends in ASCII.
        std::memset(dst + kWindow / 8, 0, 8);
        return !CheckUtf8 || !vmaxvq_u8(error);
      }
    }
    // Include a zero vector boundary to catch truncated code points.
    const auto left = remaining - stop;
    const char* suffix = src + stop;
    // Only the copied tail and its 16 padding bytes are read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<char, 64 + 16> scratch;
    if constexpr (Copy || Bounded) {
      char* buffer = Copy ? dst + stop : scratch.data();
      std::memcpy(buffer, suffix, left);
      std::memset(buffer + left, 0, Copy ? mark - remaining : 16);
      suffix = buffer;
    }
    for (std::size_t i = 0; i <= left; i += 16) {
      auto v = vld1q_u8(::hosq::detail::byte_data(suffix + i));
      error = vorrq_u8(error, check(v, prev));
      prev = v;
    }
    std::uint64_t tail = 0;
    for (auto i = stop; i < remaining; ++i) {
      auto b = static_cast<unsigned char>(src[i]);
      if (b < 32 || b == 34 || b == 92 || b == 127) tail |= 1ULL << (i - stop);
    }
    std::memcpy(dst + mark + stop / 8, &tail, 8);
    std::memset(dst + mark + stop / 8 + 8, 0, 8);
    return !CheckUtf8 || !vmaxvq_u8(error);
  }

  // Copy directly into the owned arena, with the full index after its padding.
  static auto build_stops(std::string& buffer, const char* src, std::size_t remaining)
      -> const std::uint64_t* {
    const auto mark = ((remaining + 16 + 7) / 8) * 8;
    const auto storage = mark + index_bytes(remaining);
    bool good = false;
    buffer.resize_and_overwrite(
        storage, [=, &good](char* __restrict dst, std::size_t) noexcept -> std::size_t {
          good = scan_stops<true>(dst, mark, src, remaining, vdupq_n_u8(0));
          return storage;
        });
    if (!good) return nullptr;
    const void* marks = buffer.data() + mark;
    return static_cast<const std::uint64_t*>(marks);
  }

  // Sample 2 KiB across large padded inputs. Use the combined density of
  // closing brackets and braces so uneven mixtures of short arrays and
  // objects still qualify. Require both kinds and some nested closes.
  // Punctuation inside strings can affect the choice, never the grammar.
  [[gnu::noinline]] static auto mixed_containers(const char* p, std::size_t n) -> bool {
    constexpr std::size_t samples = 16;
    static_assert(kMinIndexedBytes >= samples * 128);
    auto arrays = vdupq_n_u8(0), objects = arrays, nested = arrays;
    for (unsigned i = 0; i < samples; ++i) {
      const auto* q = ::hosq::detail::byte_data(p + i * (n / samples));
      for (unsigned j = 0; j < 128; j += 16) {
        const auto bytes = vld1q_u8(q + j);
        const auto a = vceqq_u8(bytes, vdupq_n_u8(']'));
        const auto o = vceqq_u8(bytes, vdupq_n_u8('}'));
        arrays = vsubq_u8(arrays, a);
        objects = vsubq_u8(objects, o);
        const auto next = vextq_u8(bytes, vdupq_n_u8(0), 1);
        nested = vsubq_u8(nested, vandq_u8(vorrq_u8(a, o), vceqq_u8(bytes, next)));
      }
    }
    const auto a = vaddlvq_u8(arrays), o = vaddlvq_u8(objects);
    return a >= 10 && o >= 10 && a + o >= 40 && vaddlvq_u8(nested) >= 4;
  }

  // Only the current window lives on the stack. The grammar advances
  // monotonically and may skip entire windows of already matched objects.
  struct StopWindow {
    std::uint32_t first = kNone;
    // Initialized because the hot lookup reads before checking the tag.
    std::array<std::uint64_t, kWindow / 64 + 2> words{};

    HOSQ_ALWAYS_INLINE auto find(const char* start, const char* finish, std::uint32_t offset)
        -> const char* {
      const auto local = offset % kWindow;
      std::uint64_t w{};
      std::memcpy(&w, ::hosq::detail::byte_data(words.data()) + local / 8, 8);
      w >>= local % 8;
      if ((offset & ~(kWindow - 1)) == first && w) [[likely]]
        return start + offset + std::countr_zero(w);
      return find_more(start, finish, offset);
    }

    [[gnu::noinline]] auto find_more(const char* start, const char* finish, std::uint32_t offset)
        -> const char* {
      const auto size = static_cast<std::size_t>(finish - start);
      while (offset < size) {
        const auto at = offset & ~(kWindow - 1);
        const auto n = std::min<std::size_t>(size - at, kWindow);
        const auto* src = start + at;
        if (at != first) {
          auto prev = at ? vld1q_u8(::hosq::detail::byte_data(src - 16)) : vdupq_n_u8(0);
          void* marks = words.data();
          if (!scan_stops<false>(static_cast<char*>(marks), 0, src, n, prev)) return nullptr;
          first = at;
        }
        if (auto* p = next_mark(words.data(), src, src + n, offset - at)) return p;
        offset = at + kWindow;
      }
      return nullptr;
    }
  };
#elif HOSQ_X86_AVX2_AVAILABLE && defined(__x86_64__) && \
    defined(__cpp_lib_string_resize_and_overwrite) &&   \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  static constexpr std::size_t kMinIndexedBytes = 65536;
  static constexpr std::size_t kMaxIndexBytes = std::size_t{128} * 1024;

  static constexpr auto index_bytes(std::size_t n) noexcept -> std::size_t {
    return (n / 64 + 2) * sizeof(std::uint64_t);
  }

  // Sampling affects only parser selection. A high escape density
  // makes indexed string decoding expensive. Prefer direct parsing for
  // sparse ASCII input as well.
  HOSQ_TARGET_AVX2 static auto prefer_index(const char* p, std::size_t n) noexcept -> bool {
    unsigned slashes = 0, quotes = 0, high = 0;
    for (std::size_t j = 0; j < 8; ++j) {
      const auto at = j * (n / 8);
      for (unsigned i = 0; i < 128; i += 32) {
        const auto x = ::hosq::detail::x86_avx2::load32(p + at + i);
        slashes += std::popcount(
            static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_set1_epi8(92)))));
        quotes += std::popcount(
            static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_set1_epi8(34)))));
        high += std::popcount(static_cast<unsigned>(_mm256_movemask_epi8(x)));
      }
    }
    return slashes * 2 < quotes && (high >= 16 || quotes >= 128);
  }

  // The caller has at least 64 KiB. Stage the boundary blocks once so
  // every interior vector can read the three previous bytes directly.
  HOSQ_TARGET_AVX2 static auto copy_stops(char* dst, char* bits, const char* src,
                                          std::size_t n) noexcept -> bool {
    using namespace ::hosq::detail::x86_avx2;
    const auto stop = n & ~std::size_t{63};
    alignas(32) std::array<char, 96> edge{};
    std::memcpy(edge.data() + 32, src, 32);
    auto prev = load32(src + 32);
    auto error =
        _mm256_or_si256(check_chunk(edge.data() + 32, load32(src)), check_chunk(src + 32, prev));
    std::memcpy(dst, src, 64);
    auto word = stop_bits(load32(src)) | (std::uint64_t{stop_bits(prev)} << 32);
    std::memcpy(bits, &word, 8);
    for (std::size_t i = 64; i < stop; i += 64) {
      const auto x = load32(src + i);
      const auto y = load32(src + i + 32);
      std::memcpy(dst + i, &x, sizeof(x));
      std::memcpy(dst + i + 32, &y, sizeof(y));
      if (_mm256_movemask_epi8(_mm256_or_si256(prev, _mm256_or_si256(x, y)))) {
        error = _mm256_or_si256(
            error, _mm256_or_si256(check_chunk(src + i, x), check_chunk(src + i + 32, y)));
      }
      prev = y;
      word = stop_bits(x) | (std::uint64_t{stop_bits(y)} << 32);
      std::memcpy(bits + i / 8, &word, 8);
    }
    // Even when n is an exact multiple of 64, verify termination.
    const auto left = n - stop;
    std::memset(edge.data() + 32, 0, 64);
    std::memcpy(edge.data() + 29, src + stop - 3, left + 3);
    const auto a = load32(edge.data() + 32);
    const auto b = load32(edge.data() + 64);
    error = _mm256_or_si256(
        error, _mm256_or_si256(check_chunk(edge.data() + 32, a), check_chunk(edge.data() + 64, b)));
    word = (stop_bits(a) | (std::uint64_t{stop_bits(b)} << 32)) & ((std::uint64_t{1} << left) - 1);
    std::memcpy(bits + stop / 8, &word, 8);
    std::memset(bits + stop / 8 + 8, 0, 8);
    std::memcpy(dst + stop, edge.data() + 32, left);
    std::memset(dst + n, 0, bits - (dst + n));
    return !CheckUtf8 || _mm256_testz_si256(error, error);
  }

  static auto build_stops(std::string& buffer, const char* src, std::size_t remaining)
      -> const std::uint64_t* {
    const auto mark = ((remaining + 23) / 8) * 8;
    const auto storage = mark + index_bytes(remaining);
    bool ok = false;
    buffer.resize_and_overwrite(storage, [&](char* dst, std::size_t) noexcept -> std::size_t {
      ok = copy_stops(dst, dst + mark, src, remaining);
      return storage;
    });
    const void* marks = buffer.data() + mark;
    return ok ? static_cast<const std::uint64_t*>(marks) : nullptr;
  }
#endif
  // ── DOM traversal ──────────────────────────────────────────────────────────

  // Tree uses the same validated windows without record or array probes.
  enum class StringScan { Direct, SmallIndex, ValidatedIndex, Window, Tree };

  // The opening delimiter is already consumed. Both storage modes parse
  // the writable bytes in place. The bounded loop needs no padding.
  template <json::WhitespaceMode Mode>
  auto parse_in_place(bool object) -> bool {
    if constexpr (Bounded) {
      // Keep the root closer as a readable last byte, including on
      // malformed documents. The diagnostic reader retains the full input.
      const auto& classes = ::hosq::json::detail::fast_byte_classes;
      while (end != base && (classes[static_cast<unsigned char>(end[-1])] & 1)) --end;
      if (end == base || end[-1] != (object ? '}' : ']')) return false;
    }
#if defined(__ARM_NEON) && defined(__AARCH64EL__) &&  \
    defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    if constexpr (Mode == ::hosq::json::WhitespaceMode::Auto) {
      // Already resident input needs no copy pass or heap bitmap. Padded
      // documents above the full-index cutoff use the direct string scanner.
      const auto n = static_cast<std::size_t>(end - base);
      if (n >= kMinIndexedBytes && (Bounded || index_bytes(n) <= kMaxIndexBytes)) {
        if constexpr (!Fixed && !Bounded && !CheckDuplication) {
          if (!::hosq::json::detail::looks_pretty(base, end) && mixed_containers(base, n)) {
            char* p = base;
            const bool ok = run_loop<false, StringScan::Tree>(p, object, nullptr);
            return finish_parse(ok, p);
          }
        }
        return parse_indexed<StringScan::Window>(object, nullptr);
      }
    }
#endif
    const std::uint64_t* string_index = nullptr;
#if defined(__ARM_NEON) && defined(__AARCH64EL__)
    // A bit marks a quote, escape, control or non-ASCII byte. Limit the
    // pre-scan to small objects. The extra word zero-pads unaligned lookups.
    constexpr std::size_t kIndexLimit = 512;
    // Only the scanned prefix and sentinel are read, both written below.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<std::uint64_t, kIndexLimit / 64 + 1> flags;
    const auto size = static_cast<std::size_t>(end - base);
    if (object && size >= 64 && size <= kIndexLimit && *base == '"') {
      const auto scan = [](const char* p) -> std::uint64_t {
        return mask64(p, ::hosq::detail::string_codec::scan_plain_block);
      };
      std::size_t i = 0;
      for (; i < size / 64; ++i) flags[i] = scan(base + i * 64);
      // Overlap the last load to stay within the unpadded source.
      if (size % 64) flags[i++] = scan(end - 64) >> (64 - size % 64);
      flags[i] = 0;
      string_index = flags.data();
    }
#endif
    char* cur = base;
    const bool ok = run<Mode>(cur, object, string_index);
    return finish_parse(ok, cur);
  }

  auto finish_parse(bool ok, char* cur) -> bool {
    if (!ok || (cur != end && skip_ws_ptr(cur) != end)) {
      data->nodes.set_size_unchecked(0);
      return false;
    }
    data->all_reachable = true;
    data->nodes.set_size_unchecked(node_count);
    data->nodes[0].next_sibling = kNone;
    return true;
  }

  template <json::WhitespaceMode Mode = json::WhitespaceMode::Auto>
  auto run(char*& cur_io, bool root_is_object, const std::uint64_t* string_index = nullptr) -> bool {
#if (defined(__ARM_NEON) && defined(__AARCH64EL__)) || (defined(__SSE2__) && defined(__x86_64__))
    // Avoid a 64-byte sample for small objects where the probe costs more
    // than it saves. Both compact and indented maps can qualify.
#if defined(__SSE2__) && defined(__x86_64__)
    constexpr auto min_map_size = 512;
#else
    constexpr auto min_map_size = 128;
#endif
    const auto size = end - cur_io;
    if (root_is_object && !string_index && size >= min_map_size &&
        looks_like_string_map(cur_io + size / 2 - 32) && try_string_maps(cur_io))
      return true;
#endif
    // cur_io follows the opening delimiter. Pick the loop once, keeping
    // arbitrary JSON whitespace valid in either loop.
    using ::hosq::json::WhitespaceMode;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    // Keep the indexed small-object path independent of the unindexed loop.
    if constexpr (!Bounded && Mode != WhitespaceMode::Pretty) {
      if (string_index &&
          (Mode != WhitespaceMode::Auto || !::hosq::json::detail::looks_pretty(cur_io, end)))
        return run_loop<false, StringScan::SmallIndex>(cur_io, root_is_object, string_index);
    }
#endif
    if constexpr (Mode == WhitespaceMode::Auto) {
      if (::hosq::json::detail::looks_pretty(cur_io, end))
        return run_loop<true, StringScan::Direct>(cur_io, root_is_object, string_index);
      return run_loop<false, StringScan::Direct>(cur_io, root_is_object, string_index);
    } else {
      constexpr bool pretty = Mode == WhitespaceMode::Pretty;
      return run_loop<pretty, StringScan::Direct>(cur_io, root_is_object, string_index);
    }
  }

  // Each bit names a quote, backslash, control byte or DEL. The last
  // mask word is zero padded, so an unaligned load can cross its end.
  static HOSQ_ALWAYS_INLINE auto next_mark(const std::uint64_t* marks, const char* start,
                                           const char* finish, std::uint32_t offset) -> const char* {
    std::size_t byte = offset / 8;
    const auto* bits = ::hosq::detail::char_data(marks);
    std::uint64_t w{};
    std::memcpy(&w, bits + byte, 8);
    w >>= offset % 8;
    if (w) [[likely]]
      return start + offset + std::countr_zero(w);
    while (!w) {
      byte += 8;
      if (byte * 8 >= static_cast<std::size_t>(finish - start)) return nullptr;
      std::memcpy(&w, bits + byte, 8);
    }
    return start + byte * 8 + std::countr_zero(w);
  }

  // Only a fused copy supplies a full bitmap. Windowed scanning validates
  // UTF-8 on demand and does not depend on how the input is owned.
  template <StringScan Scan = StringScan::ValidatedIndex>
  auto parse_indexed(bool object, const std::uint64_t* marks) -> bool {
    if constexpr (Scan == StringScan::ValidatedIndex) {
      if (!marks) return false;
    }
    char* p = base;
    // Keep the page lifetime and cleanup out of the inner parse loop.
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && \
    (defined(__aarch64__) || (defined(__x86_64__) && HOSQ_X86_AVX2_AVAILABLE))
    constexpr bool enabled = Scan == StringScan::ValidatedIndex && Jit && !CheckDuplication;

    struct Empty {};

    std::conditional_t<enabled, ::hosq::json::detail::ObjectPlans, Empty> plans;
    auto* plan = &plans;
#else
    void* plan = nullptr;
#endif
    const bool ok = ::hosq::json::detail::looks_pretty(p, end)
                        ? run_loop<true, Scan>(p, object, marks, plan)
                        : run_loop<false, Scan>(p, object, marks, plan);
    return finish_parse(ok, p);
  }

  // The bounded loop has a final closing delimiter. Only container
  // completion can consume it. Other inputs have readable padding.
  template <bool Pretty, bool Dense>
  HOSQ_ALWAYS_INLINE auto skip_space(char* p, bool before_key = false) const noexcept -> char* {
    if constexpr (Pretty) {
      if (*p == '\n') {
        ++p;
#if defined(__SSE2__) && defined(__x86_64__)
        if constexpr (Dense && !Bounded) {
          const auto b = load_unaligned_16(p);
          const auto eq = _mm_cmpeq_epi8(b, _mm_set1_epi8(' '));
          p += std::countr_zero(~static_cast<unsigned>(_mm_movemask_epi8(eq)));
        } else
#endif
          // Dense documents use the same grouped scan on descent and
          // after commas. Other layouts keep it limited to object keys.
          if (Dense || before_key) {
            if constexpr (Bounded && Dense) {
              for (;;) {
                if (!has_bytes(p, 8)) [[unlikely]]
                  return skip_slow(p);
                std::uint64_t spaces{};
                std::memcpy(&spaces, p, 8);
                if (spaces != 0x2020202020202020ULL) break;
                p += 8;
              }
            }
            // In the bounded dense loop, the last eight readable bytes
            // contain a non-space. Neither smaller load can pass that block.
            while (Dense || has_bytes(p, 4)) {
              std::uint32_t spaces{};
              std::memcpy(&spaces, p, 4);
              if (spaces != 0x20202020) break;
              p += 4;
            }
            while (Dense || has_bytes(p, 2)) {
              std::uint16_t pair{};
              std::memcpy(&pair, p, 2);
              if (pair != 0x2020) break;
              p += 2;
            }
          } else {
            if (has_bytes(p, 4) && p[0] == ' ' && p[1] == ' ') {
              p += 2;
              if (p[0] == ' ' && p[1] == ' ') p += 2;
            }
            while (*p == ' ') ++p;
          }
      }
    }
    if (static_cast<unsigned char>(*p) <= ' ') [[unlikely]]
      return skip_slow(p);
    return p;
  }

  template <class FindStop>
  HOSQ_ALWAYS_INLINE auto read_indexed_string(char*& cur, Node& node, std::uint32_t next,
                                              FindStop& find_stop) const -> bool {
    const char* body = cur + 1;
    const auto offset = static_cast<std::uint32_t>(body - base);
    const char* q = find_stop(offset);
    if (!q) return false;
    std::uint8_t hint = kDomPlainJsonString;
    std::size_t saved = 0;
    if (*q != '"') [[unlikely]] {
      while (*q != '"') {
        if (*q == '\\') {
          q = inspect_escape(q, end, saved);
          if (!q) return false;
          hint = ::hosq::detail::kDomDeferredString;
        } else if (*q == 0x7f) {
          if (hint == kDomPlainJsonString) hint = 0;
          ++q;
        } else
          return false;
        q = find_stop(static_cast<std::uint32_t>(q - base));
        if (!q) return false;
      }
      if (saved) data->wire.restore = materialize_string;
    }
    node = Node{.kind = DomKind::String,
                .aux = hint,
                .next_sibling = next,
                .count = static_cast<std::uint32_t>(q - body - saved),
                .index = offset};
    cur = base + (q - base) + 1;
    return true;
  }

#if defined(__aarch64__) && defined(__AARCH64EL__)
  template <bool Pretty>
  HOSQ_ALWAYS_INLINE auto read_padded_key(char*& cur, Node& node, std::uint32_t next) const -> bool {
    static_assert(!Bounded);
    const auto* key = cur + 1;
    // Padded input ends with 16 zero bytes. Inspect up to four
    // words and resume at the first exceptional byte.
    if (*key == '\\' || static_cast<unsigned char>(*key) >= 0x80)
      return record_string<false, !Pretty>(cur, node, next);
    const auto* stop = key;
    for (;;) {
      const auto mask = json::detail::special_mask_8(stop);
      if (mask != 0) {
        stop += std::countr_zero(mask) / 8;
        break;
      }
      stop += 8;
      if (stop - key == 32) break;
    }
    auto length = static_cast<std::uint32_t>(stop - key);
    std::uint8_t hint = kDomPlainJsonString;
    if (*stop == '"') [[likely]] {
      cur = base + (stop - base) + 1;
    } else {
      stop = inspect_string<CheckUtf8>(key, stop, end, length, hint);
      if (!stop) return false;
      if (hint == ::hosq::detail::kDomDeferredString) data->wire.restore = materialize_string;
      cur = base + (stop - base);
    }
    node = Node{.kind = DomKind::String,
                .aux = hint,
                .next_sibling = next,
                .count = length,
                .index = static_cast<std::uint32_t>(key - base)};
    return true;
  }
#endif

  // Record probes reserve speculative nodes and can publish JIT code.
  // Only a growable array of objects is eligible.
  template <bool Pretty, bool Dense>
  HOSQ_ALWAYS_INLINE auto should_probe_records(const char* cur, const Node& previous,
                                               std::uint8_t& skip) const noexcept -> bool {
    if constexpr (Dense) {
      if (!has_bytes(cur, 2) || *cur != ',' || (!Pretty && cur[1] != '{') ||
          previous.count > kOrderedMembers)
        return false;
    }
    if (!skip) return true;
    --skip;
    return false;
  }

  // The large indexed loop validates UTF-8 while building the index. Small
  // indices mark every high byte and do not need the depth-local table.
  template <bool Pretty, StringScan Scan, class Plan = void>
  auto run_loop(char*& cur_io, bool root_is_object,
                [[maybe_unused]] const std::uint64_t* string_index,
                [[maybe_unused]] Plan* plan = nullptr) -> bool {
    constexpr bool tree = Scan == StringScan::Tree;
    static_assert(!tree || (!Fixed && !Bounded && !CheckDuplication));
    // Small indexed objects and mixed trees use the ordinary element
    // loop. Probing for batches of similar rows costs more on these inputs.
    constexpr bool probe_arrays = !tree && Scan != StringScan::SmallIndex;
    constexpr bool windowed = Scan == StringScan::Window || tree;
    constexpr bool dense = windowed || Scan == StringScan::ValidatedIndex;

    struct Empty {};
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && \
    (defined(__aarch64__) || (defined(__x86_64__) && HOSQ_X86_AVX2_AVAILABLE))
    constexpr bool object_native = std::is_same_v<Plan, ::hosq::json::detail::ObjectPlans>;
    [[maybe_unused]] unsigned jit_skip = ~0u, jit_other = ~0u,
                              learn_min = ::hosq::json::detail::DomObjectJit::primary_min;
#endif
    [[maybe_unused]] auto repeated = [&]() -> auto {
      if constexpr (dense && !tree)
        return RepeatedObjects(static_cast<std::size_t>(end - base));
      else
        return Empty{};
    }();
    auto skip = [&](char* p, bool before_key = false) HOSQ_ALWAYS_INLINE_ATTR -> char* {
      return skip_space<Pretty, dense>(p, before_key);
    };
    const std::size_t depth_limit = std::min(max_depth, kStackCap);
    // Initialize only the frames reached during descent.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<Frame, kStackCap> frames;
    std::size_t sp = 0;

    char* const arena_base = base;
    const char* const arena_end = end;
    // Keep the hot cursor in registers. Only the row decoders need its
    // address, so hand them a snapshot when an object in an array closes.
    Node* nodes = data->nodes.data();
    auto capacity = static_cast<std::uint32_t>(data->nodes.capacity());
    std::uint32_t node_count_local = 0;
    char* cur = skip(cur_io);

    auto ensure_slots = [&](unsigned slots) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      if constexpr (Fixed) {
        return capacity - node_count_local >= slots;
      } else {
        reserve_record_nodes(nodes, capacity, node_count_local, slots);
        return true;
      }
    };

    auto push_leaf = [&](DomKind kind, std::uint8_t aux, std::uint32_t cnt, std::uint64_t payload)
                         HOSQ_ALWAYS_INLINE_ATTR -> void {
      nodes[node_count_local] = Node::leaf(kind, aux, node_count_local + 1, cnt, payload);
      ++node_count_local;
    };

    auto push_container = [&](DomKind kind) HOSQ_ALWAYS_INLINE_ATTR -> std::uint32_t {
      const std::uint32_t idx = node_count_local++;
      nodes[idx] = Node{.kind = kind};
      return idx;
    };

#if defined(__ARM_NEON) && defined(__AARCH64EL__) &&  \
    defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    [[maybe_unused]] std::conditional_t<windowed, StopWindow, Empty> window;
#endif
    auto find_stop = [&](std::uint32_t offset) HOSQ_ALWAYS_INLINE_ATTR -> auto {
#if defined(__ARM_NEON) && defined(__AARCH64EL__) &&  \
    defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
      if constexpr (windowed) return window.find(arena_base, arena_end, offset);
#endif
      return next_mark(string_index, arena_base, arena_end, offset);
    };

    auto parse_string = [&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      if constexpr (dense) {
        if (!read_indexed_string(cur, nodes[node_count_local], node_count_local + 1, find_stop))
          return false;
        ++node_count_local;
        return true;
      }
#if defined(__ARM_NEON) && defined(__AARCH64EL__)
      if constexpr (!Pretty) {
        if (string_index) {
          const auto* body = cur + 1;
          const auto offset = static_cast<std::uint32_t>(body - arena_base);
          std::uint64_t bits{};
          std::memcpy(&bits, ::hosq::detail::char_data(string_index) + offset / 8, 8);
          bits >>= offset % 8;
          const auto n = std::countr_zero(bits);
          if (bits && body[n] == '"') [[likely]] {
            nodes[node_count_local] = Node{.kind = DomKind::String,
                                           .aux = kDomPlainJsonString,
                                           .next_sibling = node_count_local + 1,
                                           .count = static_cast<std::uint32_t>(n),
                                           .index = offset};
            ++node_count_local;
            cur += n + 2;
            return true;
          }
        }
      }
#endif
      constexpr bool compact = !Pretty && !Bounded;
      if (!record_string<false, compact>(cur, nodes[node_count_local], node_count_local + 1))
        return false;
      ++node_count_local;
      return true;
    };

    // Active container state held in local registers.
    std::uint32_t cur_ctn = push_container(root_is_object ? DomKind::Object : DomKind::Array);
    std::uint32_t cur_last = kNone;
    std::uint32_t cur_count = 0;
    std::uint8_t probe_skip = 0;
    bool cur_is_obj = root_is_object;

    [[maybe_unused]] std::conditional_t<CheckDuplication, JsonKeyTables, Empty> keys;

    auto parse_key = [&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      [[maybe_unused]] const std::uint32_t key_idx = node_count_local;
      if (*cur != '"') [[unlikely]]
        return false;
      if constexpr (tree) {
        const auto off = static_cast<std::uint32_t>(cur + 1 - arena_base);
        const auto* q = find_stop(off);
        if (!q) return false;
        if (*q == '"' && q[1] == ':') {
          push_leaf(DomKind::String, kDomPlainJsonString, static_cast<std::uint32_t>(q - (cur + 1)),
                    off);
          cur = skip(arena_base + (q - arena_base) + 2);
          return true;
        }
      }
#if defined(__aarch64__) && defined(__AARCH64EL__)
      if constexpr (!Bounded && Scan == StringScan::Direct) {
        if (!read_padded_key<Pretty>(cur, nodes[node_count_local], node_count_local + 1))
          return false;
        ++node_count_local;
      } else
#endif
          if (!parse_string()) [[unlikely]]
        return false;
      if constexpr (CheckDuplication) {
        if (!keys.at(sp).insert(nodes,
                                {arena_base, static_cast<std::size_t>(arena_end - arena_base)},
                                cur_ctn, cur_count, key_idx))
          return false;
      }
      if constexpr (Bounded) {
        // Neither the colon nor a space can be the final byte.
        constexpr auto width = Pretty ? 2 : 1;
        if (cur[0] == ':' && (!Pretty || cur[1] == ' ') &&
            static_cast<unsigned char>(cur[width]) > ' ') [[likely]] {
          cur += width;
          return true;
        }
      }
      if (*cur != ':') [[unlikely]] {
        cur = skip(cur);
        if (*cur != ':') return false;
      }
      ++cur;
      if constexpr (Pretty) {
        if (*cur == ' ') ++cur;
      }
      cur = skip(cur);
      return true;
    };

    // Specialize the two loops so array elements never pay for key handling.
    // A parent counts its value before descending. On return it can resume
    // directly at the delimiter without revisiting the key or value.
    enum class Step { Descend, Close, Invalid };
    auto scan = [&]<bool Object>() HOSQ_ALWAYS_INLINE_ATTR -> Step {
      constexpr char close = Object ? '}' : ']';
      if (*cur == close && cur_count == 0) return Step::Close;
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && \
    (defined(__aarch64__) || (defined(__x86_64__) && HOSQ_X86_AVX2_AVAILABLE))
      if constexpr (object_native) {
        if constexpr (Object) {
          if (cur_count == jit_skip || cur_count == jit_other) [[unlikely]] {
            auto* active = cur_count == jit_skip
                               ? static_cast<::hosq::json::detail::DomObjectJit*>(plan)
                               : &plan->other;
            if (const auto hit = active->consume(
                    cur, arena_end, arena_base, string_index, nodes + node_count_local,
                    capacity - node_count_local, node_count_local, cur_count);
                hit.matched) {
              data->wire.restore = materialize_string;
              cur = hit.cur;
              const auto matched = hit.matched;
              node_count_local += 2 * matched;
              cur_count += matched;
              cur_last = node_count_local - 1;
              cur = skip(cur);
              if (*cur == '}') return Step::Close;
              if (*cur != ',') return Step::Invalid;
              cur = skip(cur + 1, true);
            } else if (!active->width()) {
              if (cur_count == jit_skip)
                jit_skip = ~0u;
              else
                jit_other = ~0u;
            }
          }
        }
      }
#endif
      for (;;) {
        // Reserve both key and value before writing an object member.
        if (!ensure_slots(Object ? 2 : 1)) [[unlikely]]
          return Step::Invalid;
        if constexpr (Object) {
          if (!parse_key()) return Step::Invalid;
        }
        cur_last = node_count_local;
        ++cur_count;
        const char c = *cur;
        if constexpr (!Object && probe_arrays) {
          if (static_cast<unsigned char>(c - '0') <= 9u && has_bytes(cur, 2) && cur[1] == ',') {
            // The padded arena permits an eight-byte lookahead. Each 16-bit
            // lane must hold one digit followed by a comma. A final value
            // always goes through the outer loop, which records cur_last.
            if constexpr (std::endian::native == std::endian::little) {
              if (has_bytes(cur, 8) && cur[3] == ',' && capacity - node_count_local >= 4) {
                std::uint64_t bytes{};
                std::memcpy(&bytes, cur, sizeof(bytes));
                constexpr std::uint64_t lanes = 0x0001000100010001ULL;
                if ((bytes & (lanes * 0xff00)) == lanes * (',' << 8) &&
                    (((bytes - lanes * '0') | (bytes + lanes * 0x46)) & (lanes * 0x80)) == 0) {
                  for (unsigned i = 0; i < 4; ++i)
                    push_leaf(DomKind::Int64, 0, 0, (bytes >> (16 * i)) & 15);
                  cur_count += 3;
                  cur = skip(cur + 8);
                  continue;
                }
              }
            }
            push_leaf(DomKind::Int64, 0, 0, static_cast<unsigned>(c - '0'));
            cur = skip(cur + 2);
            continue;
          }
#if defined(__SSE2__) && defined(__x86_64__)
          if constexpr (Pretty && !dense) {
            if (cur_count == 1 && (c == '-' || static_cast<unsigned char>(c - '0') <= 9u)) {
              const auto run = read_decimal_run(cur, nodes, node_count_local, capacity);
              if (run.size) {
                node_count_local += run.size;
                cur_last = node_count_local - 1;
                cur_count += run.size - 1;
                cur = run.stop;
                if (*cur == ']') return Step::Close;
                cur = skip(cur + 1);
                continue;
              }
            }
          }
#endif
          // Fast path for homogeneous integer arrays (e.g. sensor series).
          if (cur_count == 1 && (c == '-' || static_cast<unsigned char>(c - '0') <= 9u)) {
            char* p = cur;
            if (record_integer(p, nodes[node_count_local], node_count_local + 1) && *p == ',') {
              ++node_count_local;
              cur = skip(p + 1);
              for (;;) {
                if (!ensure_slots(1)) [[unlikely]]
                  return Step::Invalid;
                char* q = cur;
                if (!record_integer(q, nodes[node_count_local], node_count_local + 1)) break;
                const char sep = *q;
                if (sep == ',') {
                  cur_last = node_count_local++;
                  ++cur_count;
                  cur = skip(q + 1);
                  continue;
                }
                if (sep == ']' || static_cast<unsigned char>(sep) <= ' ') {
                  char* after = sep == ']' ? q : skip(q);
                  if (*after == ']') {
                    cur_last = node_count_local++;
                    ++cur_count;
                    cur = after;
                    return Step::Close;
                  }
                }
                break;
              }
              continue;
            }
          }
        }
        if (c == '-' || static_cast<unsigned char>(c - '0') <= 9u) {
          if (!read_number<tree>(cur, nodes[node_count_local], node_count_local + 1)) [[unlikely]]
            return Step::Invalid;
          ++node_count_local;
        } else if (c == '"') {
          if (!parse_string()) [[unlikely]]
            return Step::Invalid;
          if constexpr (!Object && probe_arrays) {
            // Consume two-space-indented four-byte codes with one bounds
            // check. Other layouts resume at the same comma below.
            if constexpr (Pretty) {
              while (node_count_local < capacity && has_bytes(cur, 10) &&
                     std::memcmp(cur, ",\n  \"", 5) == 0 && cur[9] == '"' && plain_word(cur + 5)) {
                push_leaf(DomKind::String, kDomPlainJsonString, 4,
                          static_cast<std::uint32_t>(cur + 5 - base));
                cur += 10;
                cur_last = node_count_local - 1;
                ++cur_count;
              }
            }
            // Consume adjacent short codes without another delimiter scan.
            // Keep cur on the comma until the whole next string is valid.
            while (node_count_local < capacity && *cur == ',') {
              auto* next = skip(cur + 1);
              if (!has_bytes(next, 6) || next[0] != '"' || next[5] != '"' || !plain_word(next + 1))
                break;
              push_leaf(DomKind::String, kDomPlainJsonString, 4,
                        static_cast<std::uint32_t>(next + 1 - base));
              cur = next + 6;
              cur_last = node_count_local - 1;
              ++cur_count;
            }
          }
        } else if (c == '{' || c == '[') {
          if constexpr (!probe_arrays) return Step::Descend;
          if (c == '{') {
            if constexpr (dense && !tree) {
              if (sp + 1 >= depth_limit ||
                  !repeated.try_copy(base, end, cur, sp + 1, nodes, node_count_local, capacity))
                return Step::Descend;
            } else {
              return Step::Descend;
            }
          } else if (sp + 1 >= depth_limit ||
                     !read_short_decimal_array(cur, nodes, node_count_local, capacity)) {
            return Step::Descend;
          }
          if constexpr (Bounded) {
            // A copied object or short array still needs a parent delimiter.
            if (cur == arena_end) return Step::Invalid;
          }
        } else if constexpr (tree) {
          const bool is_false = c == 'f';
          const bool is_true = c == 't';
          const auto* word = is_true ? "true" : (is_false ? "false" : "null");
          if (std::memcmp(cur, word, 4) != 0 || (is_false && cur[4] != 'e')) return Step::Invalid;
          cur += 4 + is_false;
          push_leaf(c == 'n' ? DomKind::Null : DomKind::Bool, is_true, 0, 0);
        } else if (c == 't') {
          if (!consume_literal(cur, "true")) return Step::Invalid;
          push_leaf(DomKind::Bool, 1, 0, 0);
        } else if (c == 'f') {
          if (!consume_literal(cur, "false")) return Step::Invalid;
          push_leaf(DomKind::Bool, 0, 0, 0);
        } else if (c == 'n') {
          if (!consume_literal(cur, "null")) return Step::Invalid;
          push_leaf(DomKind::Null, 0, 0, 0);
        } else {
          return Step::Invalid;
        }
        if (*cur != ',') {
          cur = skip(cur);
          if (*cur != ',') break;
        }
        cur = skip(cur + 1, Object);
      }
      return *cur == close ? Step::Close : Step::Invalid;
    };

    for (;;) {
      const Step step =
          cur_is_obj ? scan.template operator()<true>() : scan.template operator()<false>();
      if (step == Step::Invalid) [[unlikely]]
        return false;
      if (step == Step::Descend) {
        if (sp + 1 >= depth_limit) [[unlikely]]
          return false;
        if constexpr (dense && !tree)
          repeated.starts[sp + 1] = static_cast<std::uint32_t>(cur - base);
        frames[sp++] = {.container_idx = cur_ctn,
                        .count = cur_count,
                        .is_object = cur_is_obj,
                        .probe_skip = probe_skip};
        cur_is_obj = *cur == '{';
        cur_ctn = push_container(cur_is_obj ? DomKind::Object : DomKind::Array);
        cur_last = kNone;
        cur_count = 0;
        probe_skip = 0;
        cur = skip(cur + 1);
        continue;
      }
      for (;;) {
        ++cur;
        finish_container(nodes, cur_is_obj ? DomKind::Object : DomKind::Array, cur_ctn,
                         node_count_local, cur_count, cur_last);
        if constexpr (dense && !tree) {
          if (sp && cur_is_obj) {
            repeated.remember(base, static_cast<std::uint32_t>(cur - base), sp, cur_ctn,
                              node_count_local - cur_ctn);
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS) && \
    (defined(__aarch64__) || (defined(__x86_64__) && HOSQ_X86_AVX2_AVAILABLE))
            if constexpr (object_native) {
              if (cur_count >= learn_min) [[unlikely]] {
                if (!plan->done()) {
                  plan->observe(jit_budget, nodes, cur_ctn, cur_count, arena_base, arena_end);
                  if (plan->width()) {
                    jit_skip = plan->skip();
                    learn_min = plan->can_extend() ? plan->secondary_min : ~0u;
                  } else if (plan->done())
                    learn_min = ~0u;
                } else {
                  plan->other.observe(jit_budget, nodes, cur_ctn, cur_count, arena_base, arena_end);
                  if (plan->other.done()) learn_min = ~0u;
                  if (plan->other.width()) jit_other = plan->other.skip();
                }
              }
            }
#endif
          }
        }
        if (sp == 0) {
          node_count = node_count_local;
          cur_io = cur;
          return true;
        }
        [[maybe_unused]] const bool closed_object = cur_is_obj;
        {
          const auto& parent = frames[--sp];
          cur_last = cur_ctn;
          cur_ctn = parent.container_idx;
          cur_count = parent.count;
          cur_is_obj = parent.is_object;
          probe_skip = parent.probe_skip;
        }
        if constexpr (probe_arrays && !Fixed) {
          if (closed_object && !cur_is_obj &&
              should_probe_records<Pretty, dense>(cur, nodes[cur_last], probe_skip)) {
            RecordCursor rc{.cur = cur,
                            .nodes = nodes,
                            .count = node_count_local,
                            .capacity = capacity,
                            .last = cur_last};
            unsigned rows{};
            if constexpr (Bounded)
              rows = read_record_prefix(rc);
            else
              rows = read_records(rc);
            cur_count += rows;
            // An empty nested array in the first row can hide its element
            // type. Retry once before spacing out unsuccessful probes.
            if (!rows && cur_count >= 2) probe_skip = 31;
            cur = rc.cur;
            nodes = rc.nodes;
            node_count_local = rc.count;
            capacity = rc.capacity;
            cur_last = rc.last;
          }
        }
        if constexpr (Bounded) {
          // A child must not consume the root's closing delimiter.
          if (cur == arena_end) return false;
        }
        if (*cur != ',') cur = skip(cur);
        if (*cur == ',') {
          cur = skip(cur + 1);
          break;
        }
        if (*cur != (cur_is_obj ? '}' : ']')) return false;
      }
    }
  }
};

template <class Reader>
inline constexpr bool use_dom_jit =
#if defined(HOSQ_JSON_DOM_NATIVE_KEYS)
    Reader::options.jit;
#else
    false;
#endif

template <class Reader, bool Bounded = false, bool CheckDuplication = false, bool Fixed = false>
using DirectJsonDomParser =
    DirectJsonDomParserImpl<use_dom_jit<Reader>, ::hosq::detail::checks_utf8<Reader>, Bounded,
                            CheckDuplication, Fixed>;

// A scalar root needs exactly one slot, even for a multi-megabyte
// string. Inspect the bounded body once and defer unescaping as usual.
template <bool CheckUtf8>
inline auto read_scalar_root(::hosq::detail::DomData& data, std::span<char> root) -> bool {
  using namespace ::hosq::detail;
  std::string_view text(root.data(), root.size());
  while (!text.empty() &&
         (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n'))
    text.remove_suffix(1);
  if (text.empty()) return false;
  if (text.front() == '"') {
    const auto* const body = text.data() + 1;
    const auto* const end = text.data() + text.size();
    std::uint32_t length{};
    std::uint8_t hint{};
    if (inspect_string<CheckUtf8>(body, body, end, length, hint) != end) return false;
    data.wire.external = root;
    push_dom_leaf(data, DomKind::String, hint, length, 1);
  } else if (text == "true" || text == "false") {
    push_dom_leaf(data, DomKind::Bool, static_cast<std::uint8_t>(text.front() == 't'), 0, 0);
  } else if (text == "null") {
    push_dom_leaf(data, DomKind::Null, 0, 0, 0);
  } else if (text.find_first_of(".eE") != std::string_view::npos) {
    double value{};
    const auto* first = text.data();
    const auto* end = first + text.size();
    const auto result = hosq::json::detail::binary64_prefix(first, end, value);
    if (result.ec != std::errc{} || result.ptr != end) return false;
    push_dom_leaf(data, DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(value));
  } else {
    // Preserve the signed/unsigned boundary. The token path handles larger
    // integer magnitudes and produces the original diagnostic on failure.
    const bool neg = text.front() == '-';
    if (neg) text.remove_prefix(1);
    if (text.empty() || (text.size() > 1 && text.front() == '0')) return false;
    std::uint64_t magnitude{};
    const auto* first = text.data();
    const auto* end = first + text.size();
    const auto result = std::from_chars(first, end, magnitude);
    constexpr auto sign = std::uint64_t{1} << 63;
    if (result.ec != std::errc{} || result.ptr != end || (neg && magnitude > sign)) return false;
    push_dom_leaf(data, !neg && magnitude >= sign ? DomKind::Uint64 : DomKind::Int64, 0, 0,
                  neg ? 0 - magnitude : magnitude);
  }
  data.nodes[0].next_sibling = kDomNullIdx;
  return true;
}

}  // namespace json_dom_detail

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::borrow(Dom& dom, std::span<char> input) -> bool {
  using Access = ::hosq::detail::DomInternalAccess;
  if (dom.empty()) {
    auto& data = Access::storage(dom);
    if (borrow_into(data, input)) return true;
    data = {};
    return false;
  }
  ::hosq::detail::DomData next;
  Access::stage(dom, next);
  if (!borrow_into(next, input)) return false;
  Access::storage(dom) = std::move(next);
  return true;
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <bool Prepared>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::borrow_into(::hosq::detail::DomData& data, std::span<char> input)
    -> bool {
  if (input.empty()) return false;
  if (borrow_direct<Prepared, false>(data, input)) return true;
  BoundedReader reader;
  typename BoundedReader::state_type state{};
  return borrow_tokens<false>(data, input, reader, state);
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <bool Prepared, bool Fixed>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::borrow_direct(::hosq::detail::DomData& data, std::span<char> input)
    -> bool {
  data.wire.restore = json_dom_detail::materialize_string;
  if constexpr (Fixed) {
    if (!data.nodes.capacity()) return false;
  }
  if (::hosq::detail::use_fast_paths && input.size() < (std::size_t{1} << 31) && MaxDepth > 0 &&
      Reader::is_round_to_nearest()) {
    auto root = input;
    while (!root.empty() && (root.front() == ' ' || root.front() == '\t' || root.front() == '\r' ||
                             root.front() == '\n'))
      root = root.subspan(1);
    if (!root.empty() && root.front() != '{' && root.front() != '[')
      return json_dom_detail::read_scalar_root<CheckUtf8>(data, root);
    if constexpr (!Fixed) {
      if (!data.nodes.capacity()) {
        // Long strings can dominate the wire size. Sample four KiB per quarter
        // before reserving a large slab. Commas inside strings only bias the
        // estimate upward. The node buffer still grows for denser regions.
        bool sparse = false;
        if (input.size() >= std::size_t{1024} * 1024) {
          std::size_t commas = 0;
          for (std::size_t i = 0; i < 4 && commas < 128; ++i) {
            auto sample = input.subspan(i * (input.size() / 4), 4096);
            commas += static_cast<std::size_t>(std::count(sample.begin(), sample.end(), ','));
          }
          sparse = commas < 128;
        }
        const auto slots =
            sparse ? input.size() / 64 + 16
                   : ::hosq::detail::direct_text::node_capacity<':'>({input.data(), input.size()});
        data.nodes.reserve(slots);
      }
    }
    if (!root.empty() && (root.front() == '{' || root.front() == '[')) {
      data.wire.external = root.subspan(1);
      auto wire = data.wire.external;
      auto parse_wire = [&]<bool Bounded>(char* base) -> auto {
        using Parser =
            json_dom_detail::DirectJsonDomParser<BoundedReader, Bounded, CheckDuplication, Fixed>;
        Parser parser{.data = &data, .base = base, .end = base + wire.size(), .max_depth = MaxDepth};
        return parser.template parse_in_place<Mode>(root.front() == '{');
      };
      if constexpr (Prepared) {
        if (parse_wire.template operator()<false>(wire.data())) return true;
      } else {
        // Only small, unpadded inputs need a scratch copy. Nodes refer
        // to the caller's original bytes by offset.
        constexpr std::size_t limit = 512;
        if (wire.size() <= limit) {
          // Only the copied prefix and its 16 padding bytes are read.
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
          alignas(16) std::array<char, limit + 16> scratch;
          std::memcpy(scratch.data(), wire.data(), wire.size());
          std::memset(scratch.data() + wire.size(), 0, 16);
          if (parse_wire.template operator()<false>(scratch.data())) return true;
        } else if (parse_wire.template operator()<true>(wire.data()))
          return true;
      }
    }
  }
  return false;
}

// The token path emits exactly one node per key, scalar or container.
// It needs neither speculative node writes nor generated code.
template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
template <bool Fixed>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::borrow_tokens(::hosq::detail::DomData& data, std::span<char> input,
                                                BoundedReader& reader,
                                                typename BoundedReader::state_type& state) -> bool {
  data.wire.external = input;
  reader.reset(state, {input.data(), input.size()});
  if (!reader.next_token(state)) return false;
  std::string scratch;
  auto scalar = [&]() -> bool {
    if (reader.current_token(state).context != static_cast<std::uint8_t>(JsonTokenContext::string))
      return ::hosq::detail::append_dom_scalar(data, reader, state, scratch);
    ::hosq::detail::resolve_dom_scalar_token(reader, state);
    if (reader.error(state)) return false;
    const auto& token = reader.current_token(state);
    if (token.offset >= input.size() || token.length >= input.size() - token.offset) return false;
    const auto* first = input.data() + token.offset;
    const auto* end = first + token.length + 1;
    std::uint32_t length{};
    std::uint8_t hint{};
    if (json_dom_detail::inspect_string<CheckUtf8>(first, first, end, length, hint) != end)
      return false;
    ::hosq::detail::push_dom_leaf(data, DomKind::String, hint, length, token.offset);
    return true;
  };
  using Keys = std::conditional_t<CheckDuplication, json_dom_detail::JsonTokenKeys,
                                  ::hosq::detail::PreserveDomKeys>;
  if (!::hosq::detail::append_dom_tree<Keys, Fixed>(data, reader, state, 0, 128, scalar) ||
      !::hosq::next_token<Expect::document_end>(reader, state) ||
      reader.current_token(state).type != TokenType::End || reader.error(state))
    return false;
  return true;
}

template <std::size_t MaxDepth, hosq::json::InputPadding Padding, hosq::json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, bool CheckDuplication>
auto DecodeDom<hosq::json::FastReader<MaxDepth, Padding, Mode, StorageMode, Jit, CheckUtf8>,
               CheckDuplication>::capture(Reader& reader, typename Reader::state_type& st,
                                          std::size_t max_depth, Dom* target) -> Dom {
  if (::hosq::detail::reader_error(reader, st)) return {};

  auto fallback = [&]() -> Dom {
    ::hosq::detail::DomData data;
    if (target) ::hosq::detail::DomInternalAccess::stage(*target, data);
    std::string scratch;
    auto scalar = [&]() -> bool {
      if (reader.current_token(st).context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
        ::hosq::detail::resolve_dom_scalar_token(reader, st);
        if (reader.error(st)) return false;
        const auto& token = reader.current_token(st);
        const auto input = reader.input(st).as_string_view();
        if (token.offset > 0 && token.offset < input.size() &&
            token.length < input.size() - token.offset) {
          const char* body = input.data() + token.offset;
          const char* end = body + token.length + 1;
          std::uint32_t length{};
          std::uint8_t hint = ::hosq::detail::kDomPlainJsonString;
          if (json_dom_detail::inspect_string<CheckUtf8>(body, body, end, length, hint) == end) {
            if (hint == ::hosq::detail::kDomDeferredString) {
              data.wire.restore = json_dom_detail::materialize_string;
              const auto offset = data.append_bytes(body - 1, token.length + 2);
              ::hosq::detail::push_dom_leaf(data, DomKind::String, hint, length, offset + 1);
            } else {
              const auto offset = data.append_bytes(body, length);
              ::hosq::detail::push_dom_leaf(data, DomKind::String, hint, length, offset);
            }
            return true;
          }
        }
      }
      return ::hosq::detail::append_dom_scalar(data, reader, st, scratch);
    };
    using Keys = std::conditional_t<CheckDuplication, ::hosq::detail::DomKeySet,
                                    ::hosq::detail::PreserveDomKeys>;
    if (!::hosq::detail::append_dom_tree<Keys>(data, reader, st, 0, max_depth, scalar)) return {};
    return ::hosq::detail::DomInternalAccess::make(std::move(data));
  };

  const auto& tok = reader.current_token(st);
  const auto remaining = static_cast<std::size_t>(st.end - st.pos);
  if ((tok.type != TokenType::ObjectBegin && tok.type != TokenType::ArrayBegin) || max_depth == 0 ||
      st.ctx_size != 1 || remaining >= (std::size_t{1} << 31) || !Reader::is_round_to_nearest()) {
    return fallback();
  }

  const std::size_t eff_max_depth =
      std::min(max_depth, MaxDepth >= st.ctx_size ? MaxDepth - st.ctx_size + 1 : std::size_t{0});
  if (eff_max_depth == 0) return fallback();

  // Copy input once into the DOM arena with 16 bytes of zero-padding so
  // plain strings point directly into the arena (zero per-string copies) and
  // inner loops run without per-byte bounds checks.
  ::hosq::detail::DomData data;
  if (target) ::hosq::detail::DomInternalAccess::stage(*target, data);
  char* const base = json_dom_detail::copy_dom_input(data, st.pos, remaining);
  char* p = base;
  json_dom_detail::DirectJsonDomParser<Reader, false, CheckDuplication> parser{
      .data = &data, .base = base, .end = base + remaining, .max_depth = eff_max_depth};
  if (!parser.template run<Mode>(p, tok.type == TokenType::ObjectBegin)) return fallback();
  data.all_reachable = true;
  data.nodes.set_size_unchecked(parser.node_count);
  data.nodes[0].next_sibling = ::hosq::detail::kDomNullIdx;

  const auto consumed = static_cast<std::size_t>(p - base);
  st.pos += consumed;
  st.expect = hosq::json::JsonFastExpect::comma_delimiter;
  if (st.ctx_size > 0) --st.ctx_size;
  st.current = Token{
      .offset = static_cast<std::size_t>(st.pos - 1 - st.begin),
      .length = 1,
      .type = tok.type == TokenType::ObjectBegin ? TokenType::ObjectEnd : TokenType::ArrayEnd,
      .context = static_cast<std::uint8_t>(JsonTokenContext::none),
  };
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext

namespace hosq::json::detail {

template <class Native, class Ordinary, class Accepted>
template <class Step, class Context>
HOSQ_ALWAYS_INLINE auto NativeInputView<Native, Ordinary, Accepted>::get(Native& input, Context& ctx)
    -> type<Step, Context> {
  if constexpr (std::same_as<type<Step, Context>, Native>)
    return std::move(input);
  else
    return input.materialize(ctx);
}

}  // namespace hosq::json::detail

namespace hosq::ext {

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, StringLiteral Key, class Context>
HOSQ_COLD_NOINLINE auto
DecodeNumber<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const
    -> std::remove_cvref_t<T> {
  using ScalarInputTag = json::detail::ScalarInput<Reader>;
  ctx.reader().materialize_scalar_member(input.state(ctx));
  return (*this).template operator()<T>(ScalarInputTag{}, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeNumber<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const
    -> std::remove_cvref_t<T> {
  std::remove_cvref_t<T> value{};
  if (ctx.reader().try_read_member_number(input.state(ctx), value)) [[likely]] {
    return value;
  }
  return decode_member_fallback<T>(input, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeNumber<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    const input_type&, const Context& ctx) const -> std::remove_cvref_t<T> {
  std::remove_cvref_t<T> value{};
  ctx.reader().template read_number<T>(ctx.reader_state(), value);
  return value;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_COLD_NOINLINE auto
DecodeStringView<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const
    -> std::string_view {
  using ScalarInputTag = json::detail::ScalarInput<Reader>;
  ctx.reader().materialize_scalar_member(input.state(ctx));
  return (*this)(ScalarInputTag{}, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeStringView<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const -> std::string_view {
  std::string_view value{};
  if (ctx.reader().try_read_member_string_view(input.state(ctx), value)) [[likely]] {
    return value;
  }
  return decode_member_fallback(input, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Storage, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeStringView<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    const input_type&, const DecodeContext<Storage, Reader, Phase>& ctx) const -> std::string_view {
  auto view = input_type::materialize(ctx);
  return DecodeStringViewDefault<Reader>{}(view, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_COLD_NOINLINE auto
DecodeBoolean<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const
    -> bool {
  using ScalarInputTag = json::detail::ScalarInput<Reader>;
  ctx.reader().materialize_scalar_member(input.state(ctx));
  return (*this)(ScalarInputTag{}, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeBoolean<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    json::detail::MemberInput<Reader, Key, true> input, Context& ctx) const -> bool {
  bool value{};
  if (ctx.reader().try_read_member_boolean(input.state(ctx), value)) [[likely]] {
    return value;
  }
  return decode_member_fallback(input, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Storage, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
DecodeBoolean<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    const input_type&, DecodeContext<Storage, Reader, Phase>& ctx) const -> bool {
  auto& st = ctx.reader_state();
  const auto& tok = ctx.reader().current_token(st);
  if (tok.type == TokenType::Scalar && tok.length == unresolved_length) {
    const char* first = st.begin + tok.offset;
    const bool quoted = tok.context == static_cast<std::uint8_t>(JsonTokenContext::string);
    if (const char* end = json::detail::boolean_end(first, st.end, quoted)) {
      tok.length = static_cast<std::size_t>(end - first);
      st.pos = end + (quoted ? 1 : 0);
      return *first == 't';
    }
  }
  auto view = input_type::materialize(ctx);
  return DecodeBooleanDefault<Reader>{}(view, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Storage, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
ScanArray<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::resolved(
    const DecodeContext<Storage, Reader, Phase>& ctx) -> ArrayView {
  const auto& tok = ctx.reader().current_token(ctx.reader_state());
  if (tok.type != TokenType::ArrayBegin) [[unlikely]]
    hosq::detail::report_reader_error(
        ctx.reader(), ctx.reader_state(),
        hosq::detail::ErrorInfo{.code = ErrorCode::type_mismatch,
                                .offset = tok.offset,
                                .detail = "scan::array expected array"});
  return {};
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Storage, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto
ScanArray<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    DecodeContext<Storage, Reader, Phase>& ctx) const -> json::detail::ArrayInput<Reader> {
  (void)resolved(ctx);
  return {};
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, auto Scan, auto Number, std::size_t N>
  requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
           requires {
             typename json::detail::NumberValue<std::remove_cvref_t<decltype(Number)>>::type;
           })
template <class Storage, TryPhase Phase>
HOSQ_COLD_NOINLINE auto DecodeCollect<
    json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>, Pipeline<Scan, Number>,
    N>::decode_array_fallback(DecodeContext<Storage, Reader, Phase>& ctx) const
    -> std::array<typename Base::terminal_type, N> {
  auto view = input_type::materialize(ctx);
  return Base{}(view, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8, auto Scan, auto Number, std::size_t N>
  requires(std::same_as<std::remove_cvref_t<decltype(Scan)>, scan::detail::ScanScalar> &&
           requires {
             typename json::detail::NumberValue<std::remove_cvref_t<decltype(Number)>>::type;
           })
template <class Storage, TryPhase Phase>
HOSQ_ALWAYS_INLINE auto DecodeCollect<
    json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>, Pipeline<Scan, Number>,
    N>::operator()(const input_type&, DecodeContext<Storage, Reader, Phase>& ctx) const
    -> std::array<typename Base::terminal_type, N> {
  std::array<typename Base::terminal_type, N> values{};
  if (ctx.reader().try_read_number_array(ctx.reader_state(), values)) [[likely]]
    return values;
  return decode_array_fallback(ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <auto First, auto... Rest>
consteval auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::accepts(
    Pipeline<First, Rest...>*) -> bool {
  return std::same_as<std::remove_cvref_t<decltype(First)>, scan::detail::ScanScalar>;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, TryPhase Phase, class Value>
consteval auto EntryInput<
    json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::supports_scalar_fast_path()
    -> bool {
  using Pipe = typename Value::decoder_type;
  if constexpr (IsOwnedJsonStringPipeline<Pipe>::value) {
    return true;
  } else if constexpr (accepts(static_cast<Pipe*>(nullptr))) {
    using Ctx = DecodeContext<typename Value::storage_type, Reader, Phase>;
    using Tag = json::detail::MemberInput<Reader, Key>;
    constexpr bool use_const = Value::template decoder_const_invokable<Ctx>;
    constexpr bool accepts_tag = use_const
                                     ? Pipe::template callable_with_const_context<Ctx, Tag>()
                                     : Pipe::template callable_with_mutable_context<Ctx, Tag>();
    if constexpr (accepts_tag) {
      using ActiveContext = std::conditional_t<use_const, const Ctx, Ctx>;
      using Result = typename Pipe::template final_output_type<Tag, ActiveContext>;
      return std::same_as<Result, void>;
    }
  }
  return false;
}

// ── Typed member decoding ────────────────────────────────────────────────────

namespace json_direct_detail {

using ::hosq::detail::direct_text::PendingText;

inline void commit_text(PendingText* pending, const char* end) {
  for (auto* item = pending; item; item = item->previous) {
    auto* dst = item->body;
    if (const auto* src = ::hosq::detail::string_codec::compact_short_escapes(dst, item->size)) {
      const auto left = static_cast<std::size_t>(item->body + item->size - dst);
      json_dom_detail::restore_string(src, end, dst, left);
    }
  }
}

template <bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto read_document_string(std::string_view& out, const char*& p, const char* end,
                                             ::hosq::detail::DocumentStorage* storage,
                                             PendingText** pending = nullptr) -> bool {
  if (!storage || p >= end || *p != '"') return false;
  const char* body = p + 1;
  const char* q =
      body + ::hosq::detail::string_codec::find_plain_prefix_simd<true>(body, end - body);
  if (q != end && *q == '"') {
    out = {body, static_cast<std::size_t>(q - body)};
    p = q + 1;
    return true;
  }
  std::uint32_t length{};
  auto hint = ::hosq::detail::kDomPlainJsonString;
  const char* next = json_dom_detail::inspect_string<CheckUtf8>(body, q, end, length, hint);
  if (!next) return false;
  if (hint == ::hosq::detail::kDomDeferredString) {
    if (pending) {
      // The validated plain prefix is already in its final position.
      const auto prefix = static_cast<std::size_t>(q - body);
      ::hosq::detail::direct_text::defer_text(*pending, *storage, q, length - prefix);
    } else {
      // Checkpointed readers and user pipelines can still revisit the wire.
      auto* dst = storage->bytes(length);
      json_dom_detail::restore_string<true>(body, next, dst, length);
      body = dst;
    }
  }
  out = {body, length};
  p = next;
  return true;
}

// Resume after the validated ASCII prefix. Keep typed strings owning and
// eagerly decoded, even when the DOM would defer materialization.
template <bool CheckUtf8>
inline auto read_string_tail(std::string& out, const char* body, const char* p, const char* end)
    -> const char* {
  std::uint32_t length{};
  auto hint = ::hosq::detail::kDomPlainJsonString;
  const char* stop = json_dom_detail::inspect_string<CheckUtf8>(body, p, end, length, hint);
  if (!stop) return nullptr;
  if (hint == ::hosq::detail::kDomDeferredString) {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    out.resize_and_overwrite(length, [&](char* dst, std::size_t) noexcept -> std::size_t {
      json_dom_detail::restore_string<true>(body, stop, dst, length);
      return length;
    });
#else
    out.resize(length);
    json_dom_detail::restore_string<true>(body, stop, out.data(), length);
#endif
  } else
    out.assign(body, length);
  return stop;
}

}  // namespace json_direct_detail

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <bool Record, class Value>
HOSQ_ALWAYS_INLINE auto EntryInput<json::FastReader<
    Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::try_read_owned_string(Value& value,
                                                                               const char* first,
                                                                               const char* end)
    -> const char* {
  namespace codec = ::hosq::detail::string_codec;
  const char* special = first;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__AARCH64EL__)
  // Reduce four blocks together on long ASCII runs. Resolve the first
  // mixed block below, keeping the same escape and UTF-8 decoder.
  if constexpr (Record) {
    while (end - special >= 64) {
      const auto a =
          vorrq_u8(codec::scan_plain_block(special), codec::scan_plain_block(special + 16));
      const auto b =
          vorrq_u8(codec::scan_plain_block(special + 32), codec::scan_plain_block(special + 48));
      if (codec::has_special_byte(vorrq_u8(a, b))) break;
      special += 64;
    }
  }
#endif
  special += codec::find_plain_prefix_simd<Record>(special, end - special);
  const auto plain = static_cast<std::size_t>(special - first);
  if (special == end) return nullptr;
  if (*special == '"') [[likely]] {
    value.storage().assign(first, plain);
    return special + 1;
  }
  return read_owned_escaped_string(value, first, special, end);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Value>
auto EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    read_owned_escaped_string(Value& value, const char* first, const char* special, const char* end)
        -> const char* {
  // Keep the fused unescaper for nearby escapes. Long multilingual
  // strings can instead use the DOM validator and one exact-size copy.
  if (static_cast<unsigned char>(*special) >= 0x80 && end - special >= 128 &&
      !std::memchr(special, '\\', 64)) {
    return json_direct_detail::read_string_tail<CheckUtf8>(value.storage(), first, special, end);
  }
  std::string decoded;
  const char* const next = ::hosq::detail::string_codec::read_escaped_string<true, CheckUtf8>(
      first, special, end, decoded);
  if (!next) return nullptr;
  value.storage() = std::move(decoded);
  return next;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, TryPhase Phase, class Value>
HOSQ_COLD_NOINLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_owned_string_fallback(Value& value, Reader& reader, typename Reader::state_type& state)
        -> void {
  using Pipe = typename Value::decoder_type;
  using Ctx = DecodeContext<typename Value::storage_type, Reader, Phase>;
  using Tag = json::detail::MemberInput<Reader, Key>;
  Ctx ctx{value.storage(), reader, state};
  (void)Pipe::invoke(Tag{}, ctx);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, TryPhase Phase, class Value, class Prepare>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::decode_scalar(
    Value& value, Reader& reader, typename Reader::state_type& state, Prepare prepare) -> bool {
  using Pipe = typename Value::decoder_type;
  using Ctx = DecodeContext<typename Value::storage_type, Reader, Phase>;
  using Tag = json::detail::MemberInput<Reader, Key>;
  if constexpr (IsOwnedJsonStringPipeline<Pipe>::value) {
    if (!prepare()) return false;
    const char* p = state.pos;
    if (*p == '"') [[likely]] {
      const char* const first = p + 1;
      if (const char* next = try_read_owned_string(value, first, state.end)) {
        state.current = {.offset = static_cast<std::size_t>(first - state.begin),
                         .length = static_cast<std::size_t>(next - first - 1),
                         .type = TokenType::Scalar,
                         .context = static_cast<std::uint8_t>(JsonTokenContext::string)};
        state.pos = next;
        state.expect = json::JsonFastExpect::comma_delimiter;
        return true;
      }
      // A well-framed but invalid body is a fatal error, not a key mismatch.
      if (Reader::string_end(first, state.end) != state.end) {
        reader.report_error(state, {ErrorCode::invalid_escape, Reader::off(state, first),
                                    "invalid JSON string body"});
        return true;
      }
    }
    decode_owned_string_fallback<Key, Phase>(value, reader, state);
    return true;
  }
  if constexpr (supports_scalar_fast_path<Key, Phase, Value>()) {
    constexpr bool use_const = Value::template decoder_const_invokable<Ctx>;
    if (!prepare()) return false;
    Ctx ctx{value.storage(), reader, state};
    if constexpr (use_const)
      (void)Pipe::invoke(Tag{}, static_cast<const Ctx&>(ctx));
    else
      (void)Pipe::invoke(Tag{}, ctx);
    return true;
  }
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Value>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::decode(
    Value& value, Reader& reader, typename Reader::state_type& state) const -> bool {
  return decode_scalar<Key, TryPhase::normal>(
      value, reader, state, [&]() HOSQ_ALWAYS_INLINE_ATTR -> auto {
        return reader.template begin_const_scalar_member<Key>(state);
      });
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_COLD_NOINLINE auto inline EntryInput<
    json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    prepare_matched_member_slow(Reader& reader, typename Reader::state_type& state,
                                const char* first, std::size_t key_len) -> bool {
  reader.select_projection_key(state, first, key_len);
  return hosq::next_token<ReadPosition::member_value>(reader, state);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Value>
HOSQ_COLD_NOINLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_matched_member_fallback(Value& value, Reader& reader, typename Reader::state_type& state,
                                   const char* first) -> bool {
  using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
  if (!reader.begin_projection_container_member(state, first + Key.size() + 1)) {
    if (!prepare_matched_member_slow(reader, state, first, Key.size())) return false;
  }
  Ctx ctx{value.storage(), reader, state};
  value.decode(ctx);
  return ::hosq::detail::reader_error(reader, state).is_ok();
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <bool Matched, int CommaHint, class Item>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_projected_member(Item& item, Reader& reader, typename Reader::state_type& state,
                            const char* first) -> bool {
  using Entry = std::remove_cvref_t<Item>;
  constexpr auto key = Entry::key_literal;
  using Value = typename Entry::value_type;
  using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
  auto& value = ::hosq::detail::EntryAccess::value_elem(item);
  if constexpr (std::is_void_v<decltype(value.decode(std::declval<Ctx&>()))>) {
    if constexpr (supports_scalar_fast_path<key, TryPhase::first, Value>()) {
      if (decode_scalar<key, TryPhase::first>(
              value, reader, state, [&]() HOSQ_ALWAYS_INLINE_ATTR -> auto {
                if constexpr (Matched)
                  return reader.begin_projection_scalar_member(state, first + key.size() + 1);
                else
                  return reader.template begin_const_scalar_member<key, false, CommaHint>(state);
              })) {
        return ::hosq::detail::reader_error(reader, state).is_ok();
      }
      if constexpr (Matched) {
        return decode_matched_member_fallback<key>(value, reader, state, first);
      } else {
        // Leave non-matching keys (or rare non-scalar values) for the
        // matched-key loop right below without duplicating value.decode.
        return false;
      }
    } else {
      if constexpr (Matched) {
        if (!reader.begin_projection_container_member(state, first + key.size() + 1)) {
          if (!prepare_matched_member_slow(reader, state, first, key.size())) return false;
        }
      } else if (!reader.template try_read_const_member<key, CommaHint>(state))
        return false;
      Ctx ctx{value.storage(), reader, state};
      value.decode(ctx);
      return ::hosq::detail::reader_error(reader, state).is_ok();
    }
  } else {
    return false;
  }
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Value>
consteval auto EntryInput<
    json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::is_local_value_pipeline()
    -> bool {
  using Pipe = typename Value::decoder_type;
  return ::hosq::detail::document_text<Pipe> || IsOwnedJsonStringPipeline<Pipe>::value ||
         LocalValueTraits<Pipe>::kind != LocalKind::Unsupported;
}

namespace json_direct_detail {

template <std::size_t MaxDepth, bool CheckUtf8>
struct DirectJsonParser;

// Reuse the DOM's eight-digit groups for long decimals. An exponent,
// ambiguous rounding or a non-default rounding mode uses the full parser.
template <class Reader, class T, bool Floating>
HOSQ_ALWAYS_INLINE auto projected_number(const char* p, const char* end, T& value, const char*& next)
    -> bool {
  // Classify the sign, digits and delimiter together. A delimiter inside
  // this word leaves at most seven digits, which fit without a range check.
  // Longer numbers and the end of the buffer use the ordinary reader.
  if constexpr (!Floating && std::numeric_limits<T>::digits10 >= 7 &&
                std::endian::native == std::endian::little) {
    if (end - p >= 8) {
      std::uint64_t word{};
      std::memcpy(&word, p, sizeof(word));
      const bool negative = std::is_signed_v<T> && *p == '-';
      if (negative) word ^= '-' ^ '0';
      const auto stop = json::detail::non_digit_mask(word);
      if (stop) {
        const auto n = static_cast<unsigned>(std::countr_zero(stop)) / 8;
        if (n <= negative || (n > 1u + negative && p[negative] == '0') ||
            !json::detail::scalar_terminator(p[n]))
          return false;
        const auto magnitude = static_cast<T>(json::detail::swar_digits(word, n));
        value = negative ? -magnitude : magnitude;
        next = p + n;
        return true;
      }
      // The first eight lanes are digits (a sign is replaced by zero).
      // Use the second word's delimiter instead of rescanning the first.
      if constexpr (std::numeric_limits<T>::digits10 >= 15) {
        if (end - p >= 16 && p[negative] != '0') {
          std::uint64_t tail{};
          std::memcpy(&tail, p + 8, sizeof(tail));
          const auto last = json::detail::non_digit_mask(tail);
          if (last) {
            const auto count = static_cast<unsigned>(std::countr_zero(last)) / 8;
            if (!json::detail::scalar_terminator(p[8 + count])) return false;
            auto magnitude = json::detail::swar_digits(word, 8);
            if (count)
              magnitude = magnitude * json::detail::kPow10U64[count] +
                          json::detail::swar_digits(tail, count);
            value = negative ? -static_cast<T>(magnitude) : static_cast<T>(magnitude);
            next = p + 8 + count;
            return true;
          }
        }
      }
    }
  }
#if HOSQ_USE_FAST_FLOAT
  if constexpr (Floating && std::same_as<T, double>) {
    if (end - p >= 17) {
      const char* q = p;
      const bool neg = *q == '-';
      q += neg;
      unsigned integer = static_cast<unsigned char>(*q++) - '0';
      if (integer > 9) return false;
      if (integer) {
        while (q - p < 8 && static_cast<unsigned char>(*q) - '0' <= 9u)
          integer = integer * 10 + (*q++ - '0');
      }
      if (*q == '.') {
        ++q;
        const auto block = fast_float::read8_to_u64(q);
        const auto stop = json::detail::non_digit_mask(block);
        if (!Reader::is_round_to_nearest()) [[unlikely]]
          return Reader::template try_parse_typed_number<T, Floating>(p, end, value, next);
        if (!stop) [[likely]] {
          if (json::detail::long_fraction<true>(q, end, neg, integer, block, value) &&
              (q == end || json::detail::scalar_terminator(*q))) {
            next = q;
            return true;
          }
        } else {
          const auto n = static_cast<unsigned>(std::countr_zero(stop)) / 8;
          if (!n || !json::detail::scalar_terminator(q[n]))
            return Reader::template try_parse_typed_number<T, Floating>(p, end, value, next);
          // Right-pad the fraction to seven decimal places. The low byte
          // becomes a leading zero for the eight-lane digit reduction.
          // At most 8 + 7 digits fit exactly in binary64 before division.
          const auto mask = (std::uint64_t{1} << (8 * n)) - 1;
          const auto sig =
              integer * 10'000'000ULL + json::detail::swar_digits((block & mask) << 8, 8);
          const double d = static_cast<double>(sig) / 10'000'000.0;
          value = neg ? -d : d;
          next = q + n;
          return true;
        }
      }
    }
  }
#endif
  return Reader::template try_parse_typed_number<T, Floating>(p, end, value, next);
}

}  // namespace json_direct_detail

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <bool Fresh, class Value, class Block>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    try_decode_local_value(Value& value, const char*& p, const char* end, bool can_nest,
                           ::hosq::detail::DocumentStorage* storage, Block* block) -> bool {
  using Pipe = typename Value::decoder_type;
  if constexpr (::hosq::detail::document_text<Pipe>) {
    return json_direct_detail::read_document_string<CheckUtf8>(value.storage(), p, end, storage);
  } else if constexpr (IsOwnedJsonStringPipeline<Pipe>::value) {
    if (p >= end || *p != '"') return false;
    if (const char* next = try_read_owned_string<Fresh>(value, p + 1, end)) {
      p = next;
      return true;
    }
    return false;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::StringView) {
    if (p >= end || *p != '"') return false;
    const char* const first = p + 1;
    const char* const q = Reader::string_end(first, end);
    if (q == end) return false;
    value.storage() = std::string_view(first, static_cast<std::size_t>(q - first));
    p = q + 1;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::Number) {
    using T = typename LocalValueTraits<Pipe>::value_type;
    if (p >= end || *p == '"') return false;
    T parsed{};
    const auto res = Reader::parse_number(p, end, parsed);
    if (res.ec != std::errc{}) return false;
    const char* const q = res.ptr;
    if (q < end && !json::detail::scalar_terminator(*q)) return false;
    value.storage() = parsed;
    p = q;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::Boolean) {
    const char* q = json::detail::boolean_end(p, end);
    if (!q) return false;
    value.storage() = *p == 't';
    p = q;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::TypedNumber) {
    using T = typename LocalValueTraits<Pipe>::value_type;
    constexpr bool Floating = LocalValueTraits<Pipe>::floating;
    if (p >= end || *p == '"') return false;
    T parsed{};
    const char* parsed_end = nullptr;
    if (!json_direct_detail::projected_number<Reader, T, Floating>(p, end, parsed, parsed_end))
      return false;
    value.storage() = parsed;
    p = parsed_end;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::FixedNumbers) {
    using T = typename LocalValueTraits<Pipe>::elem_type;
    constexpr std::size_t N = LocalValueTraits<Pipe>::size;
    if (!can_nest || p >= end || *p != '[') return false;
    const char* q = p + 1;
    std::array<T, N> parsed{};
    for (std::size_t i = 0; i < N; ++i) {
      if (!Reader::skip_whitespace(q, end)) return false;
      if (*q == '"') return false;
      if constexpr (!std::integral<T>) {
        if (!Reader::is_num_start(*q)) return false;
      }
      const auto res = Reader::parse_number(q, end, parsed[i]);
      if (res.ec != std::errc{}) return false;
      q = res.ptr;
      if (!Reader::skip_whitespace(q, end)) return false;
      if (i + 1 < N) {
        if (*q != ',') return false;
        ++q;
      }
    }
    if constexpr (N == 0) {
      if (!Reader::skip_whitespace(q, end)) return false;
    }
    if (*q != ']') return false;
    value.storage() = parsed;
    p = q + 1;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::Null) {
    if (static_cast<std::size_t>(end - p) < 4 || std::memcmp(p, "null", 4) != 0) return false;
    const char* const q = p + 4;
    if (q < end && !json::detail::scalar_terminator(*q)) return false;
    value.storage() = nullptr;
    p = q;
    return true;
  } else if constexpr (LocalValueTraits<Pipe>::kind == LocalKind::NumberArray ||
                       LocalValueTraits<Pipe>::kind == LocalKind::NumberSpan) {
    using T = typename LocalValueTraits<Pipe>::elem_type;
    constexpr bool Floating = LocalValueTraits<Pipe>::floating;

    if (!can_nest || p >= end || *p != '[') return false;

    const char* q = p + 1;
    if (!Reader::skip_whitespace(q, end)) return false;
    const char* const start = q;
    // A fresh record can stage a numeric span in document storage. Other
    // spans and vectors keep their local prefix until the closing bracket.
    constexpr bool span = LocalValueTraits<Pipe>::kind == LocalKind::NumberSpan;
    if constexpr (span)
      if (!storage) return false;
    using Result = std::conditional_t<span, std::pmr::vector<T>, typename Value::storage_type>;
    constexpr bool direct = Fresh && span && std::same_as<Block, std::span<T>>;
    constexpr std::size_t staged = 32;
    // Only the parsed prefix is copied to the final storage.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    std::array<T, direct ? 0 : staged> local;
    std::span<T> prefix{local};
    if constexpr (direct) {
      if (*q == ']') {
        value.storage() = {};
        p = q + 1;
        return true;
      }
      // The current row owns the next uncommitted slice. A failed parse
      // or a spill to a vector leaves that slice free for reuse.
      if (block->size() < staged) {
        // Leave room for several short arrays per allocation.
        const auto capacity = block->data() ? 4 * staged : 2 * staged;
        *block = {storage->slots<T>(capacity), capacity};
      }
      prefix = block->first(staged);
    }
    std::size_t prefix_size = 0;
    // The record loop owns a fresh row and discards it on failure. Other
    // callers must keep the previous value intact until validation succeeds.
    auto temporary = [&]() -> auto {
      if constexpr (span)
        return Result(storage->resource());
      else if constexpr (Fresh)
        return nullptr;
      else
        return Result{};
    }();
    auto& parsed = [&]() -> Result& {
      if constexpr (Fresh && !span)
        return value.storage();
      else
        return temporary;
    }();
    if constexpr (Fresh) parsed.clear();
    // Stage short sequences without testing for a spill on every value.
    // At capacity the next iteration must still parse a value after the comma.
    auto next_number = [&](T& val) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      if (!json_direct_detail::projected_number<Reader, T, Floating>(q, end, val, q)) return false;
      if (Fresh && q != end && (*q == ']' || *q == ',')) return true;
      return Reader::skip_whitespace(q, end);
    };
    auto comma = [&]() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      if (*q++ != ',') return false;
      return Reader::skip_whitespace(q, end);
    };
    if (*q != ']') {
      for (;;) {
        if constexpr (direct) {
          T element;
          if (!next_number(element)) return false;
          std::construct_at(prefix.data() + prefix_size, element);
        } else if (!next_number(prefix[prefix_size]))
          return false;
        ++prefix_size;
        if (*q == ']') break;
        if (!comma()) return false;
        if (prefix_size == prefix.size()) {
          parsed.reserve(
              ::hosq::detail::direct_text::numeric_capacity(start, q, end, prefix.size()));
          parsed.assign(prefix.begin(), prefix.end());
          break;
        }
      }
      if (!parsed.empty()) {
        for (;;) {
          T val{};
          if (!next_number(val)) return false;
          parsed.push_back(val);
          if (*q == ']') break;
          if (!comma()) return false;
        }
      }
    }
    if constexpr (direct) {
      if (parsed.empty()) {
        value.storage() = prefix.first(prefix_size);
        *block = block->subspan(prefix_size);
      } else {
        value.storage() = storage->keep(std::move(parsed));
      }
    } else if constexpr (span) {
      value.storage() = parsed.empty() ? storage->copy<T>({prefix.data(), prefix_size})
                                       : storage->keep(std::move(parsed));
    } else {
      if (parsed.empty() && prefix_size) parsed.assign(prefix.data(), prefix.data() + prefix_size);
    }
    if constexpr (!Fresh && !span) value.storage() = std::move(parsed);
    p = q + 1;
    return true;
  }
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Item>
HOSQ_COLD_NOINLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_projected_member_cold(Item& item, Reader& reader, typename Reader::state_type& state,
                                 const char* first) -> bool {
  return decode_projected_member<true>(item, reader, state, first);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::ProjectionCursor::
    record_local_value(const char* val_start, const char* val_end) -> void {
  last_val_start = val_start;
  p = val_end;
  has_comma = true;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::ProjectionCursor::
    sync_state(Reader& reader, typename Reader::state_type& state) -> void {
  if (last_val_start) {
    state.pos = p;
    state.expect =
        has_comma ? json::JsonFastExpect::comma_delimiter : json::JsonFastExpect::key_or_end;
    if (*last_val_start == '"') {
      const char* first = last_val_start + 1;
      state.current =
          Reader::make_tok(Reader::off(state, first), static_cast<std::size_t>((p - 1) - first),
                           TokenType::Scalar, static_cast<std::uint8_t>(JsonTokenContext::string));
    } else if (*last_val_start == '[') {
      state.current = Reader::make_tok(Reader::off(state, p - 1), 1, TokenType::ArrayEnd,
                                       static_cast<std::uint8_t>(JsonTokenContext::none));
    } else {
      state.current = Reader::make_tok(
          Reader::off(state, last_val_start), static_cast<std::size_t>(p - last_val_start),
          TokenType::Scalar, static_cast<std::uint8_t>(JsonTokenContext::literal));
    }
    reader.clear_success_error(state);
    last_val_start = nullptr;
  }
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::ProjectionCursor::
    finish_object(Reader& reader, typename Reader::state_type& state) -> bool {
  const char* q = p;
  if (Reader::skip_whitespace(q, end) && *q == '}') [[likely]] {
    state.current = Reader::make_tok(Reader::off(state, q), 1, TokenType::ObjectEnd,
                                     static_cast<std::uint8_t>(JsonTokenContext::none));
    state.pos = q + 1;
    reader.pop_ctx(state);
    state.expect = json::JsonFastExpect::comma_delimiter;
    reader.clear_success_error(state);
    return true;
  }
  sync_state(reader, state);
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::ProjectionCursor::
    reload_state(const typename Reader::state_type& state) -> void {
  p = state.pos;
  has_comma = (state.expect == json::JsonFastExpect::comma_delimiter);
  last_val_start = nullptr;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::ProjectionNoCommit::
operator()(std::size_t) const noexcept -> void {}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <std::size_t Idx, class Item>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_ordered_prefix_item(Item& item, Reader& reader, typename Reader::state_type& state,
                               ProjectionCursor& cur) -> bool {
  using Entry = std::remove_cvref_t<Item>;
  constexpr auto Key = Entry::key_literal;
  using Value = typename Entry::value_type;
  using Ctx = DecodeContext<typename Value::storage_type, Reader, TryPhase::first>;
  auto& value = ::hosq::detail::EntryAccess::value_elem(item);
  if constexpr (!std::is_void_v<decltype(value.decode(std::declval<Ctx&>()))>) {
    return false;
  } else {
    constexpr auto& punctuated = json::detail::member_prefix<Key>;
    const char* vp = cur.p;
    const char* key_first = nullptr;
    if constexpr (Mode == json::WhitespaceMode::Compact) {
      constexpr std::size_t prefix_len = Idx == 0 ? punctuated.size() - 1 : punctuated.size();
      constexpr std::size_t offset = Idx == 0 ? 1 : 0;
      if (static_cast<std::size_t>(cur.end - vp) < prefix_len + 1 ||
          std::memcmp(vp, punctuated.data() + offset, prefix_len) != 0)
        return false;
      key_first = vp + (Idx == 0 ? 1 : 2);
      vp += prefix_len;
      if (Reader::is_ws(*vp)) return false;
    } else {
      if constexpr (Idx > 0) {
        if (!Reader::skip_whitespace(vp, cur.end) || *vp != ',') return false;
        ++vp;
      }
      if (!Reader::skip_whitespace(vp, cur.end)) return false;
      constexpr std::size_t quoted_len = Key.size() + 2;
      if (static_cast<std::size_t>(cur.end - vp) < quoted_len ||
          std::memcmp(vp, punctuated.data() + 1, quoted_len) != 0)
        return false;
      key_first = vp + 1;
      vp += quoted_len;
      if (!Reader::skip_whitespace(vp, cur.end) || *vp != ':') return false;
      ++vp;
      if (!Reader::skip_whitespace(vp, cur.end)) return false;
    }

    if constexpr (is_local_value_pipeline<Value>()) {
      const char* const val_start = vp;
      if (try_decode_local_value(value, vp, cur.end, cur.can_nest, state.document_storage))
          [[likely]] {
        cur.record_local_value(val_start, vp);
        return true;
      }
      return false;
    } else {
      cur.sync_state(reader, state);
      const bool ok = decode_projected_member<true>(item, reader, state, key_first);
      cur.reload_state(state);
      return ok;
    }
  }
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::next_projection_key(
    const ProjectionCursor& cur) -> const char* {
  const char* q = cur.p;
  if (cur.has_comma) {
    if constexpr (Mode == json::WhitespaceMode::Compact) {
      if (cur.end - q >= 2 && q[0] == ',' && q[1] == '"') return q + 2;
      if (q < cur.end && *q == '}') return nullptr;
    }
    if (!Reader::skip_whitespace(q, cur.end) || *q != ',') return nullptr;
    ++q;
  } else if constexpr (Mode == json::WhitespaceMode::Compact) {
    if (q < cur.end && *q == '"') return q + 1;
    if (q < cur.end && *q == '}') return nullptr;
  }
  if (!Reader::skip_whitespace(q, cur.end) || *q != '"') return nullptr;
  return q + 1;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <bool SkipUnknown, class... Entries>
auto EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_projection_members(std::tuple<Entries&...>& entries, Reader& reader,
                              typename Reader::state_type& state,
                              ::hosq::detail::MemberBits<sizeof...(Entries)>& seen) const -> bool {
  if constexpr ((json::detail::plain_member_key(std::remove_cvref_t<Entries>::key_literal.view()) &&
                 ...)) {
    if (state.error_flag || !reader.in_object(state)) return false;
    if (state.expect == json::JsonFastExpect::comma_delimiter) {
      if (state.current.length == unresolved_length) return false;
    } else if (state.expect != json::JsonFastExpect::key_or_end) {
      return false;
    }

    ProjectionCursor cur{
        .p = state.pos,
        .end = state.end,
        .has_comma = (state.expect == json::JsonFastExpect::comma_delimiter),
        .can_nest = state.ctx_size < Depth,
        .key = nullptr,
        .consumed = false,
    };

    // Ordered prefix directly on the local cursor (p, end).
    if (!cur.has_comma) {
      if constexpr (Mode != json::WhitespaceMode::Compact) {
        (void)Reader::skip_whitespace(cur.p, cur.end);
      }
      [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> auto {
        (void)((decode_ordered_prefix_item<I>(std::get<I>(entries), reader, state, cur) &&
                (seen.set(I), true)) &&
               ...);
      }(std::index_sequence_for<Entries...>{});
      // A matched value can fail during its actual decode. That is not a
      // miss in the ordered prefix and must not reach the closing brace.
      if (state.error_flag) [[unlikely]]
        return false;
    }

    // After the ordered prefix, dispatch directly from the source key.
    // A rejected candidate or custom skip stays at the original cursor.
    auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
      auto make = [&]<std::size_t J>() -> auto {
        auto& item = std::get<J>(entries);
        auto handler = make_projection_handler(item, reader, state, cur);
        using Item = std::remove_cvref_t<decltype(item)>;
        return meta::make_handler<std::remove_cvref_t<Item>::key_literal>(
            [handler, &cur, &seen]() HOSQ_ALWAYS_INLINE_ATTR mutable -> auto {
              // Replay repeated members through the pipeline so validation
              // and custom steps still run before the storage decision.
              if (seen[J]) {
                cur.consumed = false;
                return;
              }
              handler();
              if (cur.consumed) seen.set(J);
            });
      };
      return std::tuple{make.template operator()<I>()...};
    }(std::index_sequence_for<Entries...>{});
    while ((cur.key = next_projection_key(cur))) {
      if (meta::match_terminated<'"'>(
              std::string_view(cur.key, static_cast<std::size_t>(cur.end - cur.key)), handlers,
              ProjectionNoCommit{})) {
        if (!cur.consumed) {
          cur.sync_state(reader, state);
          return false;
        }
      } else if constexpr (SkipUnknown && Reader::builtin_member_skip()) {
        const char* key_end = Reader::plain_key_end(cur.key, cur.end);
        // An escaped spelling may name a projected field. Resume ordinary
        // key dispatch before consuming this member.
        if (key_end == cur.end || *key_end != '"') {
          cur.sync_state(reader, state);
          return false;
        }
        // Fast local-cursor skip for unknown scalar values (string/literal).
        const char* vp = key_end + 1;
        if (Reader::skip_whitespace(vp, cur.end) && *vp == ':') {
          ++vp;
          if (Reader::skip_whitespace(vp, cur.end)) {
            const char c = *vp;
            if (c == '"') {
              const char* q = Reader::string_end(vp + 1, cur.end);
              if (q < cur.end) [[likely]] {
                cur.record_local_value(vp, q + 1);
                continue;
              }
            } else if (Reader::is_num_start(c) || c == 't' || c == 'f' || c == 'n') {
              const char* q = json::detail::literal_end<Padding>(vp, cur.end);
              cur.record_local_value(vp, q);
              continue;
            }
          }
        }
        cur.sync_state(reader, state);
        reader.select_projection_key(state, cur.key, static_cast<std::size_t>(key_end - cur.key));
        if (!hosq::next_token<ReadPosition::member_value>(reader, state)) return false;
        DecodeContext<void, Reader, TryPhase::first> ctx{reader, state};
        ext::DecodeSkipValue<Reader>{}(ctx);
        cur.reload_state(state);
        if (!::hosq::detail::reader_error(reader, state).is_ok()) return false;
      } else {
        cur.sync_state(reader, state);
        return false;
      }
    }
    return cur.finish_object(reader, state);
  }
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class... Entries, class Fallback>
HOSQ_COLD_NOINLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    resume_ordered_entries_cold(std::tuple<Entries&...>& entries, std::size_t done,
                                Fallback& fallback) -> void {
  [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
    (void)(((I < done) || fallback(std::get<I>(entries))) && ...);
  }(std::index_sequence_for<Entries...>{});
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class... Entries, class Fallback>
  requires((hosq::detail::ConstKeyEntryT<std::remove_cvref_t<Entries>> && ...) &&
           (json::detail::plain_member_key(std::remove_cvref_t<Entries>::key_literal.view()) && ...))
HOSQ_ALWAYS_INLINE auto
EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_ordered_entries(std::tuple<Entries&...>& entries, Reader& reader,
                           typename Reader::state_type& state, Fallback fallback) const -> bool {
  if (state.error_flag || !reader.in_object(state) ||
      state.expect != json::JsonFastExpect::key_or_end) {
    resume_ordered_entries_cold(entries, 0, fallback);
    return false;
  }
  ProjectionCursor cur{
      .p = state.pos,
      .end = state.end,
      .has_comma = false,
      .can_nest = state.ctx_size < Depth,
      .key = nullptr,
      .consumed = false,
  };
  if constexpr (Mode != json::WhitespaceMode::Compact) {
    (void)Reader::skip_whitespace(cur.p, cur.end);
  }
  std::size_t done = 0;
  [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> auto {
    (void)((decode_ordered_prefix_item<I>(std::get<I>(entries), reader, state, cur) ? (++done, true)
                                                                                    : false) &&
           ...);
  }(std::index_sequence_for<Entries...>{});
  if (done == sizeof...(Entries)) [[likely]] {
    return cur.finish_object(reader, state);
  }
  cur.sync_state(reader, state);
  resume_ordered_entries_cold(entries, done, fallback);
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class E, class Result>
HOSQ_ALWAYS_INLINE auto
DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    try_read_typed_array(Reader&, typename Reader::state_type& st, Result& out) -> bool {
  using Parser = json_direct_detail::DirectJsonParser<Depth, CheckUtf8>;
  if constexpr (Parser::template array_row<E>()) {
    // Only built-in fields are eligible. The ordinary array loop can
    // continue after a complete prefix without replaying those rows.
    if (st.error_flag || st.expect != json::JsonFastExpect::value_or_end || st.ctx_size == 0 ||
        static_cast<std::size_t>(st.ctx_size) + 1 >= Depth || st.ctx_stack[st.ctx_size - 1] != 0 ||
        st.current.type != TokenType::ArrayBegin || !Reader::is_round_to_nearest())
      return false;
    Parser parser{st.pos, st.end, st.document_storage};
    if (!parser.read_rows(out, st.ctx_size)) {
      if (!out.empty()) {
        st.pos = parser.p;
        st.current = {.offset = static_cast<std::size_t>(st.pos - st.begin - 1),
                      .length = 1,
                      .type = TokenType::ObjectEnd,
                      .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
        st.expect = json::JsonFastExpect::comma_delimiter;
      }
      return false;
    }
    st.current = {.offset = static_cast<std::size_t>(parser.p - st.begin),
                  .length = 1,
                  .type = TokenType::ArrayEnd,
                  .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
    st.pos = parser.p + 1;
    --st.ctx_size;
    st.expect = json::JsonFastExpect::comma_delimiter;
    return true;
  }
  using Info = hosq::detail::TypedNumScalarPipeInfo<typename E::decoder_type>;
  if constexpr (Info::value) {
    using T = typename Info::elem_type;
    constexpr bool Floating = Info::floating;
    if (st.error_flag || st.expect != json::JsonFastExpect::value_or_end || st.ctx_size == 0 ||
        st.ctx_stack[st.ctx_size - 1] != 0 || st.current.type != TokenType::ArrayBegin)
      return false;
    const char* p = st.pos;
    if (!Reader::skip_whitespace(p, st.end)) return false;
    if (*p == ']') {
      st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                    .length = 1,
                    .type = TokenType::ArrayEnd,
                    .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
      st.pos = p + 1;
      --st.ctx_size;
      st.expect = json::JsonFastExpect::comma_delimiter;
      return true;
    }
    out.reserve(4);
    for (;;) {
      T val{};
      const char* parsed_end = nullptr;
      if (!Reader::template try_parse_typed_number<T, Floating>(p, st.end, val, parsed_end)) {
        out.clear();
        return false;
      }
      out.push_back(val);
      p = parsed_end;
      if (!Reader::skip_whitespace(p, st.end)) {
        out.clear();
        return false;
      }
      if (*p == ',') {
        ++p;
        if (!Reader::skip_whitespace(p, st.end)) {
          out.clear();
          return false;
        }
        continue;
      }
      if (*p == ']') {
        st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                      .length = 1,
                      .type = TokenType::ArrayEnd,
                      .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
        st.pos = p + 1;
        --st.ctx_size;
        st.expect = json::JsonFastExpect::comma_delimiter;
        return true;
      }
      out.clear();
      return false;
    }
  }
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class K, class V, class Result>
HOSQ_ALWAYS_INLINE auto
DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    try_read_typed_mapping(Reader&, typename Reader::state_type& st, Result& out) -> bool {
  if constexpr (hosq::detail::IsOwnedTypedStringPipeline<typename K::decoder_type>::value &&
                hosq::detail::IsOwnedTypedStringPipeline<typename V::decoder_type>::value) {
    if (st.error_flag || st.expect != json::JsonFastExpect::key_or_end || st.ctx_size == 0 ||
        st.ctx_stack[st.ctx_size - 1] != 1 || st.current.type != TokenType::ObjectBegin)
      return false;
    const char* p = st.pos;
    const char* const end = st.end;
    if (!Reader::skip_whitespace(p, end)) return false;
    if (*p == '}') {
      st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                    .length = 1,
                    .type = TokenType::ObjectEnd,
                    .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
      st.pos = p + 1;
      --st.ctx_size;
      st.expect = json::JsonFastExpect::comma_delimiter;
      return true;
    }

    const auto scan_plain_str = [](const char*& cur, const char* limit, const char*& str_begin,
                                   std::size_t& str_len) noexcept -> bool {
      if (cur >= limit || *cur != '"') return false;
      ++cur;
      str_begin = cur;
      const auto rem = static_cast<std::size_t>(limit - cur);
      if (rem >= 16) {
        cur += hosq::detail::string_codec::find_plain_prefix_simd<true>(cur, rem);
        if (cur < limit && *cur == '"') {
          str_len = static_cast<std::size_t>(cur - str_begin);
          ++cur;
          return true;
        }
      }
      while (cur < limit) {
        const auto c = static_cast<unsigned char>(*cur);
        if (c == '"') {
          str_len = static_cast<std::size_t>(cur - str_begin);
          ++cur;
          return true;
        }
        if (c < 0x80) {
          if (c < 0x20 || c == '\\') return false;
          ++cur;
        } else if (c >= 0xe1 && c <= 0xef && c != 0xed) {
          if (limit - cur < 3) return false;
          const auto b1 = static_cast<unsigned char>(cur[1]);
          const auto b2 = static_cast<unsigned char>(cur[2]);
          if (((b1 & 0xc0u) | ((b2 & 0xc0u) >> 2)) != 0xa0u) return false;
          cur += 3;
        } else if (c >= 0xc2 && c <= 0xdf) {
          if (limit - cur < 2 || (static_cast<unsigned char>(cur[1]) & 0xc0u) != 0x80u) return false;
          cur += 2;
        } else {
          return false;
        }
      }
      return false;
    };

    const std::size_t est =
        std::min<std::size_t>(128, std::max<std::size_t>(8, static_cast<std::size_t>(end - p) / 28));
    out.reserve(est);
    for (;;) {
      const char* k_begin = nullptr;
      std::size_t k_len = 0;
      if (!scan_plain_str(p, end, k_begin, k_len)) {
        out.clear();
        return false;
      }
      if (p >= end) {
        out.clear();
        return false;
      }
      if (*p != ':') {
        if (!Reader::skip_whitespace(p, end) || *p != ':') {
          out.clear();
          return false;
        }
      }
      ++p;
      if (p < end && *p == ' ') {
        ++p;
      } else if (!Reader::skip_whitespace(p, end)) {
        out.clear();
        return false;
      }

      const char* v_begin = nullptr;
      std::size_t v_len = 0;
      if (!scan_plain_str(p, end, v_begin, v_len)) {
        out.clear();
        return false;
      }
      auto& entry = out.entries().emplace_back();
      entry.first.assign(k_begin, k_len);
      entry.second.assign(v_begin, v_len);

      if (!Reader::skip_whitespace(p, end)) {
        out.clear();
        return false;
      }
      if (*p == ',') {
        ++p;
        if (!Reader::skip_whitespace(p, end)) {
          out.clear();
          return false;
        }
        continue;
      }
      if (*p == '}') {
        st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                      .length = 1,
                      .type = TokenType::ObjectEnd,
                      .context = static_cast<std::uint8_t>(JsonTokenContext::none)};
        st.pos = p + 1;
        --st.ctx_size;
        st.expect = json::JsonFastExpect::comma_delimiter;
        return true;
      }
      out.clear();
      return false;
    }
  }
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, bool Floating, StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_typed_number(json::detail::MemberInput<Reader, Key, true> input, const Context& ctx,
                        T& out) const -> bool {
  auto& st = input.state(ctx);
  if (st.error_flag) return true;
  const char* p = st.pos;
  if (*p == '"') return false;
  const char* parsed_end = nullptr;
  if (!Reader::template try_parse_typed_number<T, Floating>(p, st.end, out, parsed_end)) {
    if constexpr (Floating && std::same_as<T, double>)
      return json::detail::SemanticScalarCodec::decode_typed_number<T, Floating>(
          input.materialize(ctx), ctx, out);
    return false;
  }
  st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                .length = static_cast<std::size_t>(parsed_end - p),
                .type = TokenType::Scalar,
                .context = static_cast<std::uint8_t>(JsonTokenContext::literal)};
  st.pos = parsed_end;
  st.expect = json::JsonFastExpect::comma_delimiter;
  return true;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T, bool Floating, class Context>
HOSQ_ALWAYS_INLINE auto DecodeSemanticScalar<json::FastReader<
    Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::decode_typed_number(const input_type&,
                                                                             const Context& ctx,
                                                                             T& out) const -> bool {
  auto& st = const_cast<typename Reader::state_type&>(ctx.reader_state());
  if (st.error_flag) return true;
  auto& tok = st.current;
  if (tok.type == TokenType::Scalar &&
      tok.context == static_cast<std::uint8_t>(JsonTokenContext::literal) &&
      tok.length == unresolved_length) {
    const char* first = st.begin + tok.offset;
    const char* parsed_end = nullptr;
    if (Reader::template try_parse_typed_number<T, Floating>(first, st.end, out, parsed_end)) {
      tok.length = static_cast<std::size_t>(parsed_end - first);
      st.pos = parsed_end;
      return true;
    }
  }
  if constexpr (Floating && std::same_as<T, double>)
    return json::detail::SemanticScalarCodec::decode_typed_number<T, Floating>(
        input_type::materialize(ctx), ctx, out);
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context, class T>
HOSQ_COLD_NOINLINE auto
DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input, const Context& ctx,
                           T& output) const -> bool {
  auto view = input.materialize(ctx);
  return (*this)(view, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context, class T>
HOSQ_ALWAYS_INLINE auto
DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(json::detail::MemberInput<Reader, Key, true> input, const Context& ctx, T& output) const
    -> bool {
  auto& st = input.state(ctx);
  if constexpr (std::same_as<T, bool>) {
    if (*st.pos != '"' && ctx.reader().try_read_member_boolean(st, output)) [[likely]]
      return true;
  } else if constexpr (std::same_as<T, std::nullptr_t>) {
    const char* p = st.pos;
    if (st.end - p >= 4 && std::memcmp(p, "null", 4) == 0 &&
        (p + 4 == st.end || json::detail::scalar_terminator(p[4]))) [[likely]] {
      st.current = {.offset = static_cast<std::size_t>(p - st.begin),
                    .length = 4,
                    .type = TokenType::Scalar,
                    .context = static_cast<std::uint8_t>(JsonTokenContext::literal)};
      st.pos = p + 4;
      st.expect = json::JsonFastExpect::comma_delimiter;
      return true;
    }
  }
  return decode_member_fallback(input, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Context, class T>
HOSQ_ALWAYS_INLINE auto DecodeSemanticScalar<json::FastReader<
    Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(const input_type&,
                                                                    const Context& ctx,
                                                                    T& output) const -> bool {
  auto view = input_type::materialize(ctx);
  return (*this)(view, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Context>
auto DecodeSemanticScalar<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
operator()(const ScalarView& view, const Context& ctx, SemanticNumber& output) const -> bool {
  const auto& state = ctx.reader_state();
  const auto& token = ctx.reader().current_token(state);
  if (output.requested == SemanticNumber::Category::integer &&
      !::hosq::detail::reader_error(ctx.reader(), state) && token.type == TokenType::Scalar &&
      token.context == static_cast<std::uint8_t>(JsonTokenContext::literal) &&
      token.length != unresolved_length && token.length != 0) {
    const char* first = state.begin + token.offset;
    const char* end = first + token.length;
    const bool negative = *first == '-';
    const char* digits = first + negative;
    if (digits != end &&
        ((*digits >= '1' && *digits <= '9') || (*digits == '0' && end - digits == 1))) {
      // Consuming the complete token proves the remaining integer grammar.
      // Use bounded reads: this slice may end inside a padded document.
      auto parse = [&](auto value) -> auto {
        const auto result = json::FastReader<>::parse_number(first, end, value);
        if (result.ec != std::errc{} || result.ptr != end) return false;
        output.value = value;
        return true;
      };
      if (negative) {
        if (parse(std::int64_t{})) {
          output.negative_integer = true;
          return true;
        }
      } else if (parse(std::uint64_t{})) {
        return true;
      }
    }
  } else if (output.requested == SemanticNumber::Category::floating &&
             !::hosq::detail::reader_error(ctx.reader(), state) && token.type == TokenType::Scalar &&
             token.context == static_cast<std::uint8_t>(JsonTokenContext::literal) &&
             token.length != unresolved_length && token.length != 0) {
    const char* first = state.begin + token.offset;
    const char* end = first + token.length;
    const char* p = first + (*first == '-');
    if (p != end && (*p >= '0' && *p <= '9')) {
      const bool leading_zero = *p == '0';
      ++p;
      if (!leading_zero) {
        while (p != end && static_cast<unsigned char>(*p - '0') <= 9) ++p;
      }
      if (p != end && ((*p == '.' && p + 1 != end && static_cast<unsigned char>(p[1] - '0') <= 9) ||
                       *p == 'e' || *p == 'E')) {
        double value{};
        const auto result = hosq::detail::number_from_chars<double, true>(first, end, value);
        if (result.ec == std::errc{} && result.ptr == end) {
          output.value = value;
          return true;
        }
      }
    }
  }
  return json::detail::SemanticScalarCodec::operator()(view, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_COLD_NOINLINE auto
DecodeStringSource<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    decode_member_fallback(json::detail::MemberInput<Reader, Key, true> input, const Context& ctx,
                           std::string_view& output) const -> bool {
  auto view = input.materialize(ctx);
  return json::detail::StringSourceCodec::operator()(view, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <StringLiteral Key, class Context>
HOSQ_ALWAYS_INLINE auto
DecodeStringSource<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    json::detail::MemberInput<Reader, Key, true> input, const Context& ctx,
    std::string_view& output) const -> bool {
  auto& st = input.state(ctx);
  if (*st.pos == '"' && ctx.reader().try_read_member_string_view(st, output)) [[likely]]
    return true;
  return decode_member_fallback(input, ctx, output);
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class Context>
HOSQ_ALWAYS_INLINE auto
DecodeStringSource<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::operator()(
    const input_type&, const Context& ctx, std::string_view& output) const -> bool {
  auto view = input_type::materialize(ctx);
  return json::detail::StringSourceCodec::operator()(view, ctx, output);
}

// ── Typed document decoding ──────────────────────────────────────────────────

namespace json_direct_detail {

using ::hosq::detail::direct_text::is_direct_bool_pipe;
using ::hosq::detail::direct_text::is_direct_entry;
using ::hosq::detail::direct_text::IsDirectContainerPipe;
using ::hosq::detail::direct_text::IsDirectObject;

// Only a single array field can feed the flat record loop directly.
template <class T>
consteval auto is_single_array_root() -> bool {
  if constexpr (::hosq::detail::ObjectSchemaT<T>) {
    using Fields = decltype(::hosq::detail::as_tuple(std::declval<T&>()));
    if constexpr (std::tuple_size_v<Fields> == 1) {
      using Field = std::remove_cvref_t<std::tuple_element_t<0, Fields>>;
      using Storage = typename Field::value_type::storage_type;
      if constexpr (requires { typename Storage::value_type; })
        return ::hosq::detail::is_specialization_v<Storage, std::vector> ||
               std::same_as<Storage, std::span<const typename Storage::value_type>>;
    }
  }
  return false;
}

// Keep the cursor and end pointer together. A paired load across a page
// boundary can otherwise make every member depend on the stack placement.
template <std::size_t MaxDepth, bool CheckUtf8>
struct alignas(2 * sizeof(const char*)) DirectJsonParser {
  const char* p{};
  const char* end{};
  ::hosq::detail::DocumentStorage* storage{};

  ::hosq::detail::direct_text::SpanLists lists{};
  PendingText* pending{};
  bool defer_text{};

  HOSQ_ALWAYS_INLINE auto document_text(std::string_view& out) -> bool {
    return read_document_string<CheckUtf8>(out, p, end, storage, defer_text ? &pending : nullptr);
  }

  HOSQ_ALWAYS_INLINE void skip_ws() noexcept {
    if (p == end || static_cast<unsigned char>(*p) > ' ') return;
    if (*p == '\n') {
      ++p;
      while (end - p >= 4 && std::memcmp(p, "    ", 4) == 0) p += 4;
      if (end - p >= 2 && p[0] == ' ' && p[1] == ' ') p += 2;
    }
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
  }

  HOSQ_ALWAYS_INLINE auto consume_delimiter(char expected) noexcept -> bool {
    if (p == end || *p != expected) return false;
    ++p;
    return true;
  }

  HOSQ_ALWAYS_INLINE auto consume_comma() noexcept -> bool {
    skip_ws();
    if (!consume_delimiter(',')) return false;
    skip_ws();
    return true;
  }

  HOSQ_ALWAYS_INLINE auto scan_plain_string(std::string_view& out) noexcept -> bool {
    if (!consume_delimiter('"')) return false;
    const char* const start = p;
    p = ::hosq::detail::string_codec::quoted_stop<CheckUtf8>(p, end);
    if (!p || p == end || *p != '"') return false;
    out = {start, static_cast<std::size_t>(p - start)};
    ++p;
    return true;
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
      if (cur >= end) return false;
    }
    const unsigned first = static_cast<unsigned char>(*cur) - '0';
    if (first > 9) return false;
    std::uint64_t acc = first;
    ++cur;
    if (first == 0) {
      if (cur < end && !json::detail::scalar_terminator(*cur)) return false;
    } else {
      auto tail = [&]<bool Bounded>() HOSQ_ALWAYS_INLINE_ATTR -> bool {
        std::size_t digits = 1;
        while (!Bounded || cur < end) {
          const unsigned d = static_cast<unsigned char>(*cur) - '0';
          if (d > 9) break;
          if (digits >= 19) return false;
          acc = acc * 10 + d;
          ++digits;
          ++cur;
        }
        return (Bounded && cur == end) || json::detail::scalar_terminator(*cur);
      };
      if (end - cur >= 20) [[likely]] {
        if (!tail.template operator()<false>()) return false;
      } else if (!tail.template operator()<true>()) {
        return false;
      }
    }
    if constexpr (std::is_signed_v<T>) {
      if (neg) {
        const auto max_mag = static_cast<std::uint64_t>(std::numeric_limits<T>::max()) + 1ULL;
        if (acc > max_mag) return false;
        out = static_cast<T>(0ULL - acc);
      } else {
        if (acc > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) return false;
        out = static_cast<T>(acc);
      }
    } else {
      if (acc > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) return false;
      out = static_cast<T>(acc);
    }
    p = cur;
    return true;
  }

  template <std::floating_point T>
  HOSQ_ALWAYS_INLINE auto parse_float(T& out) noexcept -> bool {
    if (p >= end) return false;
    if constexpr (std::same_as<T, double>) {
      const char* cur = p;
      bool neg = false;
      if (*cur == '-') {
        neg = true;
        ++cur;
        if (cur >= end) return false;
      }
      const unsigned first = static_cast<unsigned char>(*cur) - '0';
      if (first > 9) return false;
      std::uint64_t sig = first;
      std::size_t digits = 1;
      ++cur;
      // Use the same grammar near the logical end, guarding every load.
      // With 20 bytes left, the digit limit bounds the read ahead.
      enum class Result { Parsed, Invalid, Retry };
      auto decimal = [&]<bool Bounded>() HOSQ_ALWAYS_INLINE_ATTR -> Result {
        if (first == 0) {
          if ((!Bounded || cur < end) && static_cast<unsigned char>(*cur) - '0' <= 9u)
            return Result::Invalid;
        } else {
          while (!Bounded || cur < end) {
            const unsigned d = static_cast<unsigned char>(*cur) - '0';
            if (d > 9) break;
            if (digits >= 15) return Result::Retry;
            sig = sig * 10 + d;
            ++digits;
            ++cur;
          }
        }
        std::size_t frac = 0;
        if ((!Bounded || cur < end) && *cur == '.') {
          ++cur;
          if ((Bounded && cur == end) || static_cast<unsigned char>(*cur) - '0' > 9u)
            return Result::Invalid;
          if (!Bounded && digits <= 7) {
            frac = json::detail::append_fraction(cur, sig);
            digits += frac;
            cur += frac;
          }
          while (!Bounded || cur < end) {
            const unsigned d = static_cast<unsigned char>(*cur) - '0';
            if (d > 9) break;
            if (digits >= 15) return Result::Retry;
            sig = sig * 10 + d;
            ++digits;
            ++frac;
            ++cur;
          }
        }
        if (!Bounded || cur < end) {
          if (*cur == 'e' || *cur == 'E') return Result::Retry;
          if (!json::detail::scalar_terminator(*cur)) return Result::Invalid;
        }
        double d = frac == 0 ? static_cast<double>(sig)
                             : static_cast<double>(sig) / json::detail::kPow10[frac];
        out = neg ? -d : d;
        p = cur;
        return Result::Parsed;
      };
      const auto result = end - cur >= 20 ? decimal.template operator()<false>()
                                          : decimal.template operator()<true>();
      if (result != Result::Retry) return result == Result::Parsed;
    }
    double d = 0.0;
#if HOSQ_USE_FAST_FLOAT
    const auto res = fast_float::from_chars(p, end, d, fast_float::chars_format::json);
#else
    const char* chk = p;
    if (*chk == '-') ++chk;
    if (chk >= end || static_cast<unsigned char>(*chk) - '0' > 9u) return false;
    if (*chk == '0' && chk + 1 < end && static_cast<unsigned char>(chk[1]) - '0' <= 9u) return false;
    const auto res = ::hosq::detail::number_from_chars<double, true>(p, end, d);
    if (res.ptr > p && res.ptr[-1] == '.') return false;
#endif
    if (res.ec != std::errc{} || !std::isfinite(d) ||
        (res.ptr < end && !json::detail::scalar_terminator(*res.ptr))) [[unlikely]]
      return false;
    if (!decode::detail::lossless_float(d, out)) [[unlikely]]
      return false;
    p = res.ptr;
    return true;
  }

  HOSQ_ALWAYS_INLINE auto parse_bool(bool& out) noexcept -> bool {
    const char* stop = json::detail::boolean_end(p, end);
    if (!stop) return false;
    out = *p == 't';
    p = stop;
    return true;
  }

  HOSQ_ALWAYS_INLINE auto parse_owned_string(std::string& out) -> bool {
    if (p == end || *p != '"') return false;
    const char* body = ++p;
    // A full word pair is readable even without caller padding. Only the
    // validated bytes before the quote become part of the returned string.
    if (end - p >= 16) {
      const auto n = json::detail::find_special_16(p);
      if (n < 16 && p[n] == '"') {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
        if (out.capacity() >= 16) {
          out.resize_and_overwrite(16, [&](char* dst, std::size_t) noexcept -> std::size_t {
            std::memcpy(dst, body, 16);
            return n;
          });
        } else
#endif
        {
          out.assign(body, n);
        }
        p += n + 1;
        return true;
      }
      p += n;
    }
    if (p != end && *p == '"') {
      out.assign(body, p - body);
      ++p;
      return true;
    }
    const auto* next = read_string_tail<CheckUtf8>(out, body, p, end);
    if (!next) return false;
    p = next;
    return true;
  }

  template <class E>
  HOSQ_ALWAYS_INLINE auto parse_span(std::span<const typename E::storage_type>& out,
                                     std::size_t depth) -> bool {
    if (!storage) return false;
    // A compact pair can be published directly. Check both delimiters
    // before touching the arena or creating a temporary vector.
    if constexpr (std::same_as<typename E::storage_type, double> &&
                  detail::TypedNumScalarPipeInfo<typename E::decoder_type, true>::value) {
      if (depth > 1 && depth < MaxDepth && end - p >= 25 && *p == '[') {
        const char* q = p + 1;
        double x{}, y{};
        std::uint32_t millionths{};
        if (json::detail::short_decimal(q, x, millionths, ']') && *q == ',') {
          ++q;
          if (json::detail::short_decimal(q, y, millionths, ']') && *q == ']') {
            auto* data = storage->slots<double>(2);
            std::construct_at(data, x);
            std::construct_at(data + 1, y);
            out = {data, 2};
            p = q + 1;
            return true;
          }
        }
      }
    }
    return lists.parse(*storage, out, [&](auto& values) HOSQ_ALWAYS_INLINE_ATTR -> bool {
      return parse_array<E>(values, depth, &out);
    });
  }

  template <class Pipe, class Storage>
  HOSQ_ALWAYS_INLINE auto parse_elem_storage(Storage& out, std::size_t depth) -> bool {
    if constexpr (detail::TypedNumScalarPipeInfo<Pipe, true>::value) {
      if constexpr (detail::TypedNumScalarPipeInfo<Pipe, true>::floating)
        return parse_float(out);
      else
        return parse_int(out);
    } else if constexpr (::hosq::detail::document_text<Pipe>) {
      return document_text(out);
    } else if constexpr (detail::IsOwnedTypedStringPipeline<Pipe>::value) {
      return parse_owned_string(out);
    } else if constexpr (is_direct_bool_pipe<Pipe>) {
      return parse_bool(out);
    } else if constexpr (::hosq::detail::ObjectSchemaT<Storage>) {
      return parse_object(out, depth);
    } else if constexpr (IsDirectContainerPipe<Pipe>::value) {
      using Info = IsDirectContainerPipe<Pipe>;
      using Kind = typename Info::kind;
      if constexpr (::hosq::detail::is_specialization_v<Kind, decode::detail::TypedArrayImpl>) {
        return parse_array<typename Info::elem_type>(out, depth);
      } else if constexpr (::hosq::detail::is_specialization_v<Kind, decode::detail::SpanImpl>) {
        return parse_span<typename Info::elem_type>(out, depth);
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
    if (depth >= MaxDepth || p >= end || *p != '[') return false;
    ++p;
    skip_ws();
    if (p < end && *p == ']') {
      if (view) *view = {};
      ++p;
      return true;
    }
    using Pipe = typename Elem::decoder_type;
    if constexpr (detail::TypedNumScalarPipeInfo<Pipe, true>::value) {
      using Val = typename Vec::value_type;
      // A flat numeric array has one more value than commas. Bound the
      // lookahead and let the existing parser validate every token. Only
      // publish the span when both the count and the closing byte match.
      if (view && depth == 1) {
        const auto limit = std::min<std::size_t>(end - p, 32768);
        if (const auto* close = static_cast<const char*>(std::memchr(p, ']', limit))) {
          const auto count = 1 + static_cast<std::size_t>(std::count(p, close, ','));

          struct Slots {
            using value_type = Val;
            Val* next;
            Val* last;
            bool overflow = false;

            void push_back(Val v) {
              if (next == last) [[unlikely]] {
                overflow = true;
                return;
              }
              std::construct_at(next++, v);
            }
          };

          auto* data = storage->slots<Val>(count);
          Slots entries{data, data + count};
          if (!parse_numeric_tail<Pipe>(entries, depth) || entries.overflow ||
              entries.next != entries.last || p != close + 1)
            return false;
          *view = {data, count};
          return true;
        }
      }
      // Use only the byte count already known. Nested arrays may have many
      // unrelated siblings, so keep their initial allocation small.
      const auto reserve = [&]() -> auto {
        const auto remaining = static_cast<std::size_t>(end - p);
        constexpr auto width = std::integral<Val> ? 2 : 6;
        out.reserve(depth == 1 ? std::clamp<std::size_t>(remaining / width, 8, 4096) : 8);
      };
      if ((view && depth > 1) || std::same_as<Val, double>) {
        std::array<Val, 8> prefix{};
        for (std::size_t i = 0; i < prefix.size(); ++i) {
          if (!parse_elem_storage<Pipe>(prefix[i], depth + 1)) return false;
          if (consume_comma()) continue;
          if (!consume_delimiter(']')) return false;
          if (view)
            *view = storage->copy<Val>({prefix.data(), i + 1});
          else
            out.insert(out.end(), prefix.begin(), prefix.begin() + i + 1);
          return true;
        }
        reserve();
        out.insert(out.end(), prefix.begin(), prefix.end());
      } else {
        reserve();
      }
      return parse_numeric_tail<Pipe>(out, depth);
    } else {
      const char* const start = p;
      using Item = typename Vec::value_type;
      if constexpr (detail::direct_text::stage_children<Item>) {
        if (view && (depth > 1 || std::same_as<Item, std::string_view>)) {
          auto next = [&](Item& item, bool& done) -> bool {
            if (!parse_elem_storage<Pipe>(item, depth + 1)) return false;
            if (consume_comma()) return true;
            done = true;
            return consume_delimiter(']');
          };
          if (!detail::direct_text::read_children(*storage, *view, out, next)) return false;
          if (out.empty()) return true;
        }
      } else if constexpr (!std::same_as<Item, std::span<const double>> &&
                           std::is_trivially_destructible_v<Item> && sizeof(Item) <= 128) {
        if (view && (depth > 1 || std::same_as<Item, std::string_view>)) {
          constexpr std::size_t count = 4;
          Item* slots = storage->slots<Item>(count);
          for (std::size_t i = 0; i < count; ++i) {
            if (!parse_elem_storage<Pipe>(*std::construct_at(slots + i), depth + 1)) return false;
            if (consume_comma()) continue;
            if (!consume_delimiter(']')) return false;
            *view = {slots, i + 1};
            return true;
          }
          out.reserve(8);
          for (std::size_t i = 0; i < count; ++i) out.push_back(std::move(slots[i]));
        }
      }
      out.reserve(8);
      for (;;) {
        if constexpr (::hosq::detail::ObjectSchemaT<typename Vec::value_type>) {
          if (depth == 1 && out.size() == 8)
            ::hosq::detail::direct_text::reserve_rows(out, start, p, end, 256 * 1024);
        }
        auto& slot = out.emplace_back();
        if (!parse_elem_storage<Pipe>(slot, depth + 1)) return false;
        if (!consume_comma()) return consume_delimiter(']');
      }
    }
  }

  // Once the first integer and its separator are known, decode a run
  // of equally wide positive integers. Check every digit, leading zero and
  // separator before committing. On mismatch the normal loop owns the token.
  template <class Vec>
  void integer_run(Vec& out) {
    if (end - p < 64 || static_cast<unsigned>(*p) - '0' > 9u) return;
    const char* const first = p;
    const char* q = p + 1;
    while (q - first < 8 && static_cast<unsigned>(*q) - '0' <= 9u) ++q;
    if (*q != ',' || (*p == '0' && q - p != 1)) return;
    const auto width = static_cast<unsigned>(q - p);
    const char* sep = q++;
    while (q - sep < 8 && (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')) ++q;
    const auto stride = q - p;
    const auto mask = ~std::uint64_t{0} >> ((8 - (q - sep)) * 8);
    std::uint64_t separator{};
    std::memcpy(&separator, sep, 8);
    separator &= mask;
    const auto high = 0x8080808080808080ULL >> ((8 - width) * 8);
    while (end - p >= 16) {
      std::uint64_t tail{};
      std::memcpy(&tail, p + width, 8);
      if ((tail & mask) != separator) break;
      if (width == 1) {
        const unsigned digit = static_cast<unsigned char>(*p) - '0';
        if (digit > 9u) break;
        out.push_back(static_cast<typename Vec::value_type>(digit));
      } else {
        std::uint64_t word{};
        std::memcpy(&word, p, 8);
        if (*p == '0' || (json::detail::non_digit_mask(word) & high)) break;
        out.push_back(static_cast<typename Vec::value_type>(json::detail::swar_digits(word, width)));
      }
      p += stride;
    }
  }

  template <class Pipe, class Vec>
  auto parse_numeric_tail(Vec& out, std::size_t depth) -> bool {
    using Val = typename Vec::value_type;
    if constexpr (std::endian::native == std::endian::little && std::integral<Val> &&
                  sizeof(Val) >= 4)
      integer_run(out);
    for (;;) {
      Val v{};
      if (!parse_elem_storage<Pipe>(v, depth + 1)) [[unlikely]]
        return false;
      out.push_back(v);
      // Consume a comma, newline and one indentation block together.
      // Additional whitespace and alternate layouts use the same grammar.
      if (end - p >= 7 && std::memcmp(p, ",\n    ", 6) == 0) {
        p += 6;
        if (static_cast<unsigned char>(*p) <= ' ') skip_ws();
        continue;
      }
      if (p < end && *p == ',') [[likely]] {
        ++p;
        skip_ws();
        continue;
      }
      if (!consume_comma()) return consume_delimiter(']');
    }
  }

  template <class Text>
  auto parse_string_mapping(MappingValue<Text, Text>& out, std::size_t depth) -> bool {
    if constexpr (std::same_as<Text, std::string_view>)
      if (!storage) return false;
    if (depth >= MaxDepth || p >= end || *p != '{') return false;
    ++p;
    skip_ws();
    if (p < end && *p == '}') {
      ++p;
      return true;
    }
    const std::size_t est =
        std::min<std::size_t>(128, std::max<std::size_t>(8, static_cast<std::size_t>(end - p) / 28));
    out.reserve(est);
    for (;;) {
      std::string_view key, value;
      if (!scan_plain_string(key)) return false;
      if (p != end && *p != ':') skip_ws();
      if (!consume_delimiter(':')) return false;
      if (!consume_delimiter(' ')) skip_ws();
      if (!scan_plain_string(value)) return false;
      out.entries().emplace_back(key, value);
      if (!consume_comma()) return consume_delimiter('}');
    }
  }

  // This cursor only knows the logical end, even for padded input.
  using Local = EntryInput<json::Reader<json::ReaderOptions{.check_utf8 = CheckUtf8}>>;

  template <class F>
  static constexpr auto field_kind =
      Local::template LocalValueTraits<typename F::value_type::decoder_type>::kind;

  template <class F>
  static constexpr bool row_storage =
      field_kind<std::remove_cvref_t<F>> == Local::LocalKind::NumberSpan ||
      ::hosq::detail::document_text<typename std::remove_cvref_t<F>::value_type::decoder_type>;

  // No user pipeline, aliases, optional fields or nested object decoders.
  // Decode directly into unpublished rows and retain their view storage.
  template <class E>
  static consteval auto array_row() -> bool {
    using Row = typename E::storage_type;
    constexpr bool object = []<auto... Steps>(Pipeline<Steps...>*) -> auto {
      return sizeof...(Steps) == 3 &&
             (std::same_as<std::remove_cvref_t<decltype(Steps)>, scan::detail::ScanObject> || ...);
    }(static_cast<typename E::decoder_type*>(nullptr));
    if constexpr (!object || !std::is_aggregate_v<Row> || !::hosq::detail::AsNamedEntryTupleT<Row>) {
      return false;
    } else {
      // Only instantiate decode::to for a supported aggregate.
      if constexpr (!std::same_as<typename E::decoder_type,
                                  std::remove_cvref_t<decltype(scan::object | decode::to<Row> |
                                                               store::assign)>>)
        return false;
      else {
        using Tuple = decltype(::hosq::detail::as_tuple(std::declval<Row&>()));
        if constexpr (::hosq::detail::tuple_has_aliases_v<Tuple>) {
          return false;
        } else {
          return []<class... F>(std::tuple<F...>*) -> auto {
            constexpr std::array keys{std::remove_cvref_t<F>::key_literal.view()...};
            if (keys.size() > 64) return false;
            for (std::size_t i = 0; i < keys.size(); ++i) {
              if (::hosq::detail::string_codec::copyable_prefix<false>(keys[i]) != keys[i].size())
                return false;
              for (std::size_t j = 0; j < i; ++j)
                if (keys[i] == keys[j]) return false;
            }
            return ((!::hosq::detail::IsOptionalField<std::remove_cvref_t<F>>::value) && ...) &&
                   ((row_storage<F>) || ...) &&
                   ((row_storage<F> ||
                     (is_direct_entry<F>() && Local::template is_local_value_pipeline<
                                                  typename std::remove_cvref_t<F>::value_type>())) &&
                    ...);
          }(static_cast<Tuple*>(nullptr));
        }
      }
    }
  }

  template <class Vec>
  auto read_rows(Vec& out, std::size_t depth) -> bool {
    skip_ws();
    const char* start = p;
    if (p != end && *p == ']') return true;
    // Keep one cursor per numeric span, indexed by field even if the wire
    // order changes. Only the Document retains the allocated elements.
    using Row = typename Vec::value_type;
    using Fields = decltype(::hosq::detail::as_tuple(std::declval<Row&>()));
    auto blocks = []<class... F>(std::tuple<F...>*) -> auto {
      auto block = []<class Field>() -> auto {
        if constexpr (field_kind<Field> == Local::LocalKind::NumberSpan) {
          using Pipe = typename Field::value_type::decoder_type;
          return std::span<typename Local::template LocalValueTraits<Pipe>::elem_type>{};
        } else {
          return std::tuple<>{};
        }
      };
      return std::make_tuple(block.template operator()<std::remove_cvref_t<F>>()...);
    }(static_cast<Fields*>(nullptr));
    const char* resume = p;
    for (;;) {
      if (out.size() == 8 && out.capacity() == 8)
        ::hosq::detail::direct_text::reserve_rows(out, start, p, end, 4 * 1024 * 1024);
      // Discard only the current row's deferred writes on a partial match.
      const auto saved = pending;
      if (!compact_record(out.emplace_back(), depth, &blocks)) {
        pending = saved;
        out.pop_back();
        break;
      }
      resume = p;
      skip_ws();
      if (p == end) break;
      if (*p == ']') return true;
      if (*p++ != ',') break;
      skip_ws();
    }
    p = resume;
    return false;
  }

  template <std::size_t I, class F, class Blocks>
  HOSQ_ALWAYS_INLINE auto record_value(F& field, std::size_t depth, Blocks* blocks) -> bool {
    if constexpr (::hosq::detail::document_text<typename F::value_type::decoder_type>)
      return document_text(*field);
    else if constexpr (!std::same_as<Blocks, std::nullptr_t>)
      return Local::template try_decode_local_value<true>(
          ::hosq::detail::EntryAccess::value_elem(field), p, end, true, storage,
          &std::get<I>(*blocks));
    else
      return parse_elem_storage<typename F::value_type::decoder_type>(*field, depth + 1);
  }

  // Resume at the delimiter before the first unmatched key. The prefix
  // already filled fields [0, done). No field is decoded twice.
  template <class Obj, class Blocks = std::nullptr_t>
  [[gnu::noinline]] auto record_tail(Obj& obj, std::size_t depth, std::size_t done, Blocks* blocks)
      -> bool {
    auto fields = ::hosq::detail::as_tuple(obj);
    constexpr auto count = std::tuple_size_v<decltype(fields)>;
    constexpr bool local_only = !std::same_as<Blocks, std::nullptr_t>;
    std::uint64_t seen = (std::uint64_t{1} << done) - 1;
    bool ok = false;
    const char* escaped_end = nullptr;
    auto make = [&]<std::size_t I>() -> auto {
      using E = std::remove_cvref_t<std::tuple_element_t<I, decltype(fields)>>;
      return meta::make_handler<E::key_literal>([&]() HOSQ_ALWAYS_INLINE_ATTR -> auto {
        constexpr auto bit = std::uint64_t{1} << I;
        if (seen & bit) return;
        p = escaped_end ? escaped_end : p + E::key_literal.size() + 1;
        if (local_only && p < end && *p == ':') {
          ++p;
          if (p < end && static_cast<unsigned char>(*p) <= ' ') skip_ws();
        } else {
          skip_ws();
          if (p == end) return;
          const auto delimiter = *p++;
          if (delimiter != ':') return;
          skip_ws();
        }
        seen |= bit;
        ok = record_value<I>(std::get<I>(fields), depth, blocks);
      });
    };
    auto handlers = [&]<std::size_t... I>(std::index_sequence<I...>) -> auto {
      return std::tuple{make.template operator()<I>()...};
    }(std::make_index_sequence<count>{});
    for (; done < count; ++done) {
      if (local_only && end - p >= 2 && p[0] == (done ? ',' : '{') && p[1] == '"')
        p += 2;
      else {
        skip_ws();
        if (p == end) return false;
        const auto opening = *p++;
        if (opening != (done ? ',' : '{')) return false;
        skip_ws();
        if (p == end) return false;
        const auto delimiter = *p++;
        if (delimiter != '"') return false;
      }
      ok = false;
      if (!meta::match_terminated<'"'>(std::string_view(p, static_cast<std::size_t>(end - p)),
                                       handlers, [](std::size_t) -> auto {})) {
        // Resolve an escaped key at the current cursor without discarding
        // the already decoded fields or previous rows.
        std::uint32_t length{};
        auto hint = ::hosq::detail::kDomPlainJsonString;
        escaped_end = json_dom_detail::inspect_string<CheckUtf8>(p, p, end, length, hint);
        if (!escaped_end || hint != ::hosq::detail::kDomDeferredString) return false;
        constexpr auto capacity = []<class... F>(std::tuple<F...>*) -> auto {
          return std::max({std::size_t{1}, std::remove_cvref_t<F>::key_literal.size()...});
        }(static_cast<decltype(fields)*>(nullptr));
        std::array<char, capacity> name{};
        if (length > capacity) return false;
        json_dom_detail::restore_string<true>(p, escaped_end, name.data(), length);
        if (!meta::match(std::string_view(name.data(), length), handlers)) return false;
        escaped_end = nullptr;
      }
      if (!ok) return false;
    }
    skip_ws();
    if (p == end) return false;
    return *p++ == '}';
  }

  // Return the number of matched fields. A key mismatch leaves p at the
  // first unmatched prefix. A failed value is final for this direct attempt
  // and must never be retried as a different key.
  template <bool Compact, class Fields, class Blocks = std::nullptr_t>
  HOSQ_ALWAYS_INLINE auto ordered_prefix(Fields& fields, std::size_t depth, Blocks* blocks = nullptr)
      -> std::optional<std::size_t> {
    constexpr auto count = std::tuple_size_v<Fields>;
    std::optional<std::size_t> done = count;
    auto member = [&]<std::size_t I>() HOSQ_ALWAYS_INLINE_ATTR -> bool {
      auto& field = std::get<I>(fields);
      using E = std::remove_cvref_t<decltype(field)>;
      // Compact records include the delimiter in the key comparison.
      // General objects have already consumed the opening brace.
      if constexpr (!Compact && I > 0) {
        if (!consume_comma()) {
          done.reset();
          return false;
        }
      }
      constexpr auto &prefix = json::detail::member_prefix < E::key_literal, I == 0 ? '{' : ',' > ;
      constexpr auto offset = Compact ? 0u : 1u;
      constexpr auto length = prefix.size() - offset;
      if (static_cast<std::size_t>(end - p) < length ||
          std::memcmp(p, prefix.data() + offset, length) != 0) {
        done = I;
        return false;
      }
      p += length;
      if constexpr (Compact) {
        if (p != end && static_cast<unsigned char>(*p) <= ' ') skip_ws();
      } else if (!consume_delimiter(' ')) {
        skip_ws();
      }
      if (record_value<I>(field, depth, blocks)) return true;
      done.reset();
      return false;
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> auto {
      (void)(member.template operator()<I>() && ...);
    }(std::make_index_sequence<count>{});
    return done;
  }

  template <class Obj, class Blocks = std::nullptr_t>
  HOSQ_ALWAYS_INLINE auto compact_record(Obj& obj, std::size_t depth, Blocks* blocks = nullptr)
      -> bool {
    auto fields = ::hosq::detail::as_tuple(obj);
    const auto done = ordered_prefix<true>(fields, depth, blocks);
    if (!done) return false;
    if (*done != std::tuple_size_v<decltype(fields)>) return record_tail(obj, depth, *done, blocks);
    if (p != end && *p != '}') skip_ws();
    return consume_delimiter('}');
  }

  template <class Row>
  static consteval auto flat_row() -> bool {
    if constexpr (!IsDirectObject<Row>::value)
      return false;
    else {
      using Tuple = decltype(::hosq::detail::as_tuple(std::declval<Row&>()));
      if constexpr (::hosq::detail::tuple_has_aliases_v<Tuple>) return false;
      return []<class... Fields>(std::tuple<Fields...>*) -> auto {
        constexpr std::array keys{std::remove_cvref_t<Fields>::key_literal.view()...};
        for (std::size_t i = 0; i < keys.size(); ++i)
          for (std::size_t j = 0; j < i; ++j)
            if (keys[i] == keys[j]) return false;
        return (
            (std::is_arithmetic_v<typename std::remove_cvref_t<Fields>::value_type::storage_type> ||
             std::same_as<typename std::remove_cvref_t<Fields>::value_type::storage_type,
                          std::string> ||
             ::hosq::detail::document_text<
                 typename std::remove_cvref_t<Fields>::value_type::decoder_type>) &&
            ...);
      }(static_cast<Tuple*>(nullptr));
    }
  }

  // On a late mismatch resume at the delimiter after the last complete
  // row. The outer object and its array are the only open containers.
  template <class E, class Vec, class Reader>
  HOSQ_COLD_NOINLINE auto finish_rows(Vec& rows, Reader& reader, typename Reader::state_type& state,
                                      std::string_view input) -> bool {
    reader.reset(state, input);
    state.ctx_size = 2;
    state.ctx_stack[0] = 1;
    state.ctx_stack[1] = 0;
    state.pos = p;
    state.expect = json::JsonFastExpect::comma_delimiter;
    while (hosq::next_token<Expect::next_element_or_end>(reader, state)) {
      if (state.current.type == TokenType::ArrayEnd) {
        p = state.pos - 1;
        return true;
      }
      ::hosq::detail::decode_storage<E>(rows.emplace_back(), reader, state);
      if (::hosq::detail::reader_error(reader, state)) return false;
    }
    return false;
  }

  // Publish only a complete document. A mismatch leaves the destination
  // untouched for normal projection, duplicate checks and diagnostics.
  template <class Entry, class Reader>
  auto flat_document(Entry& entry, Reader& reader, typename Reader::state_type& state,
                     std::string_view input) -> bool {
    using Result = typename Entry::value_type::storage_type;
    using Row = typename Result::value_type;
    constexpr bool span = std::same_as<Result, std::span<const Row>>;
    using Info = IsDirectContainerPipe<typename Entry::value_type::decoder_type>;
    constexpr bool use_blocks = []() -> bool {
      if constexpr (requires { typename Info::elem_type; } && MaxDepth >= 4)
        return array_row<typename Info::elem_type>();
      else
        return false;
    }();
    if constexpr (MaxDepth < 3 || ::hosq::detail::has_field_aliases_v<Entry> ||
                  (!flat_row<Row>() && !use_blocks))
      return false;
    else {
      constexpr auto key = Entry::key_literal.view();
      skip_ws();
      if (!consume_delimiter('{')) return false;
      skip_ws();
      std::string_view name;
      if (!scan_plain_string(name) || name != key) return false;
      skip_ws();
      if (!consume_delimiter(':')) return false;
      skip_ws();
      if (!consume_delimiter('[')) return false;
      skip_ws();
      const char* const start = p;
      if constexpr (span) {
        if (!storage) return false;
      }
      decltype(auto) rows = [&]() -> decltype(auto) {
        if constexpr (span)
          return storage->make_array<Row>(8);
        else
          return Result{};
      }();
      if constexpr (use_blocks) {
        if (!read_rows(rows, 2) &&
            (rows.empty() || !finish_rows<typename Info::elem_type>(rows, reader, state, input)))
          return false;
      } else if (p != end && *p != ']') {
        for (;;) {
          if (rows.size() == 8)
            ::hosq::detail::direct_text::reserve_rows(rows, start, p, end, 4 * 1024 * 1024);
          if (!compact_record(rows.emplace_back(), 2)) return false;
          if (p != end && *p != ',') skip_ws();
          if (p == end || *p != ',') break;
          ++p;
          if (p != end && *p != '{') skip_ws();
        }
      }
      if (!consume_delimiter(']')) return false;
      skip_ws();
      if (!consume_delimiter('}')) return false;
      skip_ws();
      if (p != end) return false;
      if constexpr (span)
        *entry = Result(rows);
      else
        *entry = std::move(rows);
      return true;
    }
  }

  template <class Obj>
  HOSQ_ALWAYS_INLINE auto parse_object(Obj& obj, std::size_t depth) -> bool {
    if (depth >= MaxDepth || p >= end || *p != '{') return false;
    ++p;
    skip_ws();
    auto tup = ::hosq::detail::as_tuple(obj);
    constexpr std::size_t kCount = std::tuple_size_v<decltype(tup)>;
    constexpr auto required_mask = ::hosq::detail::direct_text::required_mask<decltype(tup)>();

    if (p < end && *p == '}') {
      ++p;
      return required_mask == 0;
    }

    const auto done = ordered_prefix<false>(tup, depth);
    if (!done) return false;
    if (*done == kCount) [[likely]] {
      skip_ws();
      return consume_delimiter('}');
    }
    std::uint64_t seen = (std::uint64_t{1} << *done) - 1;

    // Direct entries have plain ASCII keys. Compare the literal and its
    // closing quote together instead of scanning to find the key length.
    // Unknown or escaped names fall back to the normal reader.
    for (;;) {
      if (end - p < 2) return false;
      const auto delimiter = *p++;
      if (delimiter != '"') return false;
      bool field_ok = false;
      [&]<std::size_t... I>(std::index_sequence<I...>) HOSQ_ALWAYS_INLINE_ATTR -> auto {
        auto try_one = [&]<std::size_t Idx>() HOSQ_ALWAYS_INLINE_ATTR -> bool {
          auto& entry = std::get<Idx>(tup);
          using Raw = std::remove_cvref_t<decltype(entry)>;
          constexpr auto key = Raw::key_literal.view();
          if constexpr (!key.empty()) {
            if (*p != key.front()) return false;
          }
          if (static_cast<std::size_t>(end - p) <= key.size() || p[key.size()] != '"' ||
              std::memcmp(p, key.data(), key.size()) != 0)
            return false;
          constexpr auto bit = std::uint64_t{1} << Idx;
          if (seen & bit) return true;
          seen |= bit;
          p += key.size() + 1;
          if (p != end && *p != ':') skip_ws();
          if (p == end) return true;
          const auto delimiter = *p++;
          if (delimiter != ':') return true;
          if (p != end && static_cast<unsigned char>(*p) <= ' ') skip_ws();
          using ValElem = typename Raw::value_type;
          field_ok = parse_elem_storage<typename ValElem::decoder_type>(*entry, depth + 1);
          return true;
        };
        (void)(try_one.template operator()<I>() || ...);
      }(std::make_index_sequence<kCount>{});
      if (!field_ok) return false;

      if (!consume_comma()) return consume_delimiter('}') && (seen & required_mask) == required_mask;
    }
  }
};

}  // namespace json_direct_detail

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <bool CheckDuplication>
auto EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::try_decode_dom(
    std::string_view in, ::hosq::detail::DomData& data) -> bool {
  if (!::hosq::detail::use_fast_paths || in.empty() || in.size() >= (std::size_t{1} << 31) ||
      Depth == 0 || !Reader::is_round_to_nearest())
    return false;
  const char* p = in.data();
  const char* const e = p + in.size();
  while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  if (p == e || (*p != '{' && *p != '[')) return false;
  const bool root_is_obj = (*p == '{');
  ++p;
  const auto remaining = static_cast<std::size_t>(e - p);
  if (!data.nodes.empty()) return false;
#if ((defined(__ARM_NEON) && defined(__AARCH64EL__)) ||   \
     (HOSQ_X86_AVX2_AVAILABLE && defined(__x86_64__))) && \
    defined(__cpp_lib_string_resize_and_overwrite) &&     \
    __cpp_lib_string_resize_and_overwrite >= 202110L
  if constexpr (Mode == json::WhitespaceMode::Auto) {
    using Parser = json_dom_detail::DirectJsonDomParser<Reader, false, CheckDuplication>;
    if (remaining >= Parser::kMinIndexedBytes &&
        Parser::index_bytes(remaining) <= Parser::kMaxIndexBytes
#if HOSQ_X86_AVX2_AVAILABLE && defined(__x86_64__)
        && ::hosq::detail::cpu_supports_avx2()
#endif
        && Parser::prefer_index(p, remaining)) {
      if (!data.nodes.capacity()) data.nodes.reserve(remaining / 6 + 16);
      const auto* marks = Parser::build_stops(data.arena, p, remaining);
      char* cursor = data.arena.data();
      Parser parser{.data = &data, .base = cursor, .end = cursor + remaining, .max_depth = Depth};
      if (parser.parse_indexed(root_is_obj, marks)) {
        data.arena.resize(remaining + 16);
        return true;
      }
      // Retry through the usual diagnostic parser on the original input.
      data = {};
      return false;
    }
  }
#endif
  char* const base = json_dom_detail::copy_dom_input(data, p, remaining);
  json_dom_detail::DirectJsonDomParser<Reader, false, CheckDuplication> parser{
      .data = &data, .base = base, .end = base + remaining, .max_depth = Depth};
  if (parser.template parse_in_place<Mode>(root_is_obj)) return true;
  data = {};
  return false;
}

template <std::size_t Depth, json::InputPadding Padding, json::WhitespaceMode Mode,
          FrameStorage StorageMode, bool Jit, bool CheckUtf8>
template <class T>
auto EntryInput<json::FastReader<Depth, Padding, Mode, StorageMode, Jit, CheckUtf8>>::
    try_decode_document(Reader& reader, typename Reader::state_type& state, std::string_view in,
                        T& out) const -> bool {
  if constexpr (std::same_as<T, ::hosq::Elem<::hosq::decode::dom | ::hosq::store::assign,
                                             ::hosq::encode::dom>>) {
    return try_decode_dom(in, ::hosq::detail::DomInternalAccess::storage(out.value()));
  }
  if constexpr (!json_direct_detail::IsDirectObject<T>::value) {
    return false;
  } else {
    // Short decimals use hardware division only under round-to-nearest.
    if (in.empty() || !Reader::is_round_to_nearest()) return false;
    json_direct_detail::DirectJsonParser<Depth, CheckUtf8> parser{in.data(), in.data() + in.size(),
                                                                  state.document_storage};
    if (state.document_storage) {
      auto input = state.document_storage->input();
      parser.defer_text = input.data() == in.data() && input.size() == in.size();
    }
    if constexpr (json_direct_detail::is_single_array_root<T>()) {
      if (!parser.flat_document(std::get<0>(::hosq::detail::as_tuple(out)), reader, state, in)) {
        if (parser.storage) parser.storage->discard_decoded();
        return false;
      }
    } else {
      parser.skip_ws();
      const bool parsed = parser.parse_object(out, 0);
      if (parsed) parser.skip_ws();
      if (!parsed || parser.p != parser.end) {
        out = T{};
        if (parser.storage) parser.storage->discard_decoded();
        return false;
      }
    }
    json_direct_detail::commit_text(parser.pending, parser.end);
    return true;
  }
}

}  // namespace hosq::ext

namespace hosq::json {

template <ReaderConcept Base>
void detail::DuplicateCheckingReader<Base>::reset(state_type& state, input_type input) {
  state.stack.clear();
  state.name.clear();
  base_.reset(state.cursor, input);
}

template <ReaderConcept Base>
auto detail::DuplicateCheckingReader<Base>::next_token_impl(state_type& state) -> bool {
  if (!base_.next_token(state.cursor)) return false;
  const auto& token = current_token(state);
  if (token.type == TokenType::ObjectEnd || token.type == TokenType::ArrayEnd) {
    state.stack.pop_back();
    return true;
  }
  if (token.type == TokenType::Scalar) {
    // Resolve lazy tokens before handing them to generic typed and DOM steps.
    ::hosq::detail::resolve_dom_scalar_token(base_, state.cursor);
    if (base_.error(state.cursor)) return false;
  }
  if (!state.stack.empty() && state.stack.back().object) {
    auto& frame = state.stack.back();
    if (frame.key) {
      const auto raw = input(state).as_string_view().substr(token.offset, token.length);
      if (!::hosq::detail::string_codec::unescape_json_string<options.check_utf8>(raw, state.name)) {
        report_error(state, {ErrorCode::invalid_escape, token.offset, "invalid JSON string body"});
        return false;
      }
      if (!frame.names.insert(state.name).second) {
        report_error(state, {ErrorCode::duplicate_member, token.offset, "duplicate DOM map key"});
        return false;
      }
    }
    frame.key = !frame.key;
  }
  if (token.type == TokenType::ObjectBegin || token.type == TokenType::ArrayBegin)
    state.stack.push_back({token.type == TokenType::ObjectBegin, true, {}});
  return true;
}

}  // namespace hosq::json
