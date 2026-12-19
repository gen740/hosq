#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/detail/conversion/escape_string.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/encode_fwd.hh"
#include "hosq/detail/input_view.hh"
#include "hosq/detail/native_encode.hh"
#include "hosq/detail/type_traits.hh"
#include "hosq/detail/writer_storage.hh"
#include "hosq/writer_base.hh"

namespace hosq::detail {

// JSON and TOML basic strings share these escapes. Escaping DEL also keeps
// the result valid in TOML 1.0, which forbids a literal U+007F.
inline auto quoted_string(std::string_view input) -> std::string {
  return "\"" + escaped_string_body(input) + "\"";
}

// Shared reservation/error/size mechanics; syntax and scalar representations
// stay with the concrete writer. Low-level scalar reservations contain raw
// semantic strings (context 1), not text or pre-encoded binary numbers.
template <class Derived, std::size_t MaxOutput>
class SemanticWriter {
 public:
  using output_type = std::string_view;
  using buffer_type = std::span<char>;
  static constexpr bool unbounded_output = MaxOutput == std::numeric_limits<std::size_t>::max();

 private:
  friend Derived;
  template <class, std::size_t, bool>
  friend class BufferedBinaryWriter;

  explicit SemanticWriter(std::string& output) : output_(output) { (void)room(0); }

 public:
  ~SemanticWriter() = default;
  SemanticWriter(const SemanticWriter&) = delete;
  auto operator=(const SemanticWriter&) -> SemanticWriter& = delete;
  SemanticWriter(SemanticWriter&&) = delete;
  auto operator=(SemanticWriter&&) -> SemanticWriter& = delete;

  [[nodiscard]] auto output() const noexcept -> output_type { return output_; }

  [[nodiscard]] auto error() const -> Error { return path_.diagnostic(error_); }

  auto append_error_parent(PathSegment segment) -> void {
    path_.reversed.push_back(std::move(segment));
  }

  void report_error(Error error) noexcept {
    if (!error_) error_ = error;
  }

  HOSQ_ALWAYS_INLINE auto write(const WriteRequest& request) -> buffer_type {
    if (!ready()) [[unlikely]]
      return {};
    if (request.type != TokenType::Scalar) [[likely]] {
      if (request.context || request.length) [[unlikely]] {
        fail(ErrorCode::invalid_token, "structural tokens require zero length/context");
        return {};
      }
      static_cast<Derived&>(*this).write_structure(request.type);
      return {};
    }
    return write_scalar_reservation(request);
  }

  HOSQ_COLD_NOINLINE auto write_scalar_reservation(const WriteRequest& request) -> buffer_type {
    if (request.context != 1 || request.length == unresolved_length) {
      fail(ErrorCode::invalid_token, "reserve strings with context 1; use typed scalar methods");
      return {};
    }
    if (request.length > MaxOutput || request.length > scratch_.max_size()) {
      fail(ErrorCode::output_too_large, "string reservation exceeds output limit");
      return {};
    }
    if (!static_cast<Derived&>(*this).check_string_size(request.length) || !room(request.length))
      return {};
    scratch_.resize(request.length);
    pending_ = true;
    return {scratch_.data(), scratch_.size()};
  }

  auto commit(std::size_t written) -> bool {
    if (error_) return false;
    if (!pending_ || written > scratch_.size())
      return fail(ErrorCode::invalid_state, "commit without matching string reservation");
    scratch_.resize(written);
    pending_ = false;
    return static_cast<Derived&>(*this).write_string(scratch_);
  }

 protected:
  HOSQ_COLD_NOINLINE auto fail(ErrorCode code, std::string_view why) -> bool {
    if (!error_) error_ = ErrorInfo{.code = code, .offset = output_.size(), .detail = why};
    return false;
  }

  HOSQ_ALWAYS_INLINE auto ready() -> bool {
    if (error_) [[unlikely]]
      return false;
    if (finished_ || pending_) [[unlikely]]
      return fail(ErrorCode::invalid_state, "writer has finished or has an uncommitted string");
    return true;
  }

  auto room(std::size_t count) -> bool {
    const auto limit = MaxOutput < output_.max_size() ? MaxOutput : output_.max_size();
    if (output_.size() > limit || count > limit - output_.size())
      return fail(ErrorCode::output_too_large, "writer output limit");
    return true;
  }

  [[nodiscard]] auto aliases_output(std::string_view value) const noexcept -> bool {
    if (value.empty() || output_.empty()) return false;
    const auto* base = output_.data();
    const std::less<> before;
    return !before(value.data(), base) && before(value.data(), base + output_.size());
  }

  auto append(std::string_view bytes) -> bool {
    if (!room(bytes.size())) return false;
    output_.append(bytes);
    return true;
  }

  auto byte(unsigned value) -> bool {
    if (!room(1)) return false;
    output_.push_back(static_cast<char>(value));
    return true;
  }

  auto append_quoted_string(std::string_view value) -> bool {
    bool plain = true;
    for (unsigned char c : value) {
      if (c < 0x20 || c == '"' || c == '\\' || c == 0x7f) {
        plain = false;
        break;
      }
    }
    if (plain) {
      if (!room(value.size() + 2)) return false;
      output_.push_back('"');
      output_.append(value);
      output_.push_back('"');
      return true;
    }
    const auto escaped = quoted_string(value);
    return append(escaped);
  }

  auto integer_bytes(std::uint64_t value, unsigned n, bool little = false) -> bool {
    if (!room(n)) return false;
    if constexpr (std::endian::native == std::endian::little) {
      if (little) {
        std::array<char, 8> data{};
        std::memcpy(data.data(), &value, 8);
        output_.append(data.data(), n);
        return true;
      }
    }
    std::array<char, 8> data{};
    for (unsigned i = 0; i < n; ++i)
      data[i] = static_cast<char>(value >> (8 * (little ? i : n - i - 1)));
    output_.append(data.data(), n);
    return true;
  }

  auto valid_string(std::string_view text) -> bool {
    if (!static_cast<Derived&>(*this).check_string_size(text.size())) return false;
    if (Derived::options.check_utf8 && !short_ascii(text) &&
        invalid_utf8_offset(text) != text.size())
      return fail(ErrorCode::invalid_utf8, "writer string must be valid UTF-8");
    return true;
  }

  template <class T>
  auto binary_double(T value, double& out) -> bool {
    if (std::isfinite(value) &&
        (value < -std::numeric_limits<double>::max() || value > std::numeric_limits<double>::max()))
      return fail(ErrorCode::out_of_range, "floating value exceeds binary64 range");
    out = static_cast<double>(value);
    if constexpr (sizeof(T) > sizeof(double)) {
      if (std::isfinite(value) && static_cast<T>(out) != value)
        return fail(ErrorCode::out_of_range, "floating value is not representable as binary64");
    }
    return true;
  }

 private:
  std::string& output_;
  bool finished_ = false;

  template <class>
  friend struct WriterErrorAccess;

  std::string scratch_;
  bool pending_ = false;
  ::hosq::detail::WriterErrorPath path_;
  ErrorInfo error_ = ErrorInfo::ok();
};

// Deduction also accepts concrete writers derived from SemanticWriter, keeping
// their diagnostic access internal without adding a public accessor.
template <class Derived, std::size_t MaxOutput>
auto semantic_writer_base(const SemanticWriter<Derived, MaxOutput>& writer
                          [[clang::lifetimebound]]) noexcept
    -> const SemanticWriter<Derived, MaxOutput>& {
  return writer;
}

template <class Derived, std::size_t MaxOutput>
auto semantic_writer_base(SemanticWriter<Derived, MaxOutput>& writer) noexcept
    -> SemanticWriter<Derived, MaxOutput>& {
  return writer;
}

template <class W>
  requires requires(const W& writer) {
    semantic_writer_base(writer);
    requires std::is_same_v<
        decltype(&W::error),
        decltype(&std::remove_cvref_t<decltype(semantic_writer_base(writer))>::error)>;
    requires std::is_same_v<
        decltype(&W::report_error),
        decltype(&std::remove_cvref_t<decltype(semantic_writer_base(writer))>::report_error)>;
  }
struct WriterErrorAccess<W> {
  static auto get(const W& writer) noexcept -> ErrorState {
    return {semantic_writer_base(writer).error_.code};
  }

  static void report(W& writer, ErrorInfo error) noexcept {
    auto& base = semantic_writer_base(writer);
    if (!base.error_) base.error_ = error;
  }

  // An internal transaction starts with no latched diagnostic. Its failed
  // attempt must not contribute to the error reported by a replay.
  static void discard_speculative_error(W& writer) noexcept {
    auto& base = semantic_writer_base(writer);
    base.error_ = ErrorInfo::ok();
    base.path_.reversed.clear();
  }
};

}  // namespace hosq::detail

namespace hosq::detail {

// Reusable native step. Format-specific specializations inherit this overload
// so unsupported schemas keep the original (const, non-copying) path.
template <class W, auto Step>
struct SemanticEncodeStep {
  template <class T>
  static HOSQ_ALWAYS_INLINE auto encode(const T& input, W& writer) -> void {
    using StepT = std::remove_cvref_t<decltype(Step)>;
    if constexpr (requires {
                    typename T::value_type;
                    requires is_writer_sequence_v<T>;
                    typename StepT::element_type;
                    requires std::same_as<
                        StepT, encode::detail::TypedArrayImpl<typename StepT::element_type>>;
                  }) {
      using Elem = typename StepT::element_type;
      using Item = typename T::value_type;
      if constexpr (DefaultValueElement<W, Elem> && NativeValueEncoder<W> &&
                    std::same_as<Item, typename Elem::storage_type>) {
        if constexpr (requires { writer.try_write_real_array(std::span<const Item>(input)); }) {
          // A speculative bulk writer may decline before touching the stream.
          if (writer.try_write_real_array(std::span<const Item>(input))) return;
        }
        // A bounded bulk write can lose the failing element's path. Only
        // speculate on a span if the writer can decline before committing.
        constexpr bool span = std::same_as<T, std::span<const Item>>;
        if constexpr (span && requires { writer.try_write_signed_array(input); }) {
          if (writer.try_write_signed_array(input)) return;
        }
        if constexpr ((!span || W::unbounded_output) &&
                      requires { writer.write_number_array(std::span<const Item>(input)); }) {
          (void)writer.write_number_array(std::span<const Item>(input));
          return;
        }
      }
    }
    auto& mutable_input = const_cast<T&>(input);  // NOLINT
    EncodeContext<T, W> ctx{mutable_input, writer};
    Step(input, ctx);
  }
};

}  // namespace hosq::detail

namespace hosq::ext {

template <class W, auto Step>
  requires(requires(W& w) { ::hosq::detail::semantic_writer_base(w); } &&
           ::hosq::detail::IsReadOnlySemanticEncodeStep<std::remove_cvref_t<decltype(Step)>>::value)
struct EncodePipeline<W, Pipeline<Step>> : ::hosq::detail::SemanticEncodeStep<W, Step> {
  using default_pipeline = EncodePipeline;
};

}  // namespace hosq::ext
