#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "hosq/context.hh"
#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/document_storage.hh"
#include "hosq/dom.hh"
#include "hosq/error.hh"
#include "hosq/extended_value_types.hh"
#include "hosq/format/json/detail/token_input.hh"
#include "hosq/pipeline.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/pipeline/string.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"
#include "hosq/value_types.hh"
#include "hosq/view.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

namespace ext {

/// Default format-independent DOM capture fallback. Format backends may
/// specialize this extension point for faster direct tape construction.
template <class R, bool CheckDuplication = false>
struct DecodeDomDefault {
  template <class T, TryPhase Phase>
  auto operator()(const ObjectView&, DecodeContext<T, R, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ArrayView&, DecodeContext<T, R, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, DecodeContext<T, R, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(const ScalarView&, const DecodeContext<T, R, Phase>& ctx,
                  std::size_t max_depth = 128) const -> Dom;

  template <class T, TryPhase Phase>
  auto operator()(DecodeContext<T, R, Phase>& ctx, std::size_t max_depth = 128) const -> Dom;

 private:
  static auto capture(R& reader, typename R::state_type& state, std::size_t max_depth) -> Dom;
};

template <class R, bool CheckDuplication = false>
struct DecodeDom : DecodeDomDefault<R, CheckDuplication> {};

}  // namespace ext

namespace decode {
namespace detail {

template <std::size_t MaxDepth = 128>
struct DecodeDomImpl {
  template <class View, class Context>
    requires(std::same_as<std::remove_cvref_t<View>, ScalarView> ||
             (!std::is_const_v<Context> && (std::same_as<std::remove_cvref_t<View>, ObjectView> ||
                                            std::same_as<std::remove_cvref_t<View>, ArrayView>)))
  auto operator()(const View& view, Context& ctx) const -> Dom;

  template <class Context>
    requires(!std::is_const_v<Context>)
  auto operator()(Context& ctx) const -> Dom;
};

}  // namespace detail

/// Capture any value (or the value already checked by scan::object/array/scalar)
/// into a format-independent hosq::Dom.
inline constexpr auto dom = step<detail::DecodeDomImpl<128>>;

template <std::size_t MaxDepth>
inline constexpr auto dom_with_depth = step<detail::DecodeDomImpl<MaxDepth>>;

}  // namespace decode

namespace encode {
namespace detail {

struct EncodeDomImpl {
  template <class Context>
  auto operator()(DomView dom, Context& ctx) const -> void;
};

}  // namespace detail

/// Encode a hosq::Dom or hosq::DomView value to any Writer.
inline constexpr auto dom = step<detail::EncodeDomImpl>;

}  // namespace encode

}  // namespace hosq

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::detail {

template <class R, class State>
void resolve_dom_scalar_token(R& reader, State& state) {
  DecodeContext<void, R> ctx{reader, state};
  if constexpr (requires { ext::ScanScalar<R>::resolved(ctx); })
    (void)ext::ScanScalar<R>::resolved(ctx);
  else
    (void)ext::ScanScalar<R>{}(ctx);
}

template <class T, class R, class State>
auto try_read_extended(R& reader, const State& state, T& out) -> bool {
  if constexpr (requires { reader.read_semantic(state, out); }) {
    if (reader.read_semantic(state, out)) return true;
    if constexpr (requires { reader.clear_error(state); }) reader.clear_error(state);
  }
  return false;
}

template <class R>
auto decode_dom_string_scalar(R& reader, typename R::state_type& state, std::string& out) -> bool {
  out.clear();
  resolve_dom_scalar_token(reader, state);
  if (reader_error(reader, state)) return false;
  if constexpr (requires { reader.read_string(state, out); }) {
    return reader.read_string(state, out);
  } else {
    DecodeContext<void, R> ctx{reader, state};
    const auto view = ext::ScanScalar<R>{}(ctx);
    if (reader_error(reader, state)) return false;
    std::string_view raw;
    if (!ext::DecodeStringSource<R>{}(view, ctx, raw)) return false;
    out.assign(raw);
    if constexpr (reader_traits_t<R>::format != Format::unknown) {
      out = ext::UnescapeString<R, reader_traits_t<R>::format>{}(std::move(out), ctx);
      if (reader_error(reader, state)) return false;
    }
    return true;
  }
}

// Only an exclusive root can donate storage. A failed speculative
// capture may fall back to an ordinary owning capture.
template <class State>
void prepare_dom_capture(DomData& data, const State& state, bool direct = false) {
  auto* doc = document_storage(state);
  if (!doc || !doc->destination()) return;
  auto& source = DomInternalAccess::storage(*doc->destination());
  data.take_nodes(source);
  if (direct && doc->input().size() < (std::uint64_t{1} << 48))
    data.wire.external = doc->input();
  else
    data.arena.swap(source.arena);
}

// Binary backends pass only validated, contiguous slices of the wire here.
// A nested or standalone capture must own its payload independently.
inline auto capture_slice(DomData& data, const void* ptr, std::size_t size) -> std::uint64_t {
  if (data.wire.external.empty()) return data.append_bytes(ptr, size);
  return static_cast<std::uint64_t>(static_cast<const char*>(ptr) - data.wire.external.data());
}

inline void push_dom_leaf(DomData& data, DomKind kind, std::uint8_t aux, std::uint32_t count,
                          std::uint64_t payload) {
  const auto next = static_cast<std::uint32_t>(data.nodes.size() + 1);
  data.nodes.push_back(::hosq::detail::DomNode::leaf(kind, aux, next, count, payload));
}

template <class R>
auto append_dom_string_node(DomData& data, R& reader, typename R::state_type& state,
                            std::string& scratch) -> bool {
  if constexpr (::hosq::detail::use_fast_paths && requires(std::string_view& text) {
                  { reader.read_decoded_string(state, text) } -> std::same_as<bool>;
                }) {
    std::string_view text;
    if (!reader.read_decoded_string(state, text)) return false;
    const auto off = data.append_bytes(text.data(), text.size());
    push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(text.size()), off);
    return true;
  }
  // Fast path for binary/native formats whose strings are unescaped UTF-8 slices
  // in the input buffer: validate directly and append into arena without
  // intermediate std::string allocations.
  if constexpr (reader_traits_t<R>::is_binary_format &&
                requires(std::string_view& sv) { reader.read_string_source(state, sv); }) {
    std::string_view sv;
    if (!reader.read_string_source(state, sv)) return false;
    const auto invalid = checks_utf8<R> ? invalid_utf8_offset(sv) : sv.size();
    if (invalid != sv.size()) {
      report_reader_error(reader, state,
                          {.code = ErrorCode::invalid_utf8,
                           .offset = reader.current_token(state).offset + invalid,
                           .detail = "invalid string UTF-8"});
      return false;
    }
    const auto off = data.append_bytes(sv.data(), sv.size());
    push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(sv.size()), off);
    return true;
  }
  if (!decode_dom_string_scalar(reader, state, scratch)) return false;
  const auto off = data.append_bytes(scratch.data(), scratch.size());
  push_dom_leaf(data, DomKind::String, 0, static_cast<std::uint32_t>(scratch.size()), off);
  return true;
}

template <class R>
auto append_dom_scalar(DomData& data, R& reader, typename R::state_type& state, std::string& scratch)
    -> bool {
  resolve_dom_scalar_token(reader, state);
  if (reader_error(reader, state)) return false;
  const auto& tok = reader.current_token(state);

  auto push_pod = [&]<class T>(DomKind kind, const T& val) -> bool {
    const auto off = data.append_bytes(&val, sizeof(T));
    push_dom_leaf(data, kind, 0, static_cast<std::uint32_t>(sizeof(T)), off);
    return true;
  };

  auto push_number = [&](const SemanticNumber& num) -> bool {
    if (const auto* i = std::get_if<std::int64_t>(&num.value)) {
      push_dom_leaf(data, DomKind::Int64, 0, 0, std::bit_cast<std::uint64_t>(*i));
    } else if (const auto* u = std::get_if<std::uint64_t>(&num.value)) {
      const auto kind = *u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                            ? DomKind::Int64
                            : DomKind::Uint64;
      push_dom_leaf(data, kind, 0, 0, *u);
    } else {
      const double d = std::get<double>(num.value);
      push_dom_leaf(data, DomKind::Double, 0, 0, std::bit_cast<std::uint64_t>(d));
    }
    return true;
  };

  if constexpr (reader_traits_t<R>::format == Format::json) {
    return ::hosq::detail::read_json_token(
        reader, state,
        [&]() -> bool { return append_dom_string_node(data, reader, state, scratch); },
        [&]<class T>(const T& value) -> bool {
          if constexpr (std::same_as<T, SemanticNumber>)
            return push_number(value);
          else if constexpr (std::same_as<T, bool>)
            push_dom_leaf(data, DomKind::Bool, static_cast<std::uint8_t>(value), 0, 0);
          else
            push_dom_leaf(data, DomKind::Null, 0, 0, 0);
          return true;
        });
  } else {
    using C = NativeContext;
    const auto ctx_kind = static_cast<C>(tok.context);
    switch (ctx_kind) {
      case C::null: {
        std::nullptr_t nil{};
        if constexpr (requires { reader.read_semantic(state, nil); }) {
          if (!reader.read_semantic(state, nil)) return false;
        }
        push_dom_leaf(data, DomKind::Null, 0, 0, 0);
        return true;
      }
      case C::boolean: {
        bool b = false;
        if constexpr (requires { reader.read_semantic(state, b); }) {
          if (!reader.read_semantic(state, b)) return false;
        } else {
          report_reader_error(reader, state,
                              {.code = ErrorCode::unsupported_type,
                               .offset = tok.offset,
                               .detail = "reader cannot decode boolean"});
          return false;
        }
        push_dom_leaf(data, DomKind::Bool, static_cast<std::uint8_t>(b ? 1 : 0), 0, 0);
        return true;
      }
      case C::number: {
        SemanticNumber num{};
        if constexpr (requires { reader.read_semantic(state, num); }) {
          if (!reader.read_semantic(state, num)) return false;
          return push_number(num);
        }
        report_reader_error(reader, state,
                            {.code = ErrorCode::unsupported_type,
                             .offset = tok.offset,
                             .detail = "reader cannot decode number"});
        return false;
      }
      case C::string: {
        return append_dom_string_node(data, reader, state, scratch);
      }
      case C::binary: {
        BytesValue bin;
        if constexpr (requires { reader.read_bytes(state, bin); }) {
          if (!reader.read_bytes(state, bin)) return false;
          const auto off = data.append_bytes(bin.value.data(), bin.value.size());
          push_dom_leaf(data, DomKind::Binary, bin.subtype,
                        static_cast<std::uint32_t>(bin.value.size()), off);
          return true;
        }
        report_reader_error(reader, state,
                            {.code = ErrorCode::unsupported_type,
                             .offset = tok.offset,
                             .detail = "reader cannot decode binary"});
        return false;
      }
      case C::datetime: {
        OffsetDateTimeValue odt{};
        if (try_read_extended(reader, state, odt)) return push_pod(DomKind::OffsetDateTime, odt);
        LocalDateTimeValue ldt{};
        if (try_read_extended(reader, state, ldt)) return push_pod(DomKind::LocalDateTime, ldt);
        LocalDateValue ld{};
        if (try_read_extended(reader, state, ld)) return push_pod(DomKind::LocalDate, ld);
        LocalTimeValue lt{};
        if (try_read_extended(reader, state, lt)) return push_pod(DomKind::LocalTime, lt);
        InstantValue inst{};
        if (try_read_extended(reader, state, inst)) return push_pod(DomKind::Instant, inst);
        report_reader_error(reader, state,
                            {.code = ErrorCode::unsupported_type,
                             .offset = tok.offset,
                             .detail = "reader cannot decode datetime"});
        return false;
      }
      case C::extension: {
        InstantValue inst{};
        if (try_read_extended(reader, state, inst)) return push_pod(DomKind::Instant, inst);
        Decimal128Value dec{};
        if (try_read_extended(reader, state, dec)) return push_pod(DomKind::Decimal128, dec);
        ObjectIdValue oid{};
        if (try_read_extended(reader, state, oid)) return push_pod(DomKind::ObjectId, oid);
        BsonTimestampValue ts{};
        if (try_read_extended(reader, state, ts)) return push_pod(DomKind::BsonTimestamp, ts);
        ExtensionValue ext{};
        if (try_read_extended(reader, state, ext)) {
          const auto off = data.append_bytes(ext.payload.data(), ext.payload.size());
          push_dom_leaf(data, DomKind::Extension, std::bit_cast<std::uint8_t>(ext.type),
                        static_cast<std::uint32_t>(ext.payload.size()), off);
          return true;
        }
        report_reader_error(reader, state,
                            {.code = ErrorCode::unsupported_type,
                             .offset = tok.offset,
                             .detail = "reader cannot decode extension"});
        return false;
      }
      case C::none: {
        return append_dom_string_node(data, reader, state, scratch);
      }
    }
    return false;
  }
}

// Indices remain valid when either the node vector or the string arena grows.
class DomKeySet {
 public:
  auto insert(const DomData& data, std::uint32_t key) -> bool {
    if (size_ < small_.size()) {
      const auto& current = data.nodes[key];
      // Equal strings have the same length and final byte. A clear bit
      // proves absence. On collision compare the actual keys as before.
      if (current.kind == DomKind::String) {
        const auto name = data.string_at(current);
        const unsigned tail = name.empty() ? 0u : static_cast<unsigned char>(name.back());
        const auto bit = std::uint64_t{1} << ((name.size() * 13 + tail) & 63);
        if (!(string_bits_ & bit)) {
          string_bits_ |= bit;
          small_[size_++] = key;
          return true;
        }
      }
      for (std::size_t i = 0; i < size_; ++i) {
        const auto& previous = data.nodes[small_[i]];
        if (current.kind == DomKind::String && previous.kind == DomKind::String) {
          if (current.count == previous.count && data.string_at(current) == data.string_at(previous))
            return false;
        } else if (DomInternalAccess::equal_keys(data, small_[i], key))
          return false;
      }
      small_[size_++] = key;
      return true;
    }
    if (size_ >= slots_.size() - slots_.size() / 4) grow(data);
    return insert_slot(data, key);
  }

 private:
  // Use node indices, not pointers into either growable backing store.
  // A hash selects a probe sequence only. Equality is always exact.
  auto insert_slot(const DomData& data, std::uint32_t key) -> bool {
    const auto mask = slots_.size() - 1;
    auto i = hash(data, key) & mask;
    while (slots_[i] != kDomNullIdx) {
      if (DomInternalAccess::equal_keys(data, slots_[i], key)) return false;
      i = (i + 1) & mask;
    }
    slots_[i] = key;
    ++size_;
    return true;
  }

  void grow(const DomData& data) {
    std::vector<std::uint32_t> old;
    old.swap(slots_);
    slots_.assign(old.empty() ? 32 : old.size() * 2, kDomNullIdx);
    auto put = [&](std::uint32_t key) -> void {
      const auto mask = slots_.size() - 1;
      auto i = hash(data, key) & mask;
      while (slots_[i] != kDomNullIdx) i = (i + 1) & mask;
      slots_[i] = key;
    };
    if (old.empty()) {
      for (auto key : small_) put(key);
    } else {
      for (auto key : old)
        if (key != kDomNullIdx) put(key);
    }
  }

  // Integer-valued doubles share many zero low bits. Mix the exponent and
  // significand before masking to a power of two.
  static auto number_hash(std::uint64_t bits) noexcept -> std::size_t {
    bits ^= bits >> 33;
    bits *= 0xff51afd7ed558ccdULL;
    return static_cast<std::size_t>(bits ^ (bits >> 33));
  }

  static auto hash(const DomData& data, std::uint32_t key) -> std::size_t {
    const auto& n = data.nodes[key];
    switch (n.kind) {
      case DomKind::String:
      case DomKind::Binary:
      case DomKind::Extension:
        return std::hash<std::string_view>{}(data.string_at(n));
      case DomKind::Int64:
      case DomKind::Uint64:
        return number_hash(n.bits());
      case DomKind::Double:
        return number_hash(n.bits() & 0x7fffffffffffffffULL);
      case DomKind::Array:
      case DomKind::Object: {
        std::size_t result = n.count;
        for (auto i = dom_first_child(n); i != kDomNullIdx;) {
          const auto h = hash(data, i);
          i = data.nodes[i].next_sibling;
          if (n.kind == DomKind::Object) {
            // The order of a map's members does not affect key equality.
            result += h * 31U + hash(data, i);
            i = data.nodes[i].next_sibling;
          } else {
            result = result * 31U + h;
          }
        }
        return result;
      }
      default:
        return static_cast<std::size_t>(n.kind);
    }
  }

  std::uint64_t string_bits_{};
  std::array<std::uint32_t, 8> small_{};
  std::size_t size_{};
  std::vector<std::uint32_t> slots_;
};

struct PreserveDomKeys {
  static constexpr auto insert(const DomData&, std::uint32_t) -> bool { return true; }
};

// Keep the historical rejection policy for custom readers unless their
// traits explicitly select ordered, duplicate-preserving DOM capture.
template <class R>
consteval auto check_dom_keys() -> bool {
  if constexpr (requires { reader_traits_t<R>::check_dom_keys; })
    return reader_traits_t<R>::check_dom_keys;
  return reader_traits_t<R>::format != Format::json;
}

template <class R, bool Checked = false>
using CaptureKeys = std::conditional_t<Checked || check_dom_keys<R>(), DomKeySet, PreserveDomKeys>;

template <class Keys, bool Fixed = false, class R, class Scalar>
auto append_dom_tree(DomData& data, R& reader, typename R::state_type& state, std::size_t depth,
                     std::size_t max_depth, Scalar& scalar) -> bool {
  if (reader_error(reader, state)) return false;
  const auto tok = reader.current_token(state);
  if constexpr (Fixed) {
    if (data.nodes.size() == data.nodes.capacity()) {
      report_reader_error(reader, state,
                          {.code = ErrorCode::output_too_large,
                           .offset = tok.offset,
                           .detail = "DOM node capacity exceeded"});
      return false;
    }
  }
  if (tok.type == TokenType::Scalar) {
    if (!scalar()) return false;
    if (depth == 0) data.nodes[0].next_sibling = kDomNullIdx;
    return true;
  }

  if (tok.type != TokenType::ObjectBegin && tok.type != TokenType::ArrayBegin) {
    report_reader_error(reader, state,
                        {.code = ErrorCode::type_mismatch,
                         .offset = tok.offset,
                         .detail = "decode::dom expected scalar, array, or object"});
    return false;
  }
  if (depth >= max_depth) {
    report_reader_error(reader, state,
                        {.code = ErrorCode::depth_limit_exceeded,
                         .offset = tok.offset,
                         .detail = "DOM max depth exceeded"});
    return false;
  }

  const bool is_object = tok.type == TokenType::ObjectBegin;
  const auto container_idx = static_cast<std::uint32_t>(data.nodes.size());
  data.nodes.push_back({.kind = is_object ? DomKind::Object : DomKind::Array});
  std::uint32_t last = kDomNullIdx;
  std::uint32_t count = 0;

  // Scalars are leaves and need no recursive container frame.
  auto append_child = [&]() -> bool {
    // Fixed output checks the slot before every key, scalar and container.
    if constexpr (!Fixed) {
      if (reader_error(reader, state)) return false;
      if (reader.current_token(state).type == TokenType::Scalar) return scalar();
    }
    return append_dom_tree<Keys, Fixed>(data, reader, state, depth + 1, max_depth, scalar);
  };
  if (is_object) {
    Keys keys;
    while (true) {
      if (!reader.next_token(state)) return false;
      const auto key_tok = reader.current_token(state);
      if (key_tok.type == TokenType::ObjectEnd) break;
      const auto key = static_cast<std::uint32_t>(data.nodes.size());
      if (!append_child()) return false;
      if (!keys.insert(data, key)) {
        report_reader_error(reader, state,
                            {.code = ErrorCode::duplicate_member,
                             .offset = key_tok.offset,
                             .detail = "duplicate DOM map key"});
        return false;
      }
      if (!reader.next_token(state)) return false;
      last = static_cast<std::uint32_t>(data.nodes.size());
      if (!append_child()) return false;
      ++count;
    }
  } else {
    while (true) {
      if (!reader.next_token(state)) return false;
      if (reader.current_token(state).type == TokenType::ArrayEnd) break;
      last = static_cast<std::uint32_t>(data.nodes.size());
      if (!append_child()) return false;
      ++count;
    }
  }

  if (count == 0) {
    data.nodes[container_idx].set_children(kDomNullIdx, kDomNullIdx);
  } else {
    data.nodes[last].next_sibling = kDomNullIdx;
    data.nodes[container_idx].count = count;
    data.nodes[container_idx].set_children(container_idx + 1, last);
  }
  data.nodes[container_idx].next_sibling =
      depth == 0 ? kDomNullIdx : static_cast<std::uint32_t>(data.nodes.size());
  return true;
}

template <class Keys = DomKeySet, class R>
auto append_dom_value(DomData& data, R& reader, typename R::state_type& state, std::size_t depth,
                      std::size_t max_depth, std::string& scratch) -> bool {
  auto scalar = [&]() -> bool { return append_dom_scalar(data, reader, state, scratch); };
  return append_dom_tree<Keys>(data, reader, state, depth, max_depth, scalar);
}

}  // namespace hosq::detail

namespace hosq::ext {

template <class R, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDomDefault<R, CheckDuplication>::operator()(const ObjectView&,
                                                       DecodeContext<T, R, Phase>& ctx,
                                                       std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <class R, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDomDefault<R, CheckDuplication>::operator()(const ArrayView&,
                                                       DecodeContext<T, R, Phase>& ctx,
                                                       std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <class R, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDomDefault<R, CheckDuplication>::operator()(const ScalarView&,
                                                       DecodeContext<T, R, Phase>& ctx,
                                                       std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <class R, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDomDefault<R, CheckDuplication>::operator()(const ScalarView&,
                                                       const DecodeContext<T, R, Phase>& ctx,
                                                       std::size_t max_depth) const -> Dom {
  auto& reader = const_cast<R&>(ctx.reader());
  auto& state = const_cast<typename R::state_type&>(ctx.reader_state());
  return capture(reader, state, max_depth);
}

template <class R, bool CheckDuplication>
template <class T, TryPhase Phase>
auto DecodeDomDefault<R, CheckDuplication>::operator()(DecodeContext<T, R, Phase>& ctx,
                                                       std::size_t max_depth) const -> Dom {
  return capture(ctx.reader(), ctx.reader_state(), max_depth);
}

template <class R, bool CheckDuplication>
inline auto DecodeDomDefault<R, CheckDuplication>::capture(R& reader, typename R::state_type& state,
                                                           std::size_t max_depth) -> Dom {
  if (::hosq::detail::reader_error(reader, state)) return {};
  using Keys = ::hosq::detail::CaptureKeys<R, CheckDuplication>;
  if constexpr (::hosq::detail::use_fast_paths &&
                requires { reader.template capture_document<Keys>(state, max_depth); }) {
    auto result = reader.template capture_document<Keys>(state, max_depth);
    if (!result.empty()) return result;
  }
  ::hosq::detail::DomData data;
  ::hosq::detail::prepare_dom_capture(data, state);
  const std::size_t input_size = reader.input(state).size();
  if (input_size >= 64) {
    data.nodes.reserve(input_size / 8 + 16);
    data.arena.reserve(input_size / 2);
  }
  std::string scratch;
  if (!::hosq::detail::append_dom_value<Keys>(data, reader, state, 0, max_depth, scratch)) return {};
  return ::hosq::detail::DomInternalAccess::make(std::move(data));
}

}  // namespace hosq::ext

namespace hosq::decode::detail {

template <class R>
using ActiveDecodeDom =
    std::conditional_t<::hosq::detail::use_fast_paths, ext::DecodeDom<R>, ext::DecodeDomDefault<R>>;

template <std::size_t MaxDepth>
template <class View, class Context>
  requires(std::same_as<std::remove_cvref_t<View>, ScalarView> ||
           (!std::is_const_v<Context> && (std::same_as<std::remove_cvref_t<View>, ObjectView> ||
                                          std::same_as<std::remove_cvref_t<View>, ArrayView>)))
auto DecodeDomImpl<MaxDepth>::operator()(const View& view, Context& ctx) const -> Dom {
  using R = typename std::remove_cvref_t<Context>::reader_type;
  return ActiveDecodeDom<R>{}(view, ctx, MaxDepth);
}

template <std::size_t MaxDepth>
template <class Context>
  requires(!std::is_const_v<Context>)
auto DecodeDomImpl<MaxDepth>::operator()(Context& ctx) const -> Dom {
  using R = typename std::remove_cvref_t<Context>::reader_type;
  return ActiveDecodeDom<R>{}(ctx, MaxDepth);
}

}  // namespace hosq::decode::detail

namespace hosq::encode::detail {

template <class Context>
auto EncodeDomImpl::operator()(DomView dom, Context& ctx) const -> void {
  (void)::hosq::detail::encode_dom_value(dom, ctx.writer());
}

}  // namespace hosq::encode::detail
