#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "hosq/context.hh"
#include "hosq/pipeline/scan.hh"
#include "hosq/reader_base.hh"
#include "hosq/scalar_codec.hh"
#include "hosq/token.hh"

namespace hosq::detail {

// The JSON token protocol is also used by third-party readers. Resolve the
// literal with their scalar codec, without depending on a concrete tokenizer.
// Strings retain the caller's storage and unescaping policy.
template <class R, class String, class Emit>
auto read_json_token(R& reader, typename R::state_type& state, String string, Emit emit) -> bool {
  const auto& tok = reader.current_token(state);
  DecodeContext<void, R> ctx{reader, state};
  const auto view = ext::ScanScalar<R>{}(ctx);
  if (reader_error(reader, state)) return false;
  if (tok.context == static_cast<std::uint8_t>(JsonTokenContext::string)) {
    return string();
  }
  const auto raw = reader.input(state).as_string_view().substr(tok.offset, tok.length);
  if (raw.empty()) {
    report_reader_error(
        reader, state,
        {.code = ErrorCode::invalid_token, .offset = tok.offset, .detail = "empty JSON literal"});
    return false;
  }
  if (raw.front() == 'n') {
    std::nullptr_t nil{};
    if (!ext::DecodeSemanticScalar<R>{}(view, ctx, nil)) return false;
    return emit(nil);
  }
  if (raw.front() == 't' || raw.front() == 'f') {
    bool b = false;
    if (!ext::DecodeSemanticScalar<R>{}(view, ctx, b)) return false;
    return emit(b);
  }
  const bool has_float_syntax = raw.find_first_of(".eE") != std::string_view::npos;
  SemanticNumber num{};
  num.requested =
      has_float_syntax ? SemanticNumber::Category::floating : SemanticNumber::Category::integer;
  if (ext::DecodeSemanticScalar<R>{}(view, ctx, num)) return emit(num);
  // Large integer literals outside int64/uint64 range fall back to double.
  if (!has_float_syntax && reader_error(reader, state).code == ErrorCode::out_of_range) {
    if constexpr (requires { reader.clear_error(state); }) {
      reader.clear_error(state);
      num = {};
      num.requested = SemanticNumber::Category::floating;
      if (ext::DecodeSemanticScalar<R>{}(view, ctx, num)) return emit(num);
    }
  }
  return false;
}

}  // namespace hosq::detail
