#pragma once

#include <algorithm>
#include <array>
#include <tuple>
#include <utility>

#include "hosq/detail/conversion/utf8.hh"
#include "hosq/detail/conversion/wire_integer.hh"
#include "hosq/detail/native_encode.hh"
#include "hosq/detail/record_reserve.hh"

namespace hosq::detail::binary_record {

// CBOR and MessagePack share the record-array control flow. Both can emit a
// small definite map at a local cursor; a null cursor discards the unfinished
// suffix without advancing writer state.
template <class W>
struct Cursor {
  using Wire = typename W::RecordWire;

#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
  static constexpr std::size_t kDirectTextMin = std::size_t{3} * 1024;
  static constexpr std::size_t kDirectTextMax = std::size_t{8} * 1024;
  static constexpr std::size_t kDirectRowMax = std::size_t{32} * 1024;

  // Bound speculative growth using metadata only; never scan text here.
  template <class T>
  static auto field_bound(const T& v) noexcept -> std::size_t {
    if constexpr (::hosq::detail::is_specialization_v<T, std::optional>)
      return v ? field_bound(*v) : 0;
    else if constexpr (std::same_as<T, std::string>) {
      if (v.size() > kDirectTextMax) return kDirectRowMax + 1;
      return v.size() + 3;
    } else if constexpr (requires { typename T::value_type; }) {
      if (v.size() > 2048) return kDirectRowMax + 1;
      return 3 + 9 * v.size();
    } else {
      return 9;
    }
  }

  template <class T>
  static HOSQ_ALWAYS_INLINE auto is_long_text(const T& v) noexcept -> bool {
    if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
      return v && is_long_text(*v);
    } else if constexpr (std::same_as<T, std::string>) {
      // Near the 4 KiB staging boundary, a trailing field can force a row
      // replay even when the string would fit by itself.
      return v.size() - kDirectTextMin <= kDirectTextMax - kDirectTextMin;
    } else {
      return false;
    }
  }

  template <class Row>
  static HOSQ_ALWAYS_INLINE auto has_long_text(const Row& row) noexcept -> bool {
    return std::apply([](const auto&... f) -> auto { return (is_long_text(*f) || ...); },
                      ::hosq::detail::as_tuple(row));
  }

  template <class Row>
  [[gnu::noinline]] static auto try_append_row_to_output(W& w, const Row& row) -> bool {
    const auto fields = ::hosq::detail::as_tuple(row);
    std::size_t bound = 1;
    std::apply(
        [&](const auto&... f) -> auto {
          ((bound += 1 + std::remove_cvref_t<decltype(f)>::key_literal.view().size() +
                     std::max(std::size_t{9}, field_bound(*f))),
           ...);
        },
        fields);
    if (bound > kDirectRowMax) return false;

    auto& output = w.output_;
    const auto prior = output.size();
    const auto staged = w.buf_len_;
    if (staged + bound > output.max_size() - prior) return false;
    // Publish only on success. A failed attempt leaves the staged prefix
    // intact so the original array replay can recover identical diagnostics.
    bool ok = false;
#if defined(__cpp_exceptions)
    try {
#endif
      output.resize_and_overwrite(prior + staged + bound,
                                  [&](char* p, std::size_t n) noexcept -> auto {
                                    auto* start = p + prior + staged;
                                    auto* head = append_record<true>(start, p + n, row);
                                    if (head == nullptr) return prior;
                                    if (staged != 0) std::memcpy(p + prior, w.buf_.data(), staged);
                                    ok = true;
                                    return static_cast<std::size_t>(head - p);
                                  });
#if defined(__cpp_exceptions)
    } catch (...) {
      // Let the original path preserve validation-before-allocation ordering.
      return false;
    }
#endif
    if (ok) w.buf_len_ = 0;
    return ok;
  }

  // Besides long strings, a run of medium fields (text or numeric arrays)
  // can amortize the reservation pass. Sample lengths only, never payload bytes.
  // Keep small rows on the staging path to avoid the 32 KiB reserve overhead.
  template <class Row>
  static auto prefer_direct_batch(std::span<const Row> rows) noexcept -> bool {
    if (rows.size() < 256) return record_encode::starts_with_long_text(rows);
    for (const auto& row : rows.first(4)) {
      if (std::apply(
              [](const auto&... field) -> bool { return ((field_bound(*field) >= 128) || ...); },
              ::hosq::detail::as_tuple(row)))
        return true;
    }
    return false;
  }

  template <class Row>
  [[gnu::noinline]] static auto try_append_rows_in_reserved_output(W& w, std::span<const Row> rows)
      -> bool {
    auto& out = w.output_;
    const auto start = out.size();
    const auto staged = w.buf_len_;
    const auto capacity = out.capacity();
    if (capacity - start <= staged) return false;
    bool done = false;
    out.resize_and_overwrite(capacity, [&](char* buffer, std::size_t n) noexcept -> auto {
      auto* next = buffer + start + staged;
      const auto* end = buffer + n;
      for (const auto& row : rows) {
        if (next == end) return start;
        next = append_record<true>(next, end, row);
        if (!next) return start;
      }
      if (staged != 0) std::memcpy(buffer + start, w.buf_.data(), staged);
      done = true;
      return static_cast<std::size_t>(next - buffer);
    });
    if (done) w.buf_len_ = 0;
    return done;
  }
#endif

  struct ArrayCheckpoint {
    std::size_t output_size;
    std::size_t buffered;
    std::size_t depth;
  };

  static HOSQ_ALWAYS_INLINE auto try_write_definite_array_header(W& w, std::size_t count) -> bool {
    if (count <= Wire::small_array_max || !Wire::can_patch_array(w, count)) return false;
    std::array<char, 9> header{};
    const auto* end = Wire::append_array_header(header.data(), count);
    const auto size = static_cast<std::size_t>(end - header.data());
    w.buf_[w.buf_len_ - 1] = header[0];
    (void)w.put_bytes(header.data() + 1, size - 1);
    return true;
  }

  template <class Row>
  static HOSQ_COLD_NOINLINE void restore_and_replay_array(W& w, std::span<const Row> rows,
                                                          ArrayCheckpoint start) {
    // Only default native record encoding reaches this path, so replay
    // does not invoke user-defined encoder steps or location callbacks.
    // A flush can move the old buffered prefix to output. Put that prefix
    // back in staging so error offsets match the original flush boundaries.
    if (w.output_.size() > start.output_size) {
      std::memcpy(w.buf_.data(), w.output_.data() + start.output_size, start.buffered - 1);
      w.output_.resize(start.output_size);
    }
    w.buf_[start.buffered - 1] = static_cast<char>(Wire::array_marker);
    w.buf_len_ = start.buffered;
    w.depth_ = start.depth;
    const auto header = start.output_size + start.buffered - 1;
    w.frames_[start.depth - 1] = Wire::array_frame(header);
    WriterErrorAccess<W>::discard_speculative_error(w);
    // Replay through the ordinary row encoder. Another speculative batch
    // can flush at a different byte boundary before a later invalid row.
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (!hosq::encode_at(
              w, [&]() -> auto { return PathSegment::element(i); },
              [&]() -> auto { return encode_native_value(rows[i], w); }))
        return;
    }
    (void)encode_token(w, TokenType::ArrayEnd);
  }

  template <std::size_t MaxDepth, class Row>
  static void write(W& w, std::span<const Row> rows) {
    if (!encode_token(w, TokenType::ArrayBegin)) return;
    const ArrayCheckpoint start{w.output_.size(), w.buf_len_, w.depth_};
    const bool definite_header = try_write_definite_array_header(w, rows.size());
    // Direct output cannot be replayed safely if one of the rows owns it.
    bool allow_direct = false;
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
    allow_direct = definite_header && !record_encode::rows_contain_output(w.output_, rows);
    if (!writer_error(w) && allow_direct && prefer_direct_batch(rows)) {
      record_encode::reserve_record_hint<true>(w.output_, rows, 2);
      if (MaxDepth - w.depth_ >= 2 && try_append_rows_in_reserved_output(w, rows)) {
        --w.depth_;
        (void)w.after_value();
        return;
      }
    }
#endif
    if (writer_error(w) || !write_rows_with_fallback<MaxDepth>(w, rows, allow_direct)) {
      if (definite_header) restore_and_replay_array(w, rows, start);
      return;
    }
    if (definite_header) {
      --w.depth_;
      (void)w.after_value();
    } else {
      (void)encode_token(w, TokenType::ArrayEnd);
    }
  }

  template <std::size_t MaxDepth, class Row>
  static HOSQ_ALWAYS_INLINE auto write_rows_with_fallback(W& w, std::span<const Row> rows,
                                                          [[maybe_unused]] bool allow_direct = false)
      -> bool {
    for (std::size_t i = 0; i < rows.size(); ++i) {
      auto& parent = w.frames_[w.depth_ - 1];
      auto& count = Wire::array_count(parent);
      if (MaxDepth - w.depth_ >= 2 && Wire::can_append(count) && w.buf_len_ < w.buf_.size()) {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
        if (allow_direct && has_long_text(rows[i])) [[unlikely]] {
          if (try_append_row_to_output(w, rows[i])) {
            ++count;
            continue;
          }
        }
#endif
        auto* start = w.buf_.data() + w.buf_len_;
        if (auto* next = append_record(start, w.buf_.data() + w.buf_.size(), rows[i])) {
          w.buf_len_ += static_cast<std::size_t>(next - start);
          ++count;
          continue;
        }
      }
      if (!hosq::encode_at(
              w, [&]() -> auto { return PathSegment::element(i); },
              [&]() -> auto { return encode_native_value(rows[i], w); }))
        return false;
    }
    return true;
  }

  template <bool Direct, class T>
  static HOSQ_ALWAYS_INLINE auto append_record_value(char* out, const char* end, const T& v)
      -> char* {
    if constexpr (::hosq::detail::is_specialization_v<T, std::optional>) {
      return v ? append_record_value<Direct>(out, end, *v) : nullptr;
    } else if constexpr (std::same_as<T, bool>) {
      *out++ = static_cast<char>(Wire::false_marker + unsigned(v));
    } else if constexpr (std::integral<T> && sizeof(T) <= 8) {
      out += W::encode_int9(out, v);
    } else if constexpr (std::same_as<T, float>) {
      *out++ = static_cast<char>(Wire::float_marker);
      wire_integer::store_be(out, std::bit_cast<std::uint32_t>(v));
      out += 4;
    } else if constexpr (std::same_as<T, double>) {
      *out++ = static_cast<char>(Wire::double_marker);
      wire_integer::store_be(out, std::bit_cast<std::uint64_t>(v));
      out += 8;
    } else if constexpr (std::same_as<T, std::string>) {
      if (v.size() > 65535 || v.size() + 3 > static_cast<std::size_t>(end - out)) return nullptr;
      if (v.size() <= Wire::small_text_max)
        *out++ = static_cast<char>(Wire::text_marker + v.size());
      else
        out = Wire::append_text_header(out, v.size());
      if constexpr (!W::options.check_utf8) {
        std::ranges::copy(v, out);
        return out + v.size();
      }
      // The two bounded words cover the string completely. Reusing those
      // loads for both validation and emission avoids a second tiny copy.
      if (v.size() >= 8 && v.size() <= 16) {
        std::uint64_t first{}, last{};
        std::memcpy(&first, v.data(), 8);
        std::memcpy(&last, v.data() + v.size() - 8, 8);
        if (((first | last) & 0x8080808080808080ULL) == 0) {
          std::memcpy(out, &first, 8);
          std::memcpy(out + v.size() - 8, &last, 8);
          return out + v.size();
        }
      }
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    ((defined(__aarch64__) && defined(__ARM_NEON)) || HOSQ_X86_AVX2_AVAILABLE)
      if constexpr (Direct) {
        if (v.size() >= 1024 && v.size() <= kDirectTextMax)
          return copy_valid_long_binary_utf8(v, out) ? out + v.size() : nullptr;
      }
#endif
#if HOSQ_X86_AVX2_AVAILABLE
      // Matching strings still validate on the staging path; reuse the
      // binary SIMD validator here so medium mixed text stays fast.
      if (!valid_binary_owned_utf8(v)) return nullptr;
#else
      if (invalid_utf8_offset(v) != v.size()) return nullptr;
#endif
      std::ranges::copy(v, out);
      out += v.size();
    } else if constexpr (requires { typename T::value_type; }) {
      using Item = typename T::value_type;
      if (v.size() > 65535 || v.size() > (static_cast<std::size_t>(end - out) - 3) / 9)
        return nullptr;
      if (v.size() <= Wire::small_array_max)
        *out++ = static_cast<char>(Wire::array_marker + v.size());
      else
        out = Wire::append_array_header(out, v.size());
      for (Item x : v) out = append_record_value<Direct>(out, end, x);
    } else
      return nullptr;
    return out;
  }

  template <bool Direct, class Field>
  static HOSQ_ALWAYS_INLINE auto append_record_field(char*& out, const char* end, unsigned& count,
                                                     const Field& f) -> bool {
    using F = std::remove_cvref_t<Field>;
    if constexpr (::hosq::detail::IsOmitAbsentField<F>::value)
      if (!(*f).has_value()) return true;
    constexpr auto key = F::key_literal.view();
    if constexpr (key.size() > Wire::small_text_max ||
                  (W::options.check_utf8 && ::hosq::detail::invalid_utf8_offset(key) != key.size()))
      return false;
    if (static_cast<std::size_t>(end - out) < 1 + key.size() + 9) return false;
    *out++ = static_cast<char>(Wire::text_marker + key.size());
    std::memcpy(out, key.data(), key.size());
    out += key.size();
    out = append_record_value<Direct>(out, end, *f);
    ++count;
    return out != nullptr;
  }

  template <bool Direct = false, class Row>
  static HOSQ_ALWAYS_INLINE auto append_record(char* start, const char* end, const Row& row)
      -> char* {
    auto fields = ::hosq::detail::as_tuple(row);
    if constexpr (std::tuple_size_v<decltype(fields)> > Wire::small_map_max) return nullptr;
    auto* out = start + 1;
    unsigned count = 0;
    const bool complete = [&]<std::size_t... I>(std::index_sequence<I...>)
                              HOSQ_ALWAYS_INLINE_ATTR -> bool {
      return (append_record_field<Direct>(out, end, count, std::get<I>(fields)) && ...);
    }(std::make_index_sequence<std::tuple_size_v<decltype(fields)>>{});
    if (!complete) return nullptr;
    *start = static_cast<char>(Wire::map_marker + count);
    return out;
  }
};

}  // namespace hosq::detail::binary_record
