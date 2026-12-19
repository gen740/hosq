#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

#include "hosq/detail/compiler.hh"

namespace hosq::detail {

// Direct emitters write at cur after reserving space with ensure(). Only
// offsets survive growth. Preserve any existing prefix on a failed attempt
// so the writer can resume through its ordinary token interface.
struct DirectOutput {
  DirectOutput(std::string& output, std::size_t estimate) : out(&output), start(output.size()) {
    const auto capacity = out->capacity();
    resize(capacity - start >= 1024 ? capacity : std::max(capacity, estimate), start);
  }

  // Reuse a prepared output without sampling the schema a second time.
  template <class T>
  DirectOutput(std::string& output, const T& value, std::size_t (*estimate)(const T&) noexcept)
      : DirectOutput(output, output.capacity() - output.size() >= 1024 ? output.capacity()
                                                                       : estimate(value) + 64) {}

  HOSQ_ALWAYS_INLINE void ensure(std::size_t n) {
    if (std::cmp_less(end - cur, n)) [[unlikely]]
      grow(n);
  }

  // A variable-width vector need not reserve its full worst-case size.
  template <std::size_t Width>
  HOSQ_ALWAYS_INLINE auto batch(std::size_t count) -> std::size_t {
    ensure(Width);
    return std::min(count, static_cast<std::size_t>(end - cur) / Width);
  }

  // Emitters with a local cursor can perform the capacity check themselves.
  [[gnu::noinline]] void grow(std::size_t need) {
    const auto used = static_cast<std::size_t>(cur - out->data());
    std::size_t next = out->size() * 2;
    if (next < used + need) next = used + need + 256;
    resize(next, used);
  }

  [[nodiscard]] auto finish(bool success) -> bool {
    out->resize(success ? static_cast<std::size_t>(cur - out->data()) : start);
    return success;
  }

  char* cur{};
  char* end{};
  std::string* out;
  std::size_t start;

 private:
  HOSQ_ALWAYS_INLINE void resize(std::size_t size, std::size_t used) {
#if defined(__cpp_lib_string_resize_and_overwrite) && \
    __cpp_lib_string_resize_and_overwrite >= 202110L
    out->resize_and_overwrite(size, [](char*, std::size_t n) noexcept -> std::size_t { return n; });
#else
    out->resize(size);
#endif
    cur = out->data() + used;
    end = out->data() + out->size();
  }
};

}  // namespace hosq::detail
