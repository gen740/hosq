// SPDX-License-Identifier: MIT
//
// Copyright (c) 2026 gen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Bit-partitioned key lookup adapted from gen740/meta_match at 9deaa1e.
// Delimited readers route directly on the remaining input.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "hosq/detail/compiler.hh"
#include "hosq/string_literal.hh"

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq::meta {

template <StringLiteral Key, class Fn>
struct Handler {
  Fn fn;

  [[nodiscard]] static constexpr auto view() noexcept { return Key.view(); }

  HOSQ_ALWAYS_INLINE auto operator()() noexcept(noexcept(fn())) -> void;
};

template <StringLiteral Key, class Fn>
[[nodiscard]] constexpr auto make_handler(Fn&& fn) -> Handler<Key, std::decay_t<Fn>>;

// These entry points accept only the Handler tuples constructed by the decoder.
template <StringLiteral... Keys, class... Fns>
HOSQ_ALWAYS_INLINE auto match(std::string_view input, std::tuple<Handler<Keys, Fns>...>& handlers)
    -> bool;

template <char Terminator, class Commit, StringLiteral... Keys, class... Fns>
HOSQ_ALWAYS_INLINE auto match_terminated(std::string_view input,
                                         std::tuple<Handler<Keys, Fns>...>& handlers, Commit commit)
    -> bool;

}  // namespace hosq::meta

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace hosq::meta::detail {

inline constexpr std::size_t no_index = static_cast<std::size_t>(-1);

struct NoCommit {
  HOSQ_ALWAYS_INLINE auto operator()(std::size_t) const noexcept -> void;
};

template <StringLiteral Key, char Terminator>
struct TerminatedKey {
  static constexpr auto value = []() -> auto {
    constexpr auto k = Key.view();
    std::array<char, k.size() + 1> buf{};
    for (std::size_t i = 0; i < k.size(); ++i) buf[i] = k[i];
    buf[k.size()] = Terminator;
    return buf;
  }();

  static constexpr auto view() noexcept -> std::string_view;
};

// Neither metadata nor candidate sets depend on callable types.
template <StringLiteral... Keys>
struct KeyMetadata {
  static constexpr std::array<std::string_view, sizeof...(Keys)> keys{Keys.view()...};
  template <char Terminator>
  static constexpr std::array<std::string_view, sizeof...(Keys)> terminated_keys{
      TerminatedKey<Keys, Terminator>::view()...};
};

// The common one-key-per-field case needs only one callback. Keep the
// tuple interface for aliases, patterns and existing reader extensions.
template <class Fn, StringLiteral... Keys>
struct IndexedHandlers {
  Fn invoke;
};

template <class Handlers>
struct HandlerKeys;

template <class... Fns, StringLiteral... Keys>
struct HandlerKeys<std::tuple<Handler<Keys, Fns>...>> {
  using type = KeyMetadata<Keys...>;
};

template <class Fn, StringLiteral... Keys>
struct HandlerKeys<IndexedHandlers<Fn, Keys...>> {
  using type = KeyMetadata<Keys...>;
};

struct Entry {
  std::string_view key;
  std::size_t index;
};

// A complete view can discriminate on length first. A delimited reader only
// knows the remaining buffer size, so its entries are ordered by spelling.
template <class Metadata, bool Delimited>
struct KeyPlan {
  static constexpr auto entries = []() -> auto {
    std::array<Entry, Metadata::keys.size()> result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
      result[i] = {Metadata::keys[i], i};
    }
    const auto less = [](Entry a, Entry b) -> auto {
      if constexpr (Delimited) {
        return a.key < b.key;
      } else {
        if (a.key.size() != b.key.size()) return a.key.size() < b.key.size();
        return a.key < b.key;
      }
    };
    // Most schemas are small. Keep their constant evaluation independent
    // of the standard library sort machinery.
    if constexpr (result.size() <= 32) {
      for (std::size_t i = 1; i < result.size(); ++i) {
        const auto entry = result[i];
        auto j = i;
        while (j > 0 && less(entry, result[j - 1])) {
          result[j] = result[j - 1];
          --j;
        }
        result[j] = entry;
      }
    } else {
      std::sort(result.begin(), result.end(), less);
    }
    return result;
  }();
  static constexpr bool unique =
      std::adjacent_find(entries.begin(), entries.end(),
                         [](Entry a, Entry b) -> auto { return a.key == b.key; }) == entries.end();
  static_assert(unique, "duplicated meta::match key");

  static constexpr auto first_bytes = []() -> auto {
    std::array<bool, 256> present{};
    for (auto key : Metadata::keys) {
      if (!key.empty()) present[static_cast<unsigned char>(key.front())] = true;
    }
    return present;
  }();
};

// position == no_index selects a length bit. A zero bit separates a key
// ending at position from its longer extensions in a delimited lookup.
struct SplitPoint {
  std::size_t position;
  std::size_t bit;
  std::size_t middle;
};

template <class Plan, std::size_t Begin, std::size_t End, bool Delimited>
inline constexpr auto split = []() consteval -> SplitPoint {
  constexpr auto first = Plan::entries[Begin].key;
  constexpr auto last = Plan::entries[End - 1].key;
  std::size_t position = no_index;
  std::size_t difference = first.size() ^ last.size();
  if (Delimited || difference == 0) {
    position = 0;
    while (position < first.size() && position < last.size() && first[position] == last[position])
      ++position;
    if (position == first.size()) return {.position = position, .bit = 0, .middle = Begin + 1};
    difference =
        static_cast<unsigned char>(first[position]) ^ static_cast<unsigned char>(last[position]);
  }
  const auto bit = std::bit_floor(difference);
  std::size_t middle = Begin + 1;
  while (middle < End) {
    const auto key = Plan::entries[middle].key;
    const auto value = position == no_index ? key.size() : static_cast<unsigned char>(key[position]);
    if ((value & bit) != 0) break;
    ++middle;
  }
  return {.position = position, .bit = bit, .middle = middle};
}();

template <int Terminator, class Metadata, std::size_t Begin, std::size_t End>
HOSQ_ALWAYS_INLINE auto find_index(std::string_view input) noexcept -> std::size_t;

template <class Metadata, std::size_t Base = 0, class Commit, class Tuple, std::size_t... I>
HOSQ_ALWAYS_INLINE auto invoke_index(std::size_t idx, Tuple& handlers, Commit& commit,
                                     std::index_sequence<I...>) -> bool;

}  // namespace hosq::meta::detail

namespace hosq::meta {

template <StringLiteral Key, class Fn>
HOSQ_ALWAYS_INLINE auto Handler<Key, Fn>::operator()() noexcept(noexcept(fn())) -> void {
  fn();
}

template <StringLiteral Key, class Fn>
constexpr auto make_handler(Fn&& fn) -> Handler<Key, std::decay_t<Fn>> {
  return {std::forward<Fn>(fn)};
}

}  // namespace hosq::meta

namespace hosq::meta::detail {

HOSQ_ALWAYS_INLINE auto NoCommit::operator()(std::size_t) const noexcept -> void {}

template <StringLiteral Key, char Terminator>
constexpr auto TerminatedKey<Key, Terminator>::view() noexcept -> std::string_view {
  return {value.data(), value.size()};
}

template <int Terminator, class Metadata, std::size_t Begin, std::size_t End>
HOSQ_ALWAYS_INLINE auto find_index(std::string_view input) noexcept -> std::size_t {
  using plan = KeyPlan<Metadata, (Terminator >= 0)>;
  if constexpr (!plan::unique || Begin == End) {
    return no_index;
  } else if constexpr (End == Begin + 1) {
    constexpr auto leaf = plan::entries[Begin];
    if constexpr (Terminator < 0) {
      if (input != leaf.key) return no_index;
    } else {
      constexpr auto key =
          Metadata::template terminated_keys<static_cast<char>(Terminator)>[leaf.index];
      if (!input.starts_with(key)) return no_index;
    }
    return leaf.index;
  } else {
    constexpr auto node = split<plan, Begin, End, (Terminator >= 0)>;
    bool upper{};
    if constexpr (node.position == no_index) {
      upper = (input.size() & node.bit) != 0;
    } else {
      if constexpr (Terminator < 0) {
        if (input.size() != plan::entries[Begin].key.size()) return no_index;
      } else {
        if (input.size() <= node.position) return no_index;
      }
      const auto byte = static_cast<unsigned char>(input[node.position]);
      if constexpr (node.bit == 0) {
        upper = byte != Terminator;
      } else {
        upper = (byte & node.bit) != 0;
      }
    }
    if (upper) return find_index<Terminator, Metadata, node.middle, End>(input);
    return find_index<Terminator, Metadata, Begin, node.middle>(input);
  }
}

template <class Metadata, std::size_t Base, class Commit, class Tuple, std::size_t... I>
HOSQ_ALWAYS_INLINE auto invoke_index(std::size_t idx, Tuple& handlers, Commit& commit,
                                     std::index_sequence<I...>) -> bool {
  if constexpr (sizeof...(I) > 256) {
    constexpr auto half = sizeof...(I) / 2;
    if (idx < Base + half) {
      return invoke_index<Metadata, Base>(idx, handlers, commit, std::make_index_sequence<half>{});
    }
    return invoke_index<Metadata, Base + half>(idx, handlers, commit,
                                               std::make_index_sequence<sizeof...(I) - half>{});
  } else if constexpr (requires { handlers.invoke; }) {
    return ((idx == Base + I && (static_cast<void>(commit(Metadata::keys[Base + I].size())),
                                 handlers.invoke.template operator()<Base + I>(), true)) ||
            ...);
  } else {
    return ((idx == Base + I && (static_cast<void>(commit(Metadata::keys[Base + I].size())),
                                 std::get<Base + I>(handlers)(), true)) ||
            ...);
  }
}

template <int Terminator, class Metadata, class Handlers, class Commit>
HOSQ_ALWAYS_INLINE auto match_keys(std::string_view input, Handlers& handlers, Commit& commit)
    -> bool {
  if constexpr (Terminator < 0) {
    using Plan = KeyPlan<Metadata, false>;
    if (!input.empty() && !Plan::first_bytes[static_cast<unsigned char>(input.front())])
      return false;
  }
  constexpr auto count = Metadata::keys.size();
  const auto idx = find_index<Terminator, Metadata, 0, count>(input);
  if (idx == no_index) return false;
  return invoke_index<Metadata>(idx, handlers, commit, std::make_index_sequence<count>{});
}

}  // namespace hosq::meta::detail

namespace hosq::meta {

template <StringLiteral... Keys, class... Fns>
HOSQ_ALWAYS_INLINE auto match(std::string_view input, std::tuple<Handler<Keys, Fns>...>& handlers)
    -> bool {
  detail::NoCommit commit;
  return detail::match_keys<-1, detail::KeyMetadata<Keys...>>(input, handlers, commit);
}

template <char Terminator, class Commit, StringLiteral... Keys, class... Fns>
HOSQ_ALWAYS_INLINE auto match_terminated(std::string_view input,
                                         std::tuple<Handler<Keys, Fns>...>& handlers, Commit commit)
    -> bool {
  return detail::match_keys<static_cast<unsigned char>(Terminator), detail::KeyMetadata<Keys...>>(
      input, handlers, commit);
}

template <class Fn, StringLiteral... Keys>
HOSQ_ALWAYS_INLINE auto match(std::string_view input, detail::IndexedHandlers<Fn, Keys...>& handlers)
    -> bool {
  detail::NoCommit commit;
  return detail::match_keys<-1, detail::KeyMetadata<Keys...>>(input, handlers, commit);
}

template <char Terminator, class Commit, class Fn, StringLiteral... Keys>
HOSQ_ALWAYS_INLINE auto match_terminated(std::string_view input,
                                         detail::IndexedHandlers<Fn, Keys...>& handlers,
                                         Commit commit) -> bool {
  return detail::match_keys<static_cast<unsigned char>(Terminator), detail::KeyMetadata<Keys...>>(
      input, handlers, commit);
}

}  // namespace hosq::meta
