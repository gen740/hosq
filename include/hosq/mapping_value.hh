#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "hosq/fwd.hh"

namespace hosq::detail {

template <class Storage>
struct MappingEntries {
  Storage entries{};
};

using TextEntries = std::vector<std::pair<std::string_view, std::string_view>>;

// Only a root field bound by Document can return its empty vector. Keep the
// binding on the original object when a field is copied, assigned or moved.
template <>
struct MappingEntries<TextEntries> {
  TextEntries entries;
  TextEntries* spare{};

  MappingEntries() = default;

  MappingEntries(const MappingEntries& other) : entries(other.entries) {}

  MappingEntries(MappingEntries&& other) noexcept : entries(std::move(other.entries)) {}

  auto operator=(const MappingEntries& other) -> MappingEntries& {
    if (this != &other) entries = other.entries;
    return *this;
  }

  auto operator=(MappingEntries&& other) noexcept -> MappingEntries& {
    if (this != &other) entries = std::move(other.entries);
    return *this;
  }

  ~MappingEntries() {
    if (!spare) return;
    entries.clear();
    spare->swap(entries);
  }
};

struct MappingAccess;

}  // namespace hosq::detail

/*******************************************************************************
 * Public API
 ******************************************************************************/

namespace hosq {

/// Ordered mapping entries, independent of a reader or wire format.
///
/// Each key and value is stored in one pair, so insertion, removal, and
/// reordering cannot leave unequal key/value counts. Keys need not be hashable
/// or comparable. Equal keys retain their individual entries. A fixed extent
/// stores the entries inline.
template <class K, class V, std::size_t Extent>
class MappingValue {
 public:
  using key_type = K;
  using mapped_type = V;
  using entry_type = std::pair<K, V>;
  using storage_type = std::conditional_t<Extent == std::dynamic_extent, std::vector<entry_type>,
                                          std::array<entry_type, Extent>>;
  using iterator = typename storage_type::iterator;
  using const_iterator = typename storage_type::const_iterator;

  auto entries() noexcept -> storage_type& { return data_.entries; }

  [[nodiscard]] auto entries() const noexcept -> const storage_type& { return data_.entries; }

  auto begin() noexcept -> iterator { return data_.entries.begin(); }

  [[nodiscard]] auto begin() const noexcept -> const_iterator { return data_.entries.begin(); }

  auto end() noexcept -> iterator { return data_.entries.end(); }

  [[nodiscard]] auto end() const noexcept -> const_iterator { return data_.entries.end(); }

  [[nodiscard]] auto size() const noexcept -> std::size_t { return data_.entries.size(); }

  [[nodiscard]] auto empty() const noexcept -> bool { return data_.entries.empty(); }

  auto clear() noexcept -> void
    requires(Extent == std::dynamic_extent)
  {
    data_.entries.clear();
  }

  auto reserve(std::size_t count) -> void
    requires(Extent == std::dynamic_extent)
  {
    data_.entries.reserve(count);
  }

  template <class... Args>
  auto emplace_back(Args&&... args) -> entry_type&
    requires(Extent == std::dynamic_extent)
  {
    return data_.entries.emplace_back(std::forward<Args>(args)...);
  }

 private:
  friend struct detail::MappingAccess;
  detail::MappingEntries<storage_type> data_;
};

/*******************************************************************************
 * Implementation
 ******************************************************************************/

namespace detail {

struct MappingAccess {
  using TextMap = MappingValue<std::string_view, std::string_view>;

  static void bind(TextMap& map, TextEntries& spare) noexcept {
    map.data_.spare = &spare;
    if (map.empty()) map.entries().swap(spare);
  }

  static void take_capacity(TextMap& target, TextMap& out) noexcept {
    if (target.data_.spare && target.empty()) out.entries().swap(target.entries());
  }
};

template <class T>
struct IsMappingValue : std::false_type {};

template <class K, class V, std::size_t Extent>
struct IsMappingValue<MappingValue<K, V, Extent>> : std::true_type {};

}  // namespace detail

}  // namespace hosq
