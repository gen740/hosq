#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

#include "hosq/frame_storage.hh"

namespace hosq::detail {

template <class Frame, std::size_t Capacity>
class FixedFrameStack {
  // Pop and clear only move the logical end; frames cannot own resources.
  static_assert(std::is_trivially_destructible_v<Frame>);

 public:
  FixedFrameStack() = default;

  ~FixedFrameStack() = default;

  FixedFrameStack(FixedFrameStack&& other) noexcept(std::is_nothrow_copy_assignable_v<Frame>)
      : FixedFrameStack(static_cast<const FixedFrameStack&>(other)) {}

  auto operator=(FixedFrameStack&& other) noexcept(std::is_nothrow_copy_assignable_v<Frame>)
      -> FixedFrameStack& {
    return *this = static_cast<const FixedFrameStack&>(other);
  }

  FixedFrameStack(const FixedFrameStack& other) { *this = other; }

  auto operator=(const FixedFrameStack& other) -> FixedFrameStack& {
    if (this != &other) {
      size_ = other.size_;
      // Checkpoints copy the live prefix, not the maximum nesting depth.
      std::copy_n(other.frames_.begin(), size_, frames_.begin());
    }
    return *this;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }

  [[nodiscard]] auto empty() const noexcept -> bool { return size_ == 0; }

  [[nodiscard]] auto back() noexcept -> Frame& {
    assert(!empty());
    return frames_[size_ - 1];
  }

  [[nodiscard]] auto back() const noexcept -> const Frame& {
    assert(!empty());
    return frames_[size_ - 1];
  }

  void push_back(Frame frame) noexcept {
    assert(size_ < Capacity);
    frames_[size_++] = frame;
  }

  void emplace_back(Frame frame) noexcept { push_back(frame); }

  void clear() noexcept { size_ = 0; }

  void pop_back() noexcept {
    assert(!empty());
    --size_;
  }

 private:
  std::array<Frame, Capacity> frames_{};
  std::size_t size_ = 0;
};

// Dynamic frames keep a shallow prefix inline. Growth relocates all live
// frames together so accessing the current frame never tests the depth.
// Moving must retain the copy semantics below: data_ may point into local_.
template <class Frame, std::size_t Initial = 8>
// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class GrowableFrames {
  static_assert(std::is_trivially_copyable_v<Frame>);
  static_assert(Initial != 0);
  std::array<Frame, Initial> local_{};
  // The dynamically sized allocation uses the array deleter.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  std::unique_ptr<Frame[]> heap_;
  Frame* data_ = local_.data();
  std::size_t size_ = 0, capacity_ = Initial;

 public:
  GrowableFrames() = default;

  GrowableFrames(const GrowableFrames& other) { *this = other; }

  auto operator=(const GrowableFrames& other) -> GrowableFrames& {
    if (this != &other) {
      reserve(other.size_);
      size_ = other.size_;
      std::copy_n(other.data_, size_, data_);
    }
    return *this;
  }

  [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }

  [[nodiscard]] auto empty() const noexcept -> bool { return size_ == 0; }

  [[nodiscard]] auto capacity() const noexcept -> std::size_t { return capacity_; }

  void truncate(std::size_t n) noexcept {
    assert(n <= size_);
    size_ = n;
  }

  auto operator[](std::size_t index) noexcept -> Frame& {
    assert(index < size_);
    return data_[index];
  }

  auto operator[](std::size_t index) const noexcept -> const Frame& {
    assert(index < size_);
    return data_[index];
  }

  auto back() noexcept -> Frame& {
    assert(!empty());
    return data_[size_ - 1];
  }

  [[nodiscard]] auto back() const noexcept -> const Frame& {
    assert(!empty());
    return data_[size_ - 1];
  }

  void reserve(std::size_t n) {
    if (n <= capacity_) return;
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    auto next = std::make_unique_for_overwrite<Frame[]>(n);
    std::copy_n(data_, size_, next.get());
    heap_ = std::move(next);
    data_ = heap_.get();
    capacity_ = n;
  }

  void clear() noexcept { size_ = 0; }

  void push_back(Frame f) {
    if (size_ == capacity_) reserve(2 * capacity_);
    data_[size_++] = f;
  }

  void emplace_back(Frame f) { push_back(f); }

  void pop_back() noexcept {
    assert(!empty());
    --size_;
  }
};

template <class Frame, std::size_t Depth, FrameStorage Storage>
using FrameStack = std::conditional_t<Storage == FrameStorage::fixed, FixedFrameStack<Frame, Depth>,
                                      GrowableFrames<Frame>>;

}  // namespace hosq::detail
