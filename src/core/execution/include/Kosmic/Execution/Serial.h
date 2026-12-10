#pragma once

#include <Kosmic/Execution/Backend.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kosmic::core::execution {

/// Host buffer with handle semantics (shared ownership) and host-copy I/O.
template <typename T> class HostBuffer {
public:
  HostBuffer() = default;

  HostBuffer(std::string_view label, std::size_t n)
      : data_(new T[n]()), size_(n), label_(label) {}

  std::size_t size() const { return size_; }
  std::string_view label() const { return label_; }

  T &operator[](std::size_t i) const { return data_[i]; }

  HostBuffer clone() const {
    HostBuffer copy(label_, size_);
    std::copy_n(data_.get(), size_, copy.data_.get());
    return copy;
  }

  /// Copies [first, first + count) into dst. Throws std::out_of_range if out of bounds.
  void copyToHost(std::size_t first, std::size_t count, T *dst) const {
    checkRange(first, count);
    if (count == 0) return;
    std::copy_n(data_.get() + first, count, dst);
  }

  /// Copies count values from src into [first, first + count). Throws std::out_of_range if out of bounds.
  void copyFromHost(std::size_t first, std::size_t count, const T *src) const {
    checkRange(first, count);
    if (count == 0) return;
    std::copy_n(src, count, data_.get() + first);
  }

private:
  void checkRange(std::size_t first, std::size_t count) const {
    if (first > size_ || count > size_ - first)
      throw std::out_of_range("HostBuffer: range exceeds the buffer");
  }

  std::shared_ptr<T[]> data_;
  std::size_t size_ = 0;
  std::string label_;
};

struct HostMemory {
  template <typename T> using Buffer = HostBuffer<T>;

  template <typename T>
  static Buffer<T> allocate(std::string_view label, std::size_t n) {
    return Buffer<T>(label, n);
  }
};

struct SerialExecution {
  template <typename F> void parallelFor(utils::Range r, const F &f) const {
    for (std::size_t i = r.begin; i < r.end; ++i)
      f(i);
  }

  template <typename F> double parallelSum(utils::Range r, const F &f) const {
    double sum = 0.0;
    for (std::size_t i = r.begin; i < r.end; ++i)
      sum += f(i);
    return sum;
  }

  void fence() const {}
};

struct SingleProcess {
  int rank() const { return 0; }
  int size() const { return 1; }
  double allReduceSum(double x) const { return x; }
  double allReduceMax(double x) const { return x; }
  void barrier() const {}
};

template <> struct Accessible<SerialExecution, HostMemory> : std::true_type {};

using SerialBackend = Backend<SerialExecution, HostMemory, SingleProcess>;

} // namespace kosmic::core::execution
