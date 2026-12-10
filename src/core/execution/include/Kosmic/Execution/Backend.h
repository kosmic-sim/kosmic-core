#pragma once

#include <Kosmic/Utils/Range.h>
#include <concepts>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

namespace kosmic::core::execution {


// ─── Storage ────────────────────────────────────────────────────────────────

/// A storage buffer with handle semantics.
///
/// Semantic requirements (verified by tests, not by this concept):
///  - Copying shares the allocation: O(1), no data copied.
///  - `clone()` returns an independent buffer with copied contents.
///  - Allocation is released when the last handle is destroyed.
///  - Element access through a const handle yields mutable data:
///    constness of the handle does not imply constness of the data.
///  - `label()` is diagnostic metadata, not allocation identity; the returned
///    view is valid only for the lifetime of the handle it was obtained from.
template <typename H, typename T>
concept StorageHandle = std::default_initializable<H> && std::copyable<H> &&
                        requires(const H &ch, H &h, std::size_t i) {
                          { ch.size() } -> std::convertible_to<std::size_t>;
                          {
                            ch.label()
                          } -> std::convertible_to<std::string_view>;
                          { ch.clone() } -> std::same_as<H>;
                          { ch[i] } -> std::same_as<T &>;
                          { h[i] } -> std::same_as<T &>;
                        };


/// Optional capability: bulk synchronous copies between a buffer and host memory, for I/O.
/// Range outside the buffer throws std::out_of_range; count == 0 is a no-op.
template <typename H, typename T>
concept HostCopyableBuffer =
    StorageHandle<H, T> &&
    requires(const H &h, std::size_t first, std::size_t count, T *dst, const T *src) {
      h.copyToHost(first, count, dst);
      h.copyFromHost(first, count, src);
    };

// ─── Policies
// ───────────────────────────────────────────────────────────────

namespace detail {
struct ProbeKernel {
  void operator()(std::size_t) const {}
};
struct ProbeReducer {
  double operator()(std::size_t) const { return 0.0; }
};
} // namespace detail

/// Where and how loops over flat ranges execute.
template <typename E>
concept ExecutionPolicy = requires(const E &e, utils::Range r) {
  e.parallelFor(r, detail::ProbeKernel{});
  { e.parallelSum(r, detail::ProbeReducer{}) } -> std::same_as<double>;
  e.fence(); // wait for completion of all launched work
};

/// Where buffers live; provides the buffer handle type for any value type.
template <typename M>
concept MemoryPolicy =
    requires { typename M::template Buffer<double>; } &&
    StorageHandle<typename M::template Buffer<double>, double> &&
    requires(std::string_view label, std::size_t n) {
      {
        M::template allocate<double>(label, n)
      } -> std::same_as<typename M::template Buffer<double>>;
    };

/// Process-level parallelism.
template <typename D>
concept DistributionPolicy = requires(const D &d, double x) {
  { d.rank() } -> std::convertible_to<int>;
  { d.size() } -> std::convertible_to<int>;
  { d.allReduceSum(x) } -> std::same_as<double>;
  { d.allReduceMax(x) } -> std::same_as<double>;
  d.barrier();
};

/// Compatibility: can kernels launched by E dereference buffers of M?
/// False by default; each backend module specializes it for valid pairs.
template <typename E, typename M> struct Accessible : std::false_type {};

// ─── Composite ──────────────────────────────────────────────────────────────

/// A backend as an independent combination of capabilities.
///
/// Policy instances are injected, so policies that own resources
/// (MPI communicators, execution space instances) are never constructed
/// implicitly. Default construction is available only when both policies
/// are default-constructible (e.g. the serial reference backend).
///
/// Accessible<E, M> is a boolean for this version; unified/managed memory and
/// explicit staging may later need a richer accessibility/transfer capability.
template <ExecutionPolicy E, MemoryPolicy M, DistributionPolicy D>
  requires Accessible<E, M>::value
struct Backend {
  using execution = E;
  using memory = M;
  using distribution = D;

  template <typename T> using Buffer = typename M::template Buffer<T>;

  E exec;
  D dist;

  Backend()
    requires std::default_initializable<E> && std::default_initializable<D>
      : exec(), dist() {}

  Backend(E execution, D distribution)
      : exec(std::move(execution)), dist(std::move(distribution)) {}

  template <typename T>
  Buffer<T> allocate(std::string_view label, std::size_t n) const {
    return M::template allocate<T>(label, n);
  }

  /// Convenience: local sum over a flat range, then sum across processes.
  /// Not the only reduction interface; the lattice layer builds local,
  /// global and subset reductions from exec and dist directly.
  template <typename F> double globalSum(utils::Range r, const F &f) const {
    return dist.allReduceSum(exec.parallelSum(r, f));
  }
};


template <typename B> struct IsBackend : std::false_type {};

template <typename E, typename M, typename D>
struct IsBackend<Backend<E, M, D>> : std::true_type {};

template <typename B>
concept BackendType = IsBackend<B>::value;

} // namespace kosmic::core::execution
