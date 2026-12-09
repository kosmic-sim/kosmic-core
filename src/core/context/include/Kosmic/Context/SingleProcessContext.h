#pragma once

#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Context/GhostFill.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Lattice/StorageLattice.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

/// Execution context for single-process runs, on any backend.
///
/// Provides the three context capabilities used by the core:
///   backend()                      backend for traversals
///   synchronize<ReadSet>(config)   fills ghosts needed by the declared reads
///   hostRead(storage)              host value of a HOMOGENEOUS field
///
/// Synchronization fills ghosts by local periodic wrap and boundary
/// policies only; a configuration whose lattice has RANK_INTERFACE faces
/// is rejected (distributed context required). Configurations on global
/// lattices (no ghosts) need no synchronization.
namespace kosmic::core::context {

/// Memory whose buffers the host can dereference directly.
/// Backends specialize this for their memory policies.
template <typename M>
struct HostAccessible : std::false_type {};

template <>
struct HostAccessible<execution::HostMemory> : std::true_type {};

namespace detail {

/// Reads that need ghost synchronization: non-zero footprint, not HOMOGENEOUS.
template <typename R>
inline constexpr bool needsSync =
    R::stencil::radius > 0 &&
    R::field::placement != lattice::LatticePlacement::HOMOGENEOUS;

/// True if read I is the first read of its (sector, field) among reads that
/// need synchronization.
template <std::size_t I, typename... R>
consteval bool isFirstSyncTarget() {
  using T = std::tuple_element_t<I, std::tuple<R...>>;
  if (!needsSync<T>) return false;
  constexpr bool sameAndSync[] = {
      (needsSync<R> && std::is_same_v<typename R::sector, typename T::sector> &&
       std::is_same_v<typename R::field, typename T::field>)...};
  for (std::size_t j = 0; j < I; ++j)
    if (sameAndSync[j]) return false;
  return true;
}

/// Calls fn.template operator()<Sector, Field>() once per distinct field that
/// needs synchronization, in first-occurrence order.
template <typename... R, typename Fn>
void forEachSyncTarget(law::ReadSet<R...>, Fn&& fn) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((isFirstSyncTarget<I, R...>()
          ? fn.template operator()<typename R::sector, typename R::field>()
          : void()),
     ...);
  }(std::index_sequence_for<R...>{});
}

/// Storage whose buffer can copy one value to the host (device memory).
template <typename Storage>
concept HostReadableBuffer = requires(const Storage& s) {
  { s.buffer().readHost(std::size_t{0}) } -> std::convertible_to<typename Storage::valueType>;
};

} // namespace detail

/// @tparam B  backend (single process: its distribution has size 1)
/// @tparam D  spatial dimension of the lattices this context serves
template <execution::BackendType B, std::size_t D>
class SingleProcessContext {
public:
  using backend_type = B;
  static constexpr std::size_t dimension = D;

  explicit SingleProcessContext(B backend, BoundaryPolicies<D> policies = {})
      : backend_(std::move(backend)), policies_(policies) {
    if (backend_.dist.size() != 1)
      throw std::invalid_argument("SingleProcessContext: backend distribution must have size 1");
  }

  const B& backend() const { return backend_; }
  const BoundaryPolicies<D>& boundaryPolicies() const { return policies_; }

  /// Fills the ghosts of every distinct field read with a non-zero footprint.
  template <typename ReadSetT, typename Config>
  void synchronize(Config& config) {
    using L = typename Config::lattice_type;
    if constexpr (!lattice::OwnershipLattice<L>) {
      return;  // global lattice: no ghosts
    } else {
      static_assert(L::dimension == D, "SingleProcessContext: lattice dimension mismatch");
      const auto& local = config.lattice();
      detail::forEachSyncTarget(ReadSetT{}, [&]<typename S, typename F>() {
        fillGhosts(backend_, local, config.template field<S, F>(), policies_);
      });
    }
  }

  /// Host value of a HOMOGENEOUS field (its single slot): direct read for
  /// host-accessible memory, one-value copy through the buffer otherwise.
  template <typename Storage>
    requires(Storage::field::placement == lattice::LatticePlacement::HOMOGENEOUS &&
             (HostAccessible<typename B::memory>::value || detail::HostReadableBuffer<Storage>))
  typename Storage::valueType hostRead(const Storage& storage) const {
    if constexpr (HostAccessible<typename B::memory>::value) {
      return storage(typename Storage::index{0});
    } else {
      return storage.buffer().readHost(0);
    }
  }

private:
  B backend_;
  BoundaryPolicies<D> policies_;
};

/// Serial CPU context.
template <std::size_t D>
using SerialContext = SingleProcessContext<execution::SerialBackend, D>;

} // namespace kosmic::core::context
