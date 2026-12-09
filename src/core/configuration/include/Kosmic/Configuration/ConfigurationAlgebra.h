#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Configuration/WriteTargets.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Utils/Portability.h>

#include <concepts>
#include <type_traits>

/// Linear algebra on configurations, restricted to the distinct targets of a
/// law's WriteSet and to owned physical elements (or all physical elements on
/// lattices without ownership). Ghosts are not touched; they are refreshed by
/// synchronization when a stencil needs them.
///
/// Every operation fully defines its result on every target element:
///   zero  : y = 0          (overwrites; never "adds zero")
///   copy  : y = x
///   scale : y = a y
///   axpy  : y = y + a x
///
/// Kernels live in named per-storage functions (detail::*Storage) so that
/// device lambdas are never defined inside another lambda.
namespace kosmic::core::configuration {

/// Value types valid for RK targets: a vector space over the reals.
///
/// Requirements:
///  - T{} is the additive identity (semantic requirement on the value type,
///    verified by tests; not expressible as a concept);
///  - copy-assignable (zero, copy and scale assign);
///  - closed under addition and real scalar multiplication.
/// Group-valued types (SU(N) matrices) do not qualify; they belong to
/// splitting schemes.
template <typename T>
concept VectorSpaceValue =
  std::default_initializable<T> &&
  std::is_copy_assignable_v<T> &&
  requires(T x, T y, double a) {
    { x + y } -> std::convertible_to<T>;
    { a * x } -> std::convertible_to<T>;
    x += y;
  };

template <typename Writes>
struct VectorSpaceTargets : std::false_type {};

template <typename... W>
struct VectorSpaceTargets<law::WriteSet<W...>>
    : std::bool_constant<(VectorSpaceValue<typename W::field::valueType> && ...)> {};

/// Lattices able to report structural identity with another instance.
template <typename L>
concept LayoutComparable = requires(const L& a, const L& b) {
  { a.sameLayout(b) } -> std::same_as<bool>;
};

namespace detail {

/// Owned elements where ownership exists; physical elements otherwise.
template <lattice::LatticePlacement P, typename L, execution::BackendType B, typename Fn>
void forEachTargetElement(const B& backend, const L& lattice, const Fn& fn) {
  if constexpr (lattice::OwnershipLattice<L>) {
    forEachOwnedElement<P>(backend, lattice, fn);
  } else {
    forEachElement<P>(backend, lattice, fn);
  }
}

template <typename Storage, execution::BackendType B>
void zeroStorage(const B& backend, const Storage& ys) {
  using V = typename Storage::valueType;
  using Index = typename Storage::index;
  forEachTargetElement<Storage::field::placement>(backend, ys.lattice(),
                                                  KOSMIC_LAMBDA(Index i) { ys(i) = V{}; });
}

template <typename Storage, execution::BackendType B>
void copyStorage(const B& backend, const Storage& ys, const Storage& xs) {
  using Index = typename Storage::index;
  forEachTargetElement<Storage::field::placement>(backend, ys.lattice(),
                                                  KOSMIC_LAMBDA(Index i) { ys(i) = xs(i); });
}

template <typename Storage, execution::BackendType B>
void scaleStorage(const B& backend, const Storage& ys, double a) {
  using Index = typename Storage::index;
  forEachTargetElement<Storage::field::placement>(backend, ys.lattice(),
                                                  KOSMIC_LAMBDA(Index i) { ys(i) = a * ys(i); });
}

template <typename Storage, execution::BackendType B>
void axpyStorage(const B& backend, const Storage& ys, double a, const Storage& xs) {
  using Index = typename Storage::index;
  forEachTargetElement<Storage::field::placement>(backend, ys.lattice(),
                                                  KOSMIC_LAMBDA(Index i) { ys(i) += a * xs(i); });
}

} // namespace detail

/// y = 0 on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void zero(const B& backend, Config& y) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    detail::zeroStorage(backend, y.template field<S, F>());
  });
}

/// y = x on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void copy(const B& backend, Config& y, const Config& x) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    detail::copyStorage(backend, y.template field<S, F>(), x.template field<S, F>());
  });
}

/// y = a * y on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void scale(const B& backend, Config& y, double a) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    detail::scaleStorage(backend, y.template field<S, F>(), a);
  });
}

/// y = y + a * x on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void axpy(const B& backend, Config& y, double a, const Config& x) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    detail::axpyStorage(backend, y.template field<S, F>(), a, x.template field<S, F>());
  });
}

/// Host-side structural compatibility of two configurations for the Writes
/// targets:
///  - the configurations' lattices have the same layout (sameLayout: geometry,
///    discretization, local extents, owned region, ghost width, rank, faces);
///  - every target's storage was allocated on a lattice of that same layout
///    and has the same slot count.
/// Backend allocation context is not comparable generically and is not checked.
template <typename Writes, typename Config>
  requires LayoutComparable<typename Config::lattice_type>
bool sameStructure(const Config& a, const Config& b) {
  bool same = a.lattice().sameLayout(b.lattice());
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    const auto& fa = a.template field<S, F>();
    const auto& fb = b.template field<S, F>();
    same = same && fa.slots() == fb.slots() &&
           fa.lattice().sameLayout(fb.lattice()) &&
           fa.lattice().sameLayout(a.lattice());
  });
  return same;
}

} // namespace kosmic::core::configuration
