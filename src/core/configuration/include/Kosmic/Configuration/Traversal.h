#pragma once

#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Utils/Portability.h>

#include <cstddef>

namespace kosmic::core::configuration {

/// Every valid element of placement P *represented on the lattice*. On a
/// LocalLattice this includes valid ghost copies, so a global element may be
/// visited on several ranks. Use forEachOwnedElement for globally unique
/// updates. Valid elements are not assumed contiguous: every slot is visited
/// and the validity predicate masks padding.
///
/// `f` is invoked inside a kernel: it must be a KOSMIC_LAMBDA taking the
/// concrete index type lattice::IndexOf<L, P>.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    const I i{raw};
    if (lattice::isValidElement(l, i)) f(i);
  });
}

/// Physical elements owned by this rank, for UPDATES. Each spatial element
/// is updated on exactly one rank; a HOMOGENEOUS value is updated on every
/// rank (replicas stay identical because every rank applies the same update).
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
void forEachOwnedElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    const I i{raw};
    if (lattice::isValidElement(l, i) && lattice::isOwnedElement(l, i)) f(i);
  });
}

/// Raw slots, including padding and invalid ghosts. Explicit and exceptional:
/// halo packing, I/O, zero-initialization.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachSlot(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    f(I{raw});
  });
}

/// Scalar reduction over physical elements, each counted exactly once across
/// ranks: owned spatial elements; for HOMOGENEOUS, rank 0's replica only.
///
/// Deliberately restricted to double (observables, residuals); not a general
/// reduction abstraction. Collective: every rank must call it. On threaded and
/// GPU backends the local summation order is not fixed, so results are not
/// bitwise reproducible across runs.
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
double sumOverOwnedElements(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  double local = 0.0;
  if constexpr (P == lattice::LatticePlacement::HOMOGENEOUS) {
    local = l.rank() == 0 ? f(I{0}) : 0.0;
  } else {
    local = backend.exec.parallelSum(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
      const I i{raw};
      return (lattice::isValidElement(l, i) && lattice::isOwnedElement(l, i)) ? f(i) : 0.0;
    });
  }
  return backend.dist.allReduceSum(local);
}

/// Convenience overload deriving lattice and placement from a storage.
template <typename S, execution::BackendType B, typename F>
  requires requires {
    typename S::field;
    typename S::lattice_type;
  }
void forEachElement(const B& backend, const S& storage, const F& f) {
  forEachElement<S::field::placement>(backend, storage.lattice(), f);
}

} // namespace kosmic::core::configuration
