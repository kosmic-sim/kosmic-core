#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Utils/Portability.h>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace kosmic::core::lattice {

/// Anything field storage can be allocated on: slot ranges, validity and an
/// index space for each spatial placement (SITE, LINK, CELL). HOMOGENEOUS
/// storage needs no lattice support: it always has exactly one slot.
///
/// Trivial copyability enables capture by value in kernels; it does not by
/// itself guarantee device accessibility. All members and the operations used
/// in kernels must also be device-compatible (KOSMIC_FUNCTION).
template <typename L>
concept StorageLattice =
  std::is_trivially_copyable_v<L> &&
  requires { { L::indexSpace } -> std::convertible_to<IndexSpace>; } &&
  requires(const L& l,
           Index<L::indexSpace, LatticePlacement::SITE> s,
           Index<L::indexSpace, LatticePlacement::LINK> k,
           Index<L::indexSpace, LatticePlacement::CELL> c) {
    { l.siteSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::SITE>>;
    { l.linkSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::LINK>>;
    { l.cellSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::CELL>>;
    { l.isValid(s) } -> std::same_as<bool>;
    { l.isValid(k) } -> std::same_as<bool>;
    { l.isValid(c) } -> std::same_as<bool>;
  };

/// Storage lattice with an ownership notion and a rank (rank-local lattices).
template <typename L>
concept OwnershipLattice = StorageLattice<L> &&
  requires(const L& l,
           Index<L::indexSpace, LatticePlacement::SITE> s,
           Index<L::indexSpace, LatticePlacement::LINK> k,
           Index<L::indexSpace, LatticePlacement::CELL> c) {
    { l.isOwned(s) } -> std::same_as<bool>;
    { l.isOwned(k) } -> std::same_as<bool>;
    { l.isOwned(c) } -> std::same_as<bool>;
    { l.rank() } -> std::convertible_to<std::size_t>;
  };

/// Index type of a placement on a given lattice.
template <StorageLattice L, LatticePlacement P>
using IndexOf = Index<L::indexSpace, P>;

/// Slot range of a placement on a given lattice. HOMOGENEOUS: [0, 1).
template <LatticePlacement P, StorageLattice L>
KOSMIC_FUNCTION auto slotRange(const L& l) {
  if constexpr (P == LatticePlacement::SITE) {
    return l.siteSlots();
  } else if constexpr (P == LatticePlacement::LINK) {
    return l.linkSlots();
  } else if constexpr (P == LatticePlacement::CELL) {
    return l.cellSlots();
  } else {
    using I = IndexOf<L, LatticePlacement::HOMOGENEOUS>;
    return IndexRange<L::indexSpace, LatticePlacement::HOMOGENEOUS>{I{0}, I{1}};
  }
}

/// Physical validity of an element, for any placement.
/// HOMOGENEOUS: the single slot is always valid.
template <StorageLattice L, typename I>
  requires(I::space == L::indexSpace)
KOSMIC_FUNCTION bool isValidElement(const L& l, I i) {
  if constexpr (I::placement == LatticePlacement::HOMOGENEOUS) {
    return i.value == 0;
  } else {
    return l.isValid(i);
  }
}

/// Ownership for UPDATES, for any placement.
/// HOMOGENEOUS: every rank owns (and updates) its replica. Reductions must
/// not use this for HOMOGENEOUS; see sumOverOwnedElements.
template <OwnershipLattice L, typename I>
  requires(I::space == L::indexSpace)
KOSMIC_FUNCTION bool isOwnedElement(const L& l, I i) {
  if constexpr (I::placement == LatticePlacement::HOMOGENEOUS) {
    return i.value == 0;
  } else {
    return l.isOwned(i);
  }
}

} // namespace kosmic::core::lattice
