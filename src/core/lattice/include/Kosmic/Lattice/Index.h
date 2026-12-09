#pragma once

#include <Kosmic/Lattice/Placement.h>
#include <Kosmic/Utils/Portability.h>
#include <Kosmic/Utils/Range.h>

#include <array>
#include <compare>
#include <cstddef>

namespace kosmic::core::lattice {

/// Index space: the global discretization, or one rank's local realization.
enum class IndexSpace { GLOBAL, LOCAL };

/// Strongly typed flat element index.
///
/// Distinct types for every (space, placement) pair: a global site index
/// cannot be passed where a local site index or a global link index is
/// expected. Construction from a raw integer is explicit.
template <IndexSpace Space, LatticePlacement Placement>
struct Index {
  static constexpr IndexSpace space = Space;
  static constexpr LatticePlacement placement = Placement;

  std::size_t value = 0;

  constexpr Index() = default;
  KOSMIC_FUNCTION constexpr explicit Index(std::size_t v) : value(v) {}

  constexpr auto operator<=>(const Index&) const = default;
};

using GlobalSite = Index<IndexSpace::GLOBAL, LatticePlacement::SITE>;
using GlobalLink = Index<IndexSpace::GLOBAL, LatticePlacement::LINK>;
using GlobalCell = Index<IndexSpace::GLOBAL, LatticePlacement::CELL>;

using LocalSite = Index<IndexSpace::LOCAL, LatticePlacement::SITE>;
using LocalLink = Index<IndexSpace::LOCAL, LatticePlacement::LINK>;
using LocalCell = Index<IndexSpace::LOCAL, LatticePlacement::CELL>;

/// Strongly typed multi-index (i_0, ..., i_{d-1}) of sites.
template <IndexSpace Space, unsigned D>
struct MultiIndex {
  static constexpr IndexSpace space = Space;
  std::array<std::size_t, D> i{};

  KOSMIC_FUNCTION std::size_t& operator[](std::size_t axis) { return i[axis]; }
  KOSMIC_FUNCTION std::size_t operator[](std::size_t axis) const { return i[axis]; }

  constexpr auto operator<=>(const MultiIndex&) const = default;
};

template <unsigned D> using GlobalMultiIndex = MultiIndex<IndexSpace::GLOBAL, D>;
template <unsigned D> using LocalMultiIndex = MultiIndex<IndexSpace::LOCAL, D>;

/// Typed range over one index space and placement.
/// `raw()` is the only exit to the untyped execution Range.
template <IndexSpace Space, LatticePlacement Placement>
struct IndexRange {
  using index = Index<Space, Placement>;

  index begin{};
  index end{};

  constexpr std::size_t size() const { return end.value - begin.value; }
  constexpr utils::Range raw() const { return {begin.value, end.value}; }
};

/// Direction along an axis.
enum class Side : int { LOWER = -1, UPPER = +1 };

} // namespace kosmic::core::lattice
