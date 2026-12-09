#pragma once

#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Lattice/Index.h>

#include <concepts>
#include <cstddef>

namespace kosmic::core::lattice {

/// A global discretization of a spatial geometry.
///
/// Slots vs elements:
///  - A *slot* is an indexable storage position in a placement's range.
///  - An *element* is a slot that represents a physical degree of freedom
///    (isValid(index) == true).
///  Implementations may pad ranges for O(1) index arithmetic; padded slots
///  must never participate in evolution or reductions. `*Slots()` ranges give
///  capacity; `valid*Count()` gives the number of physical elements.
///
/// Describes topology and placement only: no field values, processes, ghosts
/// or backends. Discretizes space only; time lives in the Clock.
template <typename L>
concept Lattice =
    requires { typename L::geometry_type; } &&
    spacetime::SpacetimeGeometry<typename L::geometry_type> &&
    (L::dimension == L::geometry_type::spacetime::spatialDimension) &&
    requires(const L &l, GlobalSite s, GlobalLink k, GlobalCell c) {
      { l.geometry() } -> std::same_as<const typename L::geometry_type &>;

      {
        l.siteSlots()
      } -> std::same_as<IndexRange<IndexSpace::GLOBAL, LatticePlacement::SITE>>;
      {
        l.linkSlots()
      } -> std::same_as<IndexRange<IndexSpace::GLOBAL, LatticePlacement::LINK>>;
      {
        l.cellSlots()
      } -> std::same_as<IndexRange<IndexSpace::GLOBAL, LatticePlacement::CELL>>;

      { l.validSiteCount() } -> std::convertible_to<std::size_t>;
      { l.validLinkCount() } -> std::convertible_to<std::size_t>;
      { l.validCellCount() } -> std::convertible_to<std::size_t>;

      { l.isValid(s) } -> std::same_as<bool>;
      { l.isValid(k) } -> std::same_as<bool>;
      { l.isValid(c) } -> std::same_as<bool>;

      { l.position(s) } -> std::same_as<spacetime::Position<L::dimension>>;
      { l.position(k) } -> std::same_as<spacetime::Position<L::dimension>>;
      { l.position(c) } -> std::same_as<spacetime::Position<L::dimension>>;
      /// Cells are identified with their lower-corner site through
      /// cell()/cellSite(); generic code must use these and never assume equal
      /// raw index values.
      { l.cell(s) } -> std::same_as<GlobalCell>; // cell whose lower corner is s
      { l.cellSite(c) } -> std::same_as<GlobalSite>; // lower-corner site of c
    };

/// Lattice with a regular d-dimensional index space and O(1) neighbours.
/// Covers uniform and non-uniform rectilinear lattices (via coordinate()).
///
/// Preconditions of unchecked, kernel-callable members:
///  - every index argument is a slot of this lattice;
///  - axis < dimension; side is LOWER or UPPER;
///  - neighbour(s, axis, side) additionally requires !isBoundary(s, axis,
///  side).
/// Semantic invariants (not enforceable by the concept):
///  - cellSite(cell(s)) == s and cell(cellSite(c)) == c;
///  - linkSite(link(s, a)) == s and linkAxis(link(s, a)) == a;
///  - a valid link or cell has a valid base / lower-corner site.
template <typename L>
concept StructuredLattice =
    Lattice<L> && requires(const L &l, GlobalSite s, GlobalLink k,
                           GlobalMultiIndex<L::dimension> m, std::size_t axis,
                           std::size_t i, Side side) {
      {
        l.extents()
      } -> std::same_as<const std::array<std::size_t, L::dimension> &>;

      { l.linear(m) } -> std::same_as<GlobalSite>;
      { l.multi(s) } -> std::same_as<GlobalMultiIndex<L::dimension>>;

      { l.link(s, axis) } -> std::same_as<GlobalLink>;
      { l.linkSite(k) } -> std::same_as<GlobalSite>;
      { l.linkAxis(k) } -> std::convertible_to<std::size_t>;

      { l.coordinate(axis, i) } -> std::same_as<double>;

      { l.isBoundary(s, axis, side) } -> std::same_as<bool>;
      { l.neighbour(s, axis, side) } -> std::same_as<GlobalSite>;
    };

/// PRELIMINARY. Captures level/patch structure only; parent-child relations
/// and coarse-fine interface queries are NOT yet part of the contract and must
/// be added before the first AMR implementation. Do not rely on this concept
/// as a complete description of a hierarchical lattice.
///
/// Refinement ratios are per axis, r_l = (r_{l,0}, ..., r_{l,d-1}), so
/// anisotropic refinement is not excluded by the interface.
template <typename L>
concept HierarchicalLattice =
    Lattice<L> && requires { typename L::patch_type; } &&
    StructuredLattice<typename L::patch_type> &&
    requires(const L &l, std::size_t level, std::size_t p) {
      { l.levels() } -> std::convertible_to<std::size_t>;
      {
        l.refinementRatio(level)
      } -> std::same_as<std::array<std::size_t, L::dimension>>;
      { l.patchCount(level) } -> std::convertible_to<std::size_t>;
      { l.patch(level, p) } -> std::same_as<const typename L::patch_type &>;
    };
} // namespace kosmic::core::lattice
