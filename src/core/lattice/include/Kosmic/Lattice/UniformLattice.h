#pragma once

#include <Kosmic/Lattice/Lattice.h>
#include <Kosmic/Utils/Portability.h>

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace kosmic::core::lattice {

/// Global uniform rectilinear lattice on a geometry's coordinate domain.
///
/// Node placement per axis (N = extents[axis], L = domain length):
///  - Periodic axis: N nodes on [lower, upper), spacing L / N.
///                   Node N would coincide with node 0.
///  - Bounded axis:  N nodes on [lower, upper], spacing L / (N - 1).
///                   Both endpoints are nodes; requires N >= 2.
///
/// Layout: axis 0 fastest. Link slot = site * d + axis; cell slot = site of
/// its lower corner. Link and cell ranges are padded (one slot per site and
/// axis / per site); padded slots are invalid (isValid == false).
/// Spacing may differ per axis. No ghosts, no decomposition.
template <spacetime::SpacetimeGeometry G>
class UniformLattice {
public:
  using geometry_type = G;
  static constexpr unsigned dimension = G::spacetime::spatialDimension;
  static constexpr IndexSpace indexSpace = IndexSpace::GLOBAL;

  using Extents = std::array<std::size_t, dimension>;
  using Position = spacetime::Position<dimension>;

  UniformLattice(G geometry, Extents extents) : geometry_(geometry), extents_(extents) {
    constexpr std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    const auto& domain = geometry_.domain();

    std::size_t total = 1;
    for (std::size_t a = 0; a < dimension; ++a) {
      const bool periodic = domain.periodic[a];
      if (extents_[a] < (periodic ? 1u : 2u))
        throw std::invalid_argument("UniformLattice: too few nodes on an axis");
      if (extents_[a] > maxSize / total)
        throw std::overflow_error("UniformLattice: site count overflow");

      spacing_[a] = domain.length(a) /
                    static_cast<double>(periodic ? extents_[a] : extents_[a] - 1);
      stride_[a] = total;  // axis 0 fastest
      total *= extents_[a];
    }
    siteCount_ = total;

    if (siteCount_ > maxSize / dimension)
      throw std::overflow_error("UniformLattice: link slot count overflow");

    // No overflow below: each axis term <= siteCount_, so the sum <= siteCount_ * dimension,
    // which the link-slot check above guarantees fits in std::size_t.
    // validCellCount_ <= siteCount_: every factor <= its extent.
    validLinkCount_ = 0;
    validCellCount_ = 1;
    for (std::size_t a = 0; a < dimension; ++a) {
      const bool periodic = domain.periodic[a];
      validLinkCount_ += periodic ? siteCount_ : (siteCount_ / extents_[a]) * (extents_[a] - 1);
      validCellCount_ *= periodic ? extents_[a] : extents_[a] - 1;
    }
  }

  // ── Lattice ──────────────────────────────────────────────────────────────

  KOSMIC_FUNCTION const G& geometry() const { return geometry_; }

  KOSMIC_FUNCTION IndexRange<IndexSpace::GLOBAL, LatticePlacement::SITE> siteSlots() const {
    return {GlobalSite{0}, GlobalSite{siteCount_}};
  }
  KOSMIC_FUNCTION IndexRange<IndexSpace::GLOBAL, LatticePlacement::LINK> linkSlots() const {
    return {GlobalLink{0}, GlobalLink{siteCount_ * dimension}};
  }
  KOSMIC_FUNCTION IndexRange<IndexSpace::GLOBAL, LatticePlacement::CELL> cellSlots() const {
    return {GlobalCell{0}, GlobalCell{siteCount_}};
  }

  KOSMIC_FUNCTION std::size_t validSiteCount() const { return siteCount_; }  // no site padding
  KOSMIC_FUNCTION std::size_t validLinkCount() const { return validLinkCount_; }
  KOSMIC_FUNCTION std::size_t validCellCount() const { return validCellCount_; }

  KOSMIC_FUNCTION bool isValid(GlobalSite) const { return true; }

  /// False for links starting at the upper node of a bounded axis.
  KOSMIC_FUNCTION bool isValid(GlobalLink k) const {
    const std::size_t a = linkAxis(k);
    return geometry_.domain().periodic[a] || !isBoundary(linkSite(k), a, Side::UPPER);
  }

  /// False for cells whose lower corner is the upper node of any bounded axis.
  KOSMIC_FUNCTION bool isValid(GlobalCell c) const {
    const GlobalSite s = cellSite(c);
    for (std::size_t a = 0; a < dimension; ++a)
      if (!geometry_.domain().periodic[a] && isBoundary(s, a, Side::UPPER)) return false;
    return true;
  }

  KOSMIC_FUNCTION Position position(GlobalSite s) const {
    const auto m = multi(s);
    Position x;
    for (std::size_t a = 0; a < dimension; ++a) x[a] = coordinate(a, m[a]);
    return x;
  }

  /// Midpoint of the link from its base site along its axis.
  /// A physical position only if isValid(k); for padded slots the result lies
  /// half a spacing beyond a bounded upper boundary.
  KOSMIC_FUNCTION Position position(GlobalLink k) const {
    Position x = position(linkSite(k));
    const std::size_t a = linkAxis(k);
    x[a] += 0.5 * spacing_[a];
    return x;
  }

  /// Centre of the cell whose lower corner is cellSite(c).
  /// A physical position only if isValid(c).
  KOSMIC_FUNCTION Position position(GlobalCell c) const {
    Position x = position(cellSite(c));
    for (std::size_t a = 0; a < dimension; ++a) x[a] += 0.5 * spacing_[a];
    return x;
  }

  // ── StructuredLattice ────────────────────────────────────────────────────

  KOSMIC_FUNCTION const Extents& extents() const { return extents_; }
  KOSMIC_FUNCTION double spacing(std::size_t axis) const { return spacing_[axis]; }

  KOSMIC_FUNCTION GlobalSite linear(const GlobalMultiIndex<dimension>& m) const {
    std::size_t s = 0;
    for (std::size_t a = 0; a < dimension; ++a) s += m[a] * stride_[a];
    return GlobalSite{s};
  }

  KOSMIC_FUNCTION GlobalMultiIndex<dimension> multi(GlobalSite s) const {
    GlobalMultiIndex<dimension> m;
    std::size_t r = s.value;
    for (std::size_t a = 0; a < dimension; ++a) {
      m[a] = r % extents_[a];
      r /= extents_[a];
    }
    return m;
  }

  KOSMIC_FUNCTION GlobalLink link(GlobalSite s, std::size_t axis) const {
    return GlobalLink{s.value * dimension + axis};
  }
  KOSMIC_FUNCTION GlobalSite linkSite(GlobalLink k) const { return GlobalSite{k.value / dimension}; }
  KOSMIC_FUNCTION std::size_t linkAxis(GlobalLink k) const { return k.value % dimension; }

  KOSMIC_FUNCTION GlobalCell cell(GlobalSite s) const { return GlobalCell{s.value}; }
  KOSMIC_FUNCTION GlobalSite cellSite(GlobalCell c) const { return GlobalSite{c.value}; }

  KOSMIC_FUNCTION double coordinate(std::size_t axis, std::size_t i) const {
    return geometry_.domain().lower[axis] + static_cast<double>(i) * spacing_[axis];
  }

  KOSMIC_FUNCTION bool isBoundary(GlobalSite s, std::size_t axis, Side side) const {
    if (geometry_.domain().periodic[axis]) return false;
    const std::size_t coord = (s.value / stride_[axis]) % extents_[axis];
    return side == Side::LOWER ? (coord == 0) : (coord + 1 == extents_[axis]);
  }

  KOSMIC_FUNCTION GlobalSite neighbour(GlobalSite s, std::size_t axis, Side side) const {
    const std::size_t coord = (s.value / stride_[axis]) % extents_[axis];
    const std::size_t n = extents_[axis];
    const std::size_t next = (side == Side::LOWER) ? (coord == 0 ? n - 1 : coord - 1)
                                                   : (coord + 1 == n ? 0 : coord + 1);
    return GlobalSite{s.value + (next - coord) * stride_[axis]};
  }

  bool sameLayout(const UniformLattice& other) const {
    const auto& d1 = geometry_.domain();
    const auto& d2 = other.geometry_.domain();
    return d1.lower == d2.lower && d1.upper == d2.upper &&
           d1.periodic == d2.periodic && extents_ == other.extents_ &&
           spacing_ == other.spacing_;
  }

private:
  G geometry_;
  Extents extents_{};
  std::array<double, dimension> spacing_{};
  std::array<std::size_t, dimension> stride_{};
  std::size_t siteCount_ = 0;
  std::size_t validLinkCount_ = 0;
  std::size_t validCellCount_ = 0;
};

}  // namespace kosmic::core::lattice
