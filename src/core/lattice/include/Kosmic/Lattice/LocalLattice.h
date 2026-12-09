#pragma once

#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Utils/CheckedArithmetic.h>
#include <Kosmic/Utils/Portability.h>

#include <array>
#include <cstddef>

namespace kosmic::core::lattice {

/// Result of mapping a global element to rank-local storage.
enum class LocalPresence {
  OWNED,            // owned by this rank; index is the owned copy
  GHOST,            // present only as a ghost copy on this rank
  NOT_PRESENT,      // physical global element, not stored on this rank
  INVALID_ELEMENT,  // global slot exists but is not a physical element (padding)
  INVALID_INDEX     // not a slot of the global lattice
};

template <typename LocalIndexT>
struct LocalLookup {
  LocalPresence presence = LocalPresence::INVALID_INDEX;
  LocalIndexT index{};  // meaningful only for OWNED or GHOST
};

/// Result of mapping a local slot to the global lattice.
template <typename GlobalIndexT>
struct GlobalLookup {
  bool present = false;  // false: ghost beyond a physical boundary (no global element)
  GlobalIndexT index{};
};

/// One rank's realization of a global structured lattice.
///
/// Local slots: owned block padded by ghostWidth[a] on both sides of every
/// axis; axis 0 fastest; owned region starts at local multi-index w.
///
/// Three independent properties of a local slot:
///  - ownership : owned vs ghost;
///  - presence  : whether it maps to a global element (ghosts beyond a
///                physical boundary do not);
///  - validity  : whether that global element is physical (global isValid).
/// A local slot is physically valid iff it maps to a global element that is
/// valid. Ghost status does not affect validity.
template <StructuredLattice L>
class LocalLattice {
public:
  static constexpr unsigned dimension = L::dimension;
  static constexpr IndexSpace indexSpace = IndexSpace::LOCAL;
  using Axes = std::array<std::size_t, dimension>;
  using Position = spacetime::Position<dimension>;

  // ── Shape ────────────────────────────────────────────────────────────────

  KOSMIC_FUNCTION const Axes& extents() const { return localExtents_; }  // owned + 2w
  KOSMIC_FUNCTION const Axes& ownedExtents() const { return ownedExtents_; }
  KOSMIC_FUNCTION const Axes& ghostWidth() const { return ghost_; }
  KOSMIC_FUNCTION const Axes& ownedBegin() const { return ownedBegin_; }  // global node index
  KOSMIC_FUNCTION std::size_t rank() const { return rank_; }

  KOSMIC_FUNCTION IndexRange<IndexSpace::LOCAL, LatticePlacement::SITE> siteSlots() const {
    return {LocalSite{0}, LocalSite{siteCount_}};
  }
  KOSMIC_FUNCTION IndexRange<IndexSpace::LOCAL, LatticePlacement::LINK> linkSlots() const {
    return {LocalLink{0}, LocalLink{siteCount_ * dimension}};
  }
  KOSMIC_FUNCTION IndexRange<IndexSpace::LOCAL, LatticePlacement::CELL> cellSlots() const {
    return {LocalCell{0}, LocalCell{siteCount_}};
  }

  FaceKind faceKind(std::size_t a, Side side) const { return faces_[a][side == Side::UPPER]; }

  // ── Local indexing ───────────────────────────────────────────────────────

  KOSMIC_FUNCTION LocalSite linear(const LocalMultiIndex<dimension>& m) const {
    std::size_t s = 0;
    for (std::size_t a = 0; a < dimension; ++a) s += m[a] * stride_[a];
    return LocalSite{s};
  }

  KOSMIC_FUNCTION LocalMultiIndex<dimension> multi(LocalSite s) const {
    LocalMultiIndex<dimension> m;
    std::size_t r = s.value;
    for (std::size_t a = 0; a < dimension; ++a) {
      m[a] = r % localExtents_[a];
      r /= localExtents_[a];
    }
    return m;
  }

  KOSMIC_FUNCTION LocalLink link(LocalSite s, std::size_t a) const { return LocalLink{s.value * dimension + a}; }
  KOSMIC_FUNCTION LocalSite linkSite(LocalLink k) const { return LocalSite{k.value / dimension}; }
  KOSMIC_FUNCTION std::size_t linkAxis(LocalLink k) const { return k.value % dimension; }

  KOSMIC_FUNCTION LocalCell cell(LocalSite s) const { return LocalCell{s.value}; }
  KOSMIC_FUNCTION LocalSite cellSite(LocalCell c) const { return LocalSite{c.value}; }

  /// Local neighbour by stride. Unchecked precondition: the result is a local
  /// slot. For an owned site this holds for a one-step neighbour across a rank
  /// face only if ghostWidth[a] >= 1; with zero-width halos it does not.
  KOSMIC_FUNCTION LocalSite neighbour(LocalSite s, std::size_t a, Side side) const {
    return LocalSite{side == Side::UPPER ? s.value + stride_[a] : s.value - stride_[a]};
  }

  // ── Ownership ────────────────────────────────────────────────────────────

  KOSMIC_FUNCTION bool isOwned(LocalSite s) const {
    const auto m = multi(s);
    for (std::size_t a = 0; a < dimension; ++a)
      if (m[a] < ghost_[a] || m[a] >= ghost_[a] + ownedExtents_[a]) return false;
    return true;
  }
  KOSMIC_FUNCTION bool isGhost(LocalSite s) const { return !isOwned(s); }
  KOSMIC_FUNCTION bool isOwned(LocalLink k) const { return isOwned(linkSite(k)); }
  KOSMIC_FUNCTION bool isOwned(LocalCell c) const { return isOwned(cellSite(c)); }

  // ── Local -> global ──────────────────────────────────────────────────────

  /// Defined for owned and ghost slots. `present == false` only for ghosts
  /// beyond a physical boundary of a bounded axis.
  KOSMIC_FUNCTION GlobalLookup<GlobalSite> toGlobal(LocalSite s) const {
    const auto m = multi(s);
    GlobalMultiIndex<dimension> g;
    for (std::size_t a = 0; a < dimension; ++a) {
      const auto n = static_cast<std::ptrdiff_t>(global_.extents()[a]);
      auto i = static_cast<std::ptrdiff_t>(ownedBegin_[a] + m[a]) -
               static_cast<std::ptrdiff_t>(ghost_[a]);
      if (periodic_[a]) {
        i = ((i % n) + n) % n;
      } else if (i < 0 || i >= n) {
        return {false, GlobalSite{}};
      }
      g[a] = static_cast<std::size_t>(i);
    }
    return {true, global_.linear(g)};
  }

  KOSMIC_FUNCTION GlobalLookup<GlobalLink> toGlobal(LocalLink k) const {
    const auto site = toGlobal(linkSite(k));
    return {site.present, site.present ? global_.link(site.index, linkAxis(k)) : GlobalLink{}};
  }

  KOSMIC_FUNCTION GlobalLookup<GlobalCell> toGlobal(LocalCell c) const {
    const auto site = toGlobal(cellSite(c));
    return {site.present, site.present ? global_.cell(site.index) : GlobalCell{}};
  }

  // ── Physical validity (global semantics preserved) ───────────────────────

  KOSMIC_FUNCTION bool isValid(LocalSite s) const {
    const auto g = toGlobal(s);
    return g.present && global_.isValid(g.index);
  }

  KOSMIC_FUNCTION bool isValid(LocalLink k) const {
    const auto g = toGlobal(k);
    return g.present && global_.isValid(g.index);
  }

  KOSMIC_FUNCTION bool isValid(LocalCell c) const {
    const auto g = toGlobal(c);
    return g.present && global_.isValid(g.index);
  }

  // ── Global -> local ──────────────────────────────────────────────────────

  /// Host-side. Classification order:
  ///  INVALID_INDEX   -> not a global slot;
  ///  INVALID_ELEMENT -> global slot that is not a physical element;
  ///  OWNED / GHOST / NOT_PRESENT otherwise (owned copy preferred).
  /// With PERIODIC_SELF faces a global site may appear several times locally;
  /// only one representative is returned. For links and cells, presence is
  /// decided by the base / lower-corner site.
  LocalLookup<LocalSite> toLocal(GlobalSite s) const {
    if (s.value >= global_.siteSlots().end.value) return {LocalPresence::INVALID_INDEX, {}};
    if (!global_.isValid(s)) return {LocalPresence::INVALID_ELEMENT, {}};
    return locateSite(s);
  }

  LocalLookup<LocalLink> toLocal(GlobalLink k) const {
    if (k.value >= global_.linkSlots().end.value) return {LocalPresence::INVALID_INDEX, {}};
    if (!global_.isValid(k)) return {LocalPresence::INVALID_ELEMENT, {}};
    const auto site = locateSite(global_.linkSite(k));
    if (!isPresent(site.presence)) return {site.presence, {}};
    return {site.presence, link(site.index, global_.linkAxis(k))};
  }

  LocalLookup<LocalCell> toLocal(GlobalCell c) const {
    if (c.value >= global_.cellSlots().end.value) return {LocalPresence::INVALID_INDEX, {}};
    if (!global_.isValid(c)) return {LocalPresence::INVALID_ELEMENT, {}};
    const auto site = locateSite(global_.cellSite(c));
    if (!isPresent(site.presence)) return {site.presence, {}};
    return {site.presence, cell(site.index)};
  }

  // ── Positions ────────────────────────────────────────────────────────────

  /// Continuous (unwrapped) coordinate of a local site. Ghosts across a
  /// periodic seam lie outside [lower, upper) so stencils see contiguous
  /// coordinates; use geometry().wrap() to map back. Ghosts beyond a bounded
  /// boundary are extrapolated with the edge spacing.
  KOSMIC_FUNCTION Position position(LocalSite s) const {
    const auto m = multi(s);
    Position x;
    for (std::size_t a = 0; a < dimension; ++a) x[a] = nodeCoordinate(a, m[a]);
    return x;
  }

  /// Midpoint between the base site and the next node along the link axis.
  /// A physical position only if isValid(k).
  KOSMIC_FUNCTION Position position(LocalLink k) const {
    const auto m = multi(linkSite(k));
    const std::size_t axis = linkAxis(k);
    Position x;
    for (std::size_t a = 0; a < dimension; ++a)
      x[a] = a == axis ? 0.5 * (nodeCoordinate(a, m[a]) + nodeCoordinate(a, m[a] + 1))
                       : nodeCoordinate(a, m[a]);
    return x;
  }

  /// Centre of the cell: midpoint of its lower and upper nodes on every axis.
  /// A physical position only if isValid(c).
  KOSMIC_FUNCTION Position position(LocalCell c) const {
    const auto m = multi(cellSite(c));
    Position x;
    for (std::size_t a = 0; a < dimension; ++a)
      x[a] = 0.5 * (nodeCoordinate(a, m[a]) + nodeCoordinate(a, m[a] + 1));
    return x;
  }

  /// Continuous coordinate of local node index li along axis a (may be one
  /// past the local extent, for link/cell upper nodes). Unwrapped across
  /// periodic seams; extrapolated with edge spacing beyond bounded boundaries.
  KOSMIC_FUNCTION double nodeCoordinate(std::size_t a, std::size_t li) const {
    const auto n = static_cast<std::ptrdiff_t>(global_.extents()[a]);
    const auto i = static_cast<std::ptrdiff_t>(ownedBegin_[a] + li) -
                   static_cast<std::ptrdiff_t>(ghost_[a]);
    return unwrappedCoordinate(a, i, n);
  }

  const L& global() const { return global_; }

  // ── Structural identity ──────────────────────────────────────────────────

  /// Same global layout, owned region, ghost width, rank and face kinds.
  bool sameLayout(const LocalLattice& other) const {
    return global_.sameLayout(other.global_) && ownedBegin_ == other.ownedBegin_ &&
           ownedExtents_ == other.ownedExtents_ && ghost_ == other.ghost_ &&
           rank_ == other.rank_ && faces_ == other.faces_;
  }

private:
  friend class Decomposition<L>;

  LocalLattice(const Decomposition<L>& d, std::size_t rank)
      : global_(d.global()), ghost_(d.ghostWidth()), rank_(rank) {
    using utils::checkedAdd;
    using utils::checkedMul;

    const auto c = d.rankCoordinate(rank);
    std::size_t total = 1;
    for (std::size_t a = 0; a < dimension; ++a) {
      ownedBegin_[a] = d.blockBegin(a, c[a]);
      ownedExtents_[a] = d.blockEnd(a, c[a]) - ownedBegin_[a];
      const std::size_t pad = checkedMul(2, ghost_[a], "LocalLattice: ghost padding overflow");
      localExtents_[a] = checkedAdd(ownedExtents_[a], pad, "LocalLattice: local extent overflow");
      periodic_[a] = global_.geometry().domain().periodic[a];
      faces_[a][0] = d.faceKind(rank, a, Side::LOWER);
      faces_[a][1] = d.faceKind(rank, a, Side::UPPER);
      stride_[a] = total;
      total = checkedMul(total, localExtents_[a], "LocalLattice: local site count overflow");
    }
    siteCount_ = total;
    checkedMul(siteCount_, dimension, "LocalLattice: local link slot count overflow");
  }

  static bool isPresent(LocalPresence p) {
    return p == LocalPresence::OWNED || p == LocalPresence::GHOST;
  }

  /// Locates a valid global site; preconditions checked by callers.
  LocalLookup<LocalSite> locateSite(GlobalSite s) const {
    const auto g = global_.multi(s);
    LocalMultiIndex<dimension> m;
    bool owned = true;
    for (std::size_t a = 0; a < dimension; ++a) {
      const auto found = localCoordinate(a, g[a]);
      if (!found.present) return {LocalPresence::NOT_PRESENT, {}};
      m[a] = found.index;
      owned = owned && found.owned;
    }
    return {owned ? LocalPresence::OWNED : LocalPresence::GHOST, linear(m)};
  }

  struct AxisLookup {
    bool present;
    bool owned;
    std::size_t index;
  };

  /// Local coordinate of global node gi along axis a, preferring the owned copy.
  AxisLookup localCoordinate(std::size_t a, std::size_t gi) const {
    const auto n = static_cast<std::ptrdiff_t>(global_.extents()[a]);
    const auto begin = static_cast<std::ptrdiff_t>(ownedBegin_[a]);
    const auto w = static_cast<std::ptrdiff_t>(ghost_[a]);
    const auto owned = static_cast<std::ptrdiff_t>(ownedExtents_[a]);

    // Candidate offsets of gi relative to the owned start, including periodic images.
    const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(gi) - begin;
    const std::ptrdiff_t shifts[3] = {0, -n, +n};
    for (std::ptrdiff_t shift : shifts) {
      if (shift != 0 && !periodic_[a]) continue;
      const std::ptrdiff_t off = base + shift;
      if (off >= 0 && off < owned) return {true, true, static_cast<std::size_t>(off + w)};
    }
    for (std::ptrdiff_t shift : shifts) {
      if (shift != 0 && !periodic_[a]) continue;
      const std::ptrdiff_t off = base + shift;
      if (off >= -w && off < owned + w) return {true, false, static_cast<std::size_t>(off + w)};
    }
    return {false, false, 0};
  }

  KOSMIC_FUNCTION double unwrappedCoordinate(std::size_t a, std::ptrdiff_t i, std::ptrdiff_t n) const {
    if (periodic_[a]) {
      const std::ptrdiff_t wrapped = ((i % n) + n) % n;
      const std::ptrdiff_t images = (i - wrapped) / n;
      return global_.coordinate(a, static_cast<std::size_t>(wrapped)) +
             static_cast<double>(images) * global_.geometry().domain().length(a);
    }
    if (i < 0) {
      const double h = global_.coordinate(a, 1) - global_.coordinate(a, 0);
      return global_.coordinate(a, 0) + static_cast<double>(i) * h;
    }
    if (i >= n) {
      const auto last = static_cast<std::size_t>(n - 1);
      const double h = global_.coordinate(a, last) - global_.coordinate(a, last - 1);
      return global_.coordinate(a, last) + static_cast<double>(i - (n - 1)) * h;
    }
    return global_.coordinate(a, static_cast<std::size_t>(i));
  }

  L global_;
  Axes ghost_{};
  Axes ownedBegin_{};
  Axes ownedExtents_{};
  Axes localExtents_{};
  Axes stride_{};
  std::array<bool, dimension> periodic_{};
  std::array<std::array<FaceKind, 2>, dimension> faces_{};
  std::size_t rank_ = 0;
  std::size_t siteCount_ = 0;
};

template <StructuredLattice L>
LocalLattice<L> Decomposition<L>::local(std::size_t rank) const {
  if (rank >= rankCount_) throw std::out_of_range("Decomposition: rank out of range");
  return LocalLattice<L>(*this, rank);
}

} // namespace kosmic::core::lattice
