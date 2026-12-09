#pragma once

#include <Kosmic/Lattice/Lattice.h>
#include <Kosmic/Utils/CheckedArithmetic.h>

#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace kosmic::core::lattice {

template <StructuredLattice L> class LocalLattice;

/// How the ghost layer on one face of a rank's block is filled.
///
/// RANK_INTERFACE    : by halo exchange with a neighbouring rank. Includes the
///                     periodic wrap when a periodic axis is split.
/// PHYSICAL_BOUNDARY : by a boundary-condition strategy (bounded axis, end
///                     block).
/// PERIODIC_SELF     : by local periodic wrap (periodic axis not split); no
///                     communication.
///
/// Classification is per face (axis, side), not per rank.
enum class FaceKind { RANK_INTERFACE, PHYSICAL_BOUNDARY, PERIODIC_SELF };

/// Serializable decomposition metadata. Contains no communication state.
template <unsigned D> struct DecompositionMetadata {
  std::array<std::size_t, D> globalExtents{};
  std::array<double, D> domainLower{};
  std::array<double, D> domainUpper{};
  std::array<bool, D> periodic{};
  std::array<std::size_t, D> processGrid{};
  std::array<std::size_t, D> rankCoordinate{};
  std::array<std::size_t, D> ghostWidth{};
};

/// Cartesian block decomposition of a global structured lattice.
///
/// Pure host-side metadata: a deterministic function of
/// (global lattice, process grid, ghost widths). No MPI, no backend types.
/// Every rank constructs the identical object.
///
/// Ownership along axis a, with q = floor(N/P), r = N mod P:
///   block p owns [ p*q + min(p, r), (p+1)*q + min(p+1, r) )
/// Sites are partitioned; links and cells are owned by the owner of their
/// base / lower-corner site. Each physical element has exactly one owner.
///
/// Ranks are ordered with axis 0 fastest, matching site layout.
template <StructuredLattice L> class Decomposition {
public:
  static constexpr unsigned dimension = L::dimension;
  using Axes = std::array<std::size_t, dimension>;

  Decomposition(L global, Axes processGrid, Axes ghostWidth)
      : global_(std::move(global)), grid_(processGrid), ghost_(ghostWidth) {
    using utils::checkedAdd;
    using utils::checkedMul;

    constexpr std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    std::size_t ranks = 1;
    for (std::size_t a = 0; a < dimension; ++a) {
      const std::size_t n = global_.extents()[a];
      const std::size_t p = grid_[a];
      if (p < 1 || p > n)
        throw std::invalid_argument(
            "Decomposition: require 1 <= P_a <= N_a on every axis");
      if (ghost_[a] > n / p)
        throw std::invalid_argument(
            "Decomposition: ghost width exceeds smallest block on an axis");
      if (p > maxSize / ranks)
        throw std::overflow_error("Decomposition: rank count overflow");

      const std::size_t span = checkedAdd(
          checkedMul(2, checkedAdd(n, ghost_[a], "Decomposition: extent overflow"),
                     "Decomposition: extent overflow"),
          1, "Decomposition: extent overflow");
      if (span > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
        throw std::overflow_error(
            "Decomposition: extents not representable as signed offsets");

      rankStride_[a] = ranks;
      ranks *= p;
    }
    rankCount_ = ranks;
  }

  const L &global() const { return global_; }
  const Axes &processGrid() const { return grid_; }
  const Axes &ghostWidth() const { return ghost_; }
  std::size_t rankCount() const { return rankCount_; }

  // ── Rank <-> process-grid coordinate ─────────────────────────────────────

  Axes rankCoordinate(std::size_t rank) const {
    if (rank >= rankCount_)
      throw std::out_of_range("Decomposition: rank out of range");
    Axes c{};
    for (std::size_t a = 0; a < dimension; ++a)
      c[a] = (rank / rankStride_[a]) % grid_[a];
    return c;
  }

  std::size_t rankOf(const Axes &coordinate) const {
    std::size_t rank = 0;
    for (std::size_t a = 0; a < dimension; ++a) {
      if (coordinate[a] >= grid_[a])
        throw std::out_of_range("Decomposition: rank coordinate out of range");
      rank += coordinate[a] * rankStride_[a];
    }
    return rank;
  }

  // ── Ownership ────────────────────────────────────────────────────────────

  /// First owned node of block p along axis a.
  std::size_t blockBegin(std::size_t a, std::size_t p) const {
    checkAxis(a);
    if (p > grid_[a])
      throw std::out_of_range(
          "Decomposition: block index out of range"); // p == P allowed: end sentinel
    const auto [q, r] = qr(a);
    return p * q + (p < r ? p : r);
  }

  /// One past the last owned node of block p along axis a.
  std::size_t blockEnd(std::size_t a, std::size_t p) const {
    checkAxis(a);
    if (p >= grid_[a])
      throw std::out_of_range("Decomposition: block index out of range");
    return blockBegin(a, p + 1);
  }

  /// Block index along axis a owning global node i (inverse of blockBegin).
  std::size_t blockOf(std::size_t a, std::size_t i) const {
    checkAxis(a);
    if (i >= global_.extents()[a])
      throw std::out_of_range("Decomposition: node index out of range");
    const auto [q, r] = qr(a);
    const std::size_t split = (q + 1) * r;
    return i < split ? i / (q + 1) : r + (i - split) / q;
  }

  /// Owner of a physical element.
  /// Throws std::out_of_range for a non-slot, std::invalid_argument for padding.
  std::size_t ownerOf(GlobalSite s) const {
    requireElement(s, global_.siteSlots().end.value);
    return ownerOfSite(s);
  }

  std::size_t ownerOf(GlobalLink k) const {
    requireElement(k, global_.linkSlots().end.value);
    return ownerOfSite(global_.linkSite(k));
  }

  std::size_t ownerOf(GlobalCell c) const {
    requireElement(c, global_.cellSlots().end.value);
    return ownerOfSite(global_.cellSite(c));
  }

  // ── Faces ────────────────────────────────────────────────────────────────

  FaceKind faceKind(std::size_t rank, std::size_t a, Side side) const {
    checkAxis(a);
    const bool periodic = global_.geometry().domain().periodic[a];
    if (periodic) {
      (void)rankCoordinate(rank); // validate rank
      return grid_[a] == 1 ? FaceKind::PERIODIC_SELF : FaceKind::RANK_INTERFACE;
    }
    const std::size_t p = rankCoordinate(rank)[a];
    const bool atEnd = side == Side::LOWER ? p == 0 : p + 1 == grid_[a];
    return atEnd ? FaceKind::PHYSICAL_BOUNDARY : FaceKind::RANK_INTERFACE;
  }

  /// Neighbouring rank across a face. Precondition: faceKind == RANK_INTERFACE.
  std::size_t neighbourRank(std::size_t rank, std::size_t a, Side side) const {
    checkAxis(a);
    Axes c = rankCoordinate(rank);
    const std::size_t p = grid_[a];
    c[a] = side == Side::UPPER ? (c[a] + 1) % p : (c[a] + p - 1) % p;
    return rankOf(c);
  }

  // ── Rank-local view and metadata ─────────────────────────────────────────

  LocalLattice<L> local(std::size_t rank) const;

  DecompositionMetadata<dimension> metadata(std::size_t rank) const {
    DecompositionMetadata<dimension> m;
    const auto &domain = global_.geometry().domain();
    m.globalExtents = global_.extents();
    m.domainLower = domain.lower;
    m.domainUpper = domain.upper;
    m.periodic = domain.periodic;
    m.processGrid = grid_;
    m.rankCoordinate = rankCoordinate(rank);
    m.ghostWidth = ghost_;
    return m;
  }

private:
  struct QR {
    std::size_t q, r;
  };
  QR qr(std::size_t a) const {
    const std::size_t n = global_.extents()[a];
    return {n / grid_[a], n % grid_[a]};
  }

  void checkAxis(std::size_t a) const {
    if (a >= dimension)
      throw std::out_of_range("Decomposition: axis out of range");
  }

  template <typename IndexT>
  void requireElement(IndexT i, std::size_t slotEnd) const {
    if (i.value >= slotEnd)
      throw std::out_of_range("Decomposition: index is not a global slot");
    if (!global_.isValid(i))
      throw std::invalid_argument("Decomposition: slot is not a physical element");
  }

  std::size_t ownerOfSite(GlobalSite s) const { // precondition: valid site
    const auto m = global_.multi(s);
    Axes c{};
    for (std::size_t a = 0; a < dimension; ++a)
      c[a] = blockOf(a, m[a]);
    return rankOf(c);
  }

  L global_;
  Axes grid_{};
  Axes ghost_{};
  Axes rankStride_{};
  std::size_t rankCount_ = 0;
};

} // namespace kosmic::core::lattice
