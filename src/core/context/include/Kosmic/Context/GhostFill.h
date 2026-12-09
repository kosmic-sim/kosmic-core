#pragma once

#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Utils/Portability.h>
#include <Kosmic/Utils/Range.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

/// Ghost filling on a LocalLattice by axis sweeps, shared by every context.
///
/// For axis a = 0 .. d-1, the ghost slabs along a are filled over:
///   axes b < a : full local extent (ghosts included, already filled),
///   axis a     : the ghost slab,
///   axes b > a : owned range.
/// Edges and corners are completed by later sweeps, so Box footprints are
/// correct. Each face of axis a is filled by:
///   RANK_INTERFACE    -> an exchange callback (distributed contexts),
///   PERIODIC_SELF     -> local periodic wrap along a,
///   PHYSICAL_BOUNDARY -> the face's boundary policy along a.
/// Where physical faces of two axes meet, the later axis is applied last
/// (e.g. odd x odd reflection = even; a Dirichlet later axis wins).
///
/// All sources along the swept axis lie in the owned range (w <= N), so no
/// sweep reads a slot it writes.
namespace kosmic::core::context {

// ─── Regions ─────────────────────────────────────────────────────────────────

/// Box of local site multi-indices [begin, end) per axis; axis 0 fastest.
template <unsigned D>
struct Region {
  std::array<std::size_t, D> begin{};
  std::array<std::size_t, D> end{};

  KOSMIC_FUNCTION std::size_t size() const {
    std::size_t n = 1;
    for (std::size_t a = 0; a < D; ++a) n *= end[a] - begin[a];
    return n;
  }

  KOSMIC_FUNCTION lattice::LocalMultiIndex<D> at(std::size_t flat) const {
    lattice::LocalMultiIndex<D> m;
    for (std::size_t a = 0; a < D; ++a) {
      const std::size_t extent = end[a] - begin[a];
      m[a] = begin[a] + flat % extent;
      flat /= extent;
    }
    return m;
  }
};

namespace detail {

/// Sweep region for axis `axis` with axis range [lo, hi).
template <lattice::StructuredLattice G>
Region<G::dimension> sweepRegion(const lattice::LocalLattice<G>& l, std::size_t axis,
                                 std::size_t lo, std::size_t hi) {
  Region<G::dimension> r;
  for (std::size_t b = 0; b < G::dimension; ++b) {
    if (b < axis) {
      r.begin[b] = 0;
      r.end[b] = l.extents()[b];
    } else if (b == axis) {
      r.begin[b] = lo;
      r.end[b] = hi;
    } else {
      r.begin[b] = l.ghostWidth()[b];
      r.end[b] = l.ghostWidth()[b] + l.ownedExtents()[b];
    }
  }
  return r;
}

template <typename V>
inline constexpr bool scalable = requires(double a, V v) {
  { a * v } -> std::convertible_to<V>;
  V(0.0);
};

} // namespace detail

/// Ghost slab of a face (side 0 = LOWER, 1 = UPPER).
template <lattice::StructuredLattice G>
Region<G::dimension> ghostSlab(const lattice::LocalLattice<G>& l, std::size_t axis, std::size_t side) {
  const std::size_t w = l.ghostWidth()[axis];
  const std::size_t n = l.ownedExtents()[axis];
  return side == 0 ? detail::sweepRegion(l, axis, 0, w)
                   : detail::sweepRegion(l, axis, w + n, w + n + w);
}

/// Owned slab adjacent to a face, of ghost-width thickness: what a neighbour
/// across that face needs.
template <lattice::StructuredLattice G>
Region<G::dimension> sendSlab(const lattice::LocalLattice<G>& l, std::size_t axis, std::size_t side) {
  const std::size_t w = l.ghostWidth()[axis];
  const std::size_t n = l.ownedExtents()[axis];
  return side == 0 ? detail::sweepRegion(l, axis, w, w + w)
                   : detail::sweepRegion(l, axis, n, n + w);
}

// ─── Local fill along one axis ───────────────────────────────────────────────

/// Fills one face's ghost slab by local wrap (PERIODIC_SELF) or boundary
/// policy (PHYSICAL_BOUNDARY). Physical faces support SITE fields only
/// (checked by validateFill). Runs as a kernel on the backend.
template <typename Storage, execution::BackendType B, lattice::StructuredLattice G>
void fillAxisLocal(const B& backend, const lattice::LocalLattice<G>& local, const Storage& storage,
                   std::size_t axis, std::size_t side, lattice::FaceKind kind, BoundaryPolicy policy) {
  using F = typename Storage::field;
  using V = typename F::valueType;
  constexpr auto P = F::placement;
  constexpr unsigned D = G::dimension;

  const auto region = ghostSlab(local, axis, side);
  const std::size_t w = local.ghostWidth()[axis];
  const std::size_t n = local.ownedExtents()[axis];
  const std::size_t edge = side == 0 ? w : w + n - 1;
  const bool periodic = kind == lattice::FaceKind::PERIODIC_SELF;
  const auto f = storage;
  const auto l = local;

  backend.exec.parallelFor(utils::Range{0, region.size()}, KOSMIC_LAMBDA(std::size_t flat) {
    const auto m = region.at(flat);
    const std::size_t g = m[axis];
    std::size_t src = edge;
    double factor = 1.0;
    bool constant = false;

    if (periodic) {
      src = side == 0 ? g + n : g - n;
    } else {
      const std::size_t k = side == 0 ? w - g : g - edge;  // depth >= 1
      switch (policy.kind) {
        case BoundaryKind::ZERO_GRADIENT: src = edge; break;
        case BoundaryKind::REFLECT_EVEN:  src = side == 0 ? edge + k : edge - k; break;
        case BoundaryKind::REFLECT_ODD:   src = side == 0 ? edge + k : edge - k; factor = -1.0; break;
        case BoundaryKind::DIRICHLET:     src = edge; constant = true; break;
        case BoundaryKind::UNSPECIFIED:   src = edge; break;  // unreachable: validated
      }
    }

    auto ms = m;
    ms[axis] = src;
    const auto s = l.linear(m);
    const auto t = l.linear(ms);

    if constexpr (P == lattice::LatticePlacement::SITE) {
      if constexpr (detail::scalable<V>) {
        if (constant) { f(s) = V(policy.value); return; }
        if (factor != 1.0) { f(s) = factor * f(t); return; }
      }
      f(s) = f(t);
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      for (std::size_t ax = 0; ax < D; ++ax) f(l.link(s, ax)) = f(l.link(t, ax));
    } else {
      f(l.cell(s)) = f(l.cell(t));
    }
  });
}

// ─── Packing (host, for exchanges) ───────────────────────────────────────────

/// Number of values a region holds for a field (LINK: d per site).
template <typename Storage, unsigned D>
std::size_t slabValues(const Region<D>& r) {
  constexpr auto P = Storage::field::placement;
  return r.size() * (P == lattice::LatticePlacement::LINK ? D : 1);
}

/// Host-side copy of a region's values into `out` (canonical order: region
/// order, then link axis). Requires host-accessible memory.
template <typename Storage, lattice::StructuredLattice G>
void packSlab(const lattice::LocalLattice<G>& l, const Storage& f, const Region<G::dimension>& r,
              typename Storage::field::valueType* out) {
  constexpr auto P = Storage::field::placement;
  std::size_t idx = 0;
  for (std::size_t flat = 0; flat < r.size(); ++flat) {
    const auto s = l.linear(r.at(flat));
    if constexpr (P == lattice::LatticePlacement::SITE) {
      out[idx++] = f(s);
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      for (std::size_t ax = 0; ax < G::dimension; ++ax) out[idx++] = f(l.link(s, ax));
    } else {
      out[idx++] = f(l.cell(s));
    }
  }
}

/// Inverse of packSlab.
template <typename Storage, lattice::StructuredLattice G>
void unpackSlab(const lattice::LocalLattice<G>& l, const Storage& f, const Region<G::dimension>& r,
                const typename Storage::field::valueType* in) {
  constexpr auto P = Storage::field::placement;
  std::size_t idx = 0;
  for (std::size_t flat = 0; flat < r.size(); ++flat) {
    const auto s = l.linear(r.at(flat));
    if constexpr (P == lattice::LatticePlacement::SITE) {
      f(s) = in[idx++];
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      for (std::size_t ax = 0; ax < G::dimension; ++ax) f(l.link(s, ax)) = in[idx++];
    } else {
      f(l.cell(s)) = in[idx++];
    }
  }
}

// ─── Validation and sweeps ───────────────────────────────────────────────────

namespace detail {

/// Host-side checks before filling one field.
template <lattice::LatticePlacement P, typename V, lattice::StructuredLattice G>
void validateFill(const lattice::LocalLattice<G>& local, const BoundaryPolicies<G::dimension>& policies,
                  bool allowRankInterface) {
  for (std::size_t a = 0; a < G::dimension; ++a) {
    for (std::size_t side = 0; side < 2; ++side) {
      const auto kind = local.faceKind(a, side == 0 ? lattice::Side::LOWER : lattice::Side::UPPER);
      if (kind == lattice::FaceKind::RANK_INTERFACE) {
        if (!allowRankInterface)
          throw std::logic_error("ghost fill: rank interfaces require a distributed context");
        continue;
      }
      if (kind != lattice::FaceKind::PHYSICAL_BOUNDARY) continue;

      const BoundaryPolicy& p = policies[a][side];
      if (P != lattice::LatticePlacement::SITE)
        throw std::logic_error("ghost fill: physical boundaries support SITE fields only");
      if (p.kind == BoundaryKind::UNSPECIFIED)
        throw std::invalid_argument("ghost fill: physical face without a boundary policy");
      p.validate();
      if (p.needsArithmetic() && !scalable<V>)
        throw std::logic_error("ghost fill: boundary policy needs arithmetic the value type lacks");
      if (p.isReflection() && local.ghostWidth()[a] + 1 > local.ownedExtents()[a])
        throw std::invalid_argument("ghost fill: reflection needs owned extent > ghost width");
    }
  }
}

} // namespace detail

/// Axis sweeps over all ghost slabs of one field. `exchange(axis)` must fill
/// every RANK_INTERFACE face of that axis; it is called before the local
/// faces of the same axis are filled.
template <typename Storage, execution::BackendType B, lattice::StructuredLattice G, typename Exchange>
void sweepGhosts(const B& backend, const lattice::LocalLattice<G>& local, const Storage& storage,
                 const BoundaryPolicies<G::dimension>& policies, Exchange&& exchange) {
  for (std::size_t a = 0; a < G::dimension; ++a) {
    if (local.ghostWidth()[a] == 0) continue;
    const auto lower = local.faceKind(a, lattice::Side::LOWER);
    const auto upper = local.faceKind(a, lattice::Side::UPPER);

    if (lower == lattice::FaceKind::RANK_INTERFACE || upper == lattice::FaceKind::RANK_INTERFACE)
      exchange(a);

    if (lower != lattice::FaceKind::RANK_INTERFACE)
      fillAxisLocal(backend, local, storage, a, 0, lower, policies[a][0]);
    if (upper != lattice::FaceKind::RANK_INTERFACE)
      fillAxisLocal(backend, local, storage, a, 1, upper, policies[a][1]);
  }
}

/// Single-process ghost filling: every face must be PERIODIC_SELF or
/// PHYSICAL_BOUNDARY. HOMOGENEOUS fields have no ghosts.
template <typename Storage, execution::BackendType B, lattice::StructuredLattice G>
void fillGhosts(const B& backend, const lattice::LocalLattice<G>& local, const Storage& storage,
                const BoundaryPolicies<G::dimension>& policies) {
  using F = typename Storage::field;
  if constexpr (F::placement == lattice::LatticePlacement::HOMOGENEOUS) {
    return;
  } else {
    detail::validateFill<F::placement, typename F::valueType>(local, policies, false);
    sweepGhosts(backend, local, storage, policies, [](std::size_t) {
      throw std::logic_error("ghost fill: rank interface reached in a single-process context");
    });
  }
}

} // namespace kosmic::core::context
