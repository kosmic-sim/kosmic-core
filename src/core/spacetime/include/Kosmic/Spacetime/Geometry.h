#pragma once

#include <Kosmic/Utils/Math.h>
#include <Kosmic/Utils/Portability.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>

namespace kosmic::core::spacetime {

// ─── Coordinate types ───────────────────────────────────────────────────────

/// A point in the coordinate chart of a d-dimensional spatial geometry.
template <unsigned D> struct Position {
  std::array<double, D> x{};
  KOSMIC_FUNCTION double &operator[](std::size_t i) { return x[i]; }
  KOSMIC_FUNCTION double operator[](std::size_t i) const { return x[i]; }
};

/// A coordinate displacement between two positions.
/// Distinct from Position so the two cannot be mixed accidentally.
template <unsigned D> struct Displacement {
  std::array<double, D> dx{};
  KOSMIC_FUNCTION double &operator[](std::size_t i) { return dx[i]; }
  KOSMIC_FUNCTION double operator[](std::size_t i) const { return dx[i]; }
};

/// Spatial metric components g_ij at a point, i, j in [0, d).
template <unsigned D> struct SpatialMetric {
  std::array<std::array<double, D>, D> g{};
};

/// Coordinate domain with per-axis bounds and per-axis periodic identification.
///
/// Boundary convention:
///  - Periodic axis: half-open fundamental domain [lower, upper);
///    upper is identified with lower (x ~ x + L).
///  - Bounded axis:  closed interval [lower, upper]; both endpoints belong
///    to the domain. Boundary *conditions* at these endpoints are a lattice
///    concern, not a geometry concern.
///
/// Periodicity belongs to the domain's identifications, not to the metric.
template <unsigned D> struct CoordinateDomain {
  std::array<double, D> lower{};
  std::array<double, D> upper{};
  std::array<bool, D> periodic{};

  KOSMIC_FUNCTION double length(std::size_t axis) const {
    return upper[axis] - lower[axis];
  }

  /// Host-only. Must succeed before any device-side use of the domain.
  /// Rejects non-finite bounds (NaN compares false and would pass silently).
  void validate() const {
    for (std::size_t i = 0; i < D; ++i) {
      if (!kosmic::utils::math::isFinite(lower[i]) || !kosmic::utils::math::isFinite(upper[i]))
        throw std::invalid_argument("CoordinateDomain: bounds must be finite");
      if (!(upper[i] > lower[i]))
        throw std::invalid_argument(
            "CoordinateDomain: upper must exceed lower on every axis");
    }
  }
}; /// Fully periodic cube [0, L)^d.
template <unsigned D> CoordinateDomain<D> periodicBox(double length) {
  CoordinateDomain<D> domain;
  for (std::size_t i = 0; i < D; ++i) {
    domain.lower[i] = 0.0;
    domain.upper[i] = length;
    domain.periodic[i] = true;
  }
  return domain;
}

// ─── Concepts ───────────────────────────────────────────────────────────────

/// Minimal requirements for a spatial geometry.
///
///  separation(x, y) : coordinate displacement from x to y (y - x), with
///                     minimum-image convention along periodic axes.
///  wrap(x)          : maps a position into the fundamental domain along
///                     periodic axes; bounded axes are left untouched.
///  contains(x)      : true if x lies in the domain (after wrapping).
template <typename G>
concept SpacetimeGeometry =
    requires { typename G::spacetime; } &&
    requires(const G &g, const Position<G::spacetime::spatialDimension> &x,
             const Position<G::spacetime::spatialDimension> &y) {
      {
        g.domain()
      }
      -> std::same_as<const CoordinateDomain<G::spacetime::spatialDimension> &>;
      {
        g.separation(x, y)
      } -> std::same_as<Displacement<G::spacetime::spatialDimension>>;
      { g.wrap(x) } -> std::same_as<Position<G::spacetime::spatialDimension>>;
      { g.contains(x) } -> std::same_as<bool>;
    };

/// Optional capability: the spatial metric can be evaluated at a position.
/// Kept separate from SpacetimeGeometry: displacement is not the metric.
template <typename G>
concept MetricGeometry =
    SpacetimeGeometry<G> &&
    requires(const G &g, const Position<G::spacetime::spatialDimension> &x) {
      {
        g.spatialMetric(x)
      } -> std::same_as<SpatialMetric<G::spacetime::spatialDimension>>;
    };

// ─── Shared coordinate operations ───────────────────────────────────────────

namespace detail {

/// Minimum-image displacement y - x along periodic axes; plain difference
/// otherwise.
///
/// Convention: delta -= L * round(delta / L), rounding half away from zero.
///  - Antisymmetric everywhere: separation(x, y) == -separation(y, x),
///    including at |delta| = L/2.
///  - Output range on periodic axes is [-L/2, L/2]; the endpoints represent
///    the same displacement, so the representative is not unique at the tie.
template <unsigned D>
KOSMIC_FUNCTION inline Displacement<D>
minimumImage(const CoordinateDomain<D> &domain, const Position<D> &x,
             const Position<D> &y) {
  Displacement<D> d;
  for (std::size_t i = 0; i < D; ++i) {
    double delta = y[i] - x[i];
    if (domain.periodic[i]) {
      const double L = domain.length(i);
      delta -= L * kosmic::utils::math::round(delta / L);
    }
    d[i] = delta;
  }
  return d;
}

/// Maps periodic coordinates into [lower, upper); bounded axes are unchanged.
template <unsigned D>
KOSMIC_FUNCTION inline Position<D>
wrapPeriodic(const CoordinateDomain<D> &domain, const Position<D> &x) {
  Position<D> w = x;
  for (std::size_t i = 0; i < D; ++i) {
    if (!domain.periodic[i])
      continue;
    const double L = domain.length(i);
    const double shifted = x[i] - domain.lower[i];
    w[i] = domain.lower[i] + shifted - L * kosmic::utils::math::floor(shifted / L);
  }
  return w;
}

} // namespace detail
// ─── Euclidean geometry ─────────────────────────────────────────────────────

/// Flat spatial geometry, g_ij = delta_ij, with arbitrary per-axis periodicity.
/// For FLRW this is the comoving geometry; the scale factor lives in the
/// clock/background and acts on the fields, not on the coordinates.
template <typename SpacetimeT> class EuclideanGeometry {
public:
  using spacetime = SpacetimeT;
  static constexpr unsigned dimension = SpacetimeT::spatialDimension;

  explicit EuclideanGeometry(CoordinateDomain<dimension> domain)
      : domain_(domain) {
    domain_.validate();
  }

  KOSMIC_FUNCTION const CoordinateDomain<dimension> &domain() const {
    return domain_;
  }

  KOSMIC_FUNCTION Displacement<dimension>
  separation(const Position<dimension> &x, const Position<dimension> &y) const {
    return detail::minimumImage(domain_, x, y);
  }

  KOSMIC_FUNCTION Position<dimension> wrap(const Position<dimension> &x) const {
    return detail::wrapPeriodic(domain_, x);
  }

  /// Periodic axes: always true after wrapping (half-open [lower, upper)).
  /// Bounded axes: true iff lower <= x <= upper (closed interval).
  KOSMIC_FUNCTION bool contains(const Position<dimension> &x) const {
    const auto w = wrap(x);
    for (std::size_t i = 0; i < dimension; ++i) {
      if (domain_.periodic[i])
        continue; // always inside after wrapping
      if (w[i] < domain_.lower[i] || w[i] > domain_.upper[i])
        return false;
    }
    return true;
  }

  KOSMIC_FUNCTION SpatialMetric<dimension>
  spatialMetric(const Position<dimension> &) const {
    SpatialMetric<dimension> m;
    for (std::size_t i = 0; i < dimension; ++i)
      m.g[i][i] = 1.0;
    return m;
  }

private:
  CoordinateDomain<dimension> domain_;
};

/// Readable alias for the geometry contract. Geometries stay concrete,
/// statically known types so their operations inline inside kernels.
template <typename G>
concept Geometry = SpacetimeGeometry<G>;

} // namespace kosmic::core::spacetime
