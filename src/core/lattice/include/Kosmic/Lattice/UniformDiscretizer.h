#pragma once

#include <Kosmic/Lattice/Discretizer.h>
#include <Kosmic/Lattice/UniformLattice.h>

#include <array>
#include <cstddef>

namespace kosmic::core::lattice {

/// Parameters of a uniform rectilinear discretization.
///
/// extents[a] = number of nodes along axis a.
/// Spacing follows from the geometry's domain (see UniformLattice):
///   periodic axis: L / N,   bounded axis: L / (N - 1).
template <unsigned D>
struct UniformParameters {
  std::array<std::size_t, D> extents{};
};

/// D : (G, UniformParameters) -> UniformLattice<G>.
///
/// Stateless. Validation (node counts, overflow) is performed by the
/// UniformLattice constructor, so an invalid request throws at setup time,
/// before any kernel runs.
template <spacetime::SpacetimeGeometry G>
struct UniformDiscretizer {
  static constexpr unsigned dimension = G::spacetime::spatialDimension;

  using input = Discretization<G, UniformParameters<dimension>>;
  using output = UniformLattice<G>;

  template <typename Context>
  output apply(Context&, const input& request) {
    return output(request.geometry, request.parameters.extents);
  }
};

} // namespace kosmic::core::lattice
