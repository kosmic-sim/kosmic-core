#pragma once

#include <Kosmic/Lattice/Lattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Strategy/Strategy.h>

#include <concepts>

namespace kosmic::core::lattice {

/// Input of a discretizer: D : (M, P) -> L.
///
/// @tparam G       Concrete geometry type (M).
/// @tparam Params  Discretization parameters (P): resolution, point
///                 distribution, refinement setup — specific to the strategy.
///
/// The geometry is carried by value: discretizers are host-side, run once
/// per stage setup, and geometries are small.
template <spacetime::SpacetimeGeometry G, typename Params>
struct Discretization {
  using geometry_type = G;
  using parameters_type = Params;

  G geometry;
  Params parameters;
};

template <typename T>
struct IsDiscretization : std::false_type {};

template <typename G, typename P>
struct IsDiscretization<Discretization<G, P>> : std::true_type {};

/// A strategy that discretizes a geometry into a lattice.
///
/// Requirements:
///  - input is a Discretization<G, Params>;
///  - output satisfies Lattice;
///  - output discretizes the same geometry type it was given;
///  - realized as a Mapping (produces a new lattice; never in place).
///
/// Host-side only: no KOSMIC_FUNCTION members are required.
template <typename S, typename Context = strategy::NullContext>
concept DiscretizerStrategy =
  strategy::Mapping<S, Context> &&
  IsDiscretization<typename S::input>::value &&
  Lattice<typename S::output> &&
  std::same_as<typename S::output::geometry_type,
               typename S::input::geometry_type>;

} // namespace kosmic::core::lattice
