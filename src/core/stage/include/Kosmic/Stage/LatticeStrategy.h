#pragma once

#include <Kosmic/Strategy/Strategy.h>

namespace kosmic::core::stage {

/// In-place strategy on a configuration that may change its lattice
/// (refinement, regridding, cropping). Distinguished from Dynamics by a marker
/// so the Stage can schedule it separately and re-run halo setup afterwards.
template <typename S, typename Context = strategy::NullContext>
concept LatticeStrategy = strategy::InPlace<S, Context> &&
  requires { requires S::modifiesLattice; };

/// No-op lattice strategy for stages without refinement.
template <typename ConfigT>
struct FixedLattice {
  using input = ConfigT;
  using output = ConfigT;
  static constexpr bool modifiesLattice = true;

  template <typename Context>
  void apply(Context&, ConfigT&) const {}
};

} // namespace kosmic::core::stage
