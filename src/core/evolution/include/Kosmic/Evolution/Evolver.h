#pragma once

#include <Kosmic/Strategy/Strategy.h>

#include <concepts>

/// Common evolver contract.
///
/// An evolver realizes E[L, dt] : C -> C as an in-place strategy. The law is
/// an immutable dependency held by the evolver; dt is read from
/// config.clock.dt (set by a separate timestep controller).
///
/// Evolvers own:
///  - the integration schedule (sub-steps and their coefficients);
///  - when ghost synchronization is required (derived from law declarations);
///  - when the background is advanced.
/// Evolvers do not own: physics (laws), how synchronization is performed
/// (context), timestep selection (controller), step counting (stage executor).
///
/// Synchronization interface expected from contexts:
///
///   template <typename ReadSetT, typename Config>
///   void synchronize(Config& config);
///
/// The ReadSet carries fields and footprints (Point / Star<R> / Box<R>); the
/// context maps them onto halo exchange, periodic self-wrap and physical
/// boundary filling. Each evolver constrains this requirement on the exact
/// read-set type it synchronizes, not on a generic probe.
namespace kosmic::core::evolution {

/// Context for configurations on undecomposed global lattices: there are no
/// ghosts (stencils wrap through the lattice's neighbour()), so
/// synchronization is a no-op for every read set.
struct NoSynchronization {
  template <typename ReadSetT, typename Config>
  void synchronize(Config&) {}
};

/// An evolver usable in a given context.
///
/// Requirements:
///  - in-place strategy on its configuration type;
///  - exposes the law it integrates (law_type);
///  - declares its formal order of accuracy.
template <typename E, typename Context>
concept Evolver =
  strategy::InPlace<E, Context> &&
  requires {
    typename E::law_type;
    { E::order } -> std::convertible_to<unsigned>;
  };

} // namespace kosmic::core::evolution
