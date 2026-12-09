#pragma once

#include <Kosmic/Strategy/Strategy.h>

#include <concepts>

/// Initial-condition strategies.
///
/// An initializer is an in-place strategy on an already allocated
/// configuration: it writes values (fields, clock) and never allocates.
/// Several initializers compose with strategy::Sequence, e.g.
///   Sequence<InitialClock<Config>, HomogeneousValues, VacuumFluctuations, GaussProjection>
///
/// Contract (semantic):
///  - writes owned physical elements only; ghosts are left stale and are
///    synchronized on demand by the evolver and constraints;
///  - decomposition-independent: values depend only on (seed, field, global
///    element index) and physical parameters, never on rank count or local
///    indices. Random initializers use a counter-based RNG keyed by the
///    global index (LocalLattice::toGlobal), so a given seed produces
///    identical initial fields for any process grid;
///  - may read sector parameters, which setup applies before initializers run.
namespace kosmic::core::setup {

template <typename I, typename Config, typename Context>
concept Initializer =
  strategy::InPlace<I, Context> &&
  std::same_as<typename I::input, Config>;

/// Sets the initial clock: t, a, aDot, and step = 0.
/// dt is not set here; the stage's timestep controller owns it.
template <typename Config>
struct InitialClock {
  using input = Config;
  using output = Config;

  double t = 0.0;
  double a = 1.0;
  double aDot = 0.0;

  template <typename Context>
  void apply(Context&, Config& config) {
    config.clock.t = t;
    config.clock.a = a;
    config.clock.aDot = aDot;
    config.clock.step = 0;
  }
};

} // namespace kosmic::core::setup
