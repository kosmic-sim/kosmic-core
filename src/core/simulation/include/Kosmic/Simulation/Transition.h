#pragma once

#include <Kosmic/Strategy/Strategy.h>

/// Transitions between consecutive stages.
///
/// A transition T_i : Config_i -> Config_{i+1} is a Mapping strategy. It may
/// change the configuration type (sectors, lattice representation, backend
/// layout); this is the only place where such changes happen.
///
/// Contract (semantic):
///  - carries the clock into the new configuration unchanged in t and step
///    (a, aDot normally unchanged as well); the Simulator verifies t and step;
///  - reads owned physical data, or synchronizes its own reads through the
///    context: coordinate ghosts are stale when a stage ends;
///  - leaves the input configuration's field data unmodified.
namespace kosmic::core::simulation {

template <typename T, typename Context>
concept Transition = strategy::Mapping<T, Context>;

/// Same-type transition that passes the configuration on unchanged.
/// The result is a handle copy: it shares field data with the input.
template <typename Config>
struct PassThrough {
  using input = Config;
  using output = Config;

  template <typename Context>
  output apply(Context&, const input& config) {
    return config;
  }
};

} // namespace kosmic::core::simulation
