#pragma once

#include <Kosmic/Utils/Math.h>

#include <stdexcept>

/// Owns clock.dt. Evolvers read it; they never choose it.
namespace kosmic::core::stage {

/// Sets config.clock.dt before each step.
///
///   void update(Context& ctx, Config& config);
///
/// May be stateful (adaptive controllers), hence non-const. Modifies only
/// clock.dt.
template <typename T, typename Config, typename Context>
concept TimestepController = requires(T& controller, Context& ctx, Config& config) {
  controller.update(ctx, config);
};

/// Constant time step.
struct FixedTimestep {
  double dt = 0.0;

  explicit FixedTimestep(double step) : dt(step) {
    if (!utils::math::isFinite(dt) || dt == 0.0)
      throw std::invalid_argument("FixedTimestep: dt must be finite and non-zero");
  }

  template <typename Context, typename Config>
  void update(Context&, Config& config) const { config.clock.dt = dt; }
};

} // namespace kosmic::core::stage
