#pragma once

#include <concepts>
#include <cstdint>
#include <tuple>

/// When a stage ends. Independent of constraints: a stopping criterion is not
/// a physics guard.
namespace kosmic::core::stage {

/// A stopping criterion on Config.
///
///   bool reached(const Config& config) const;
///
/// Returns true when the stage should end. Checked once before the first step
/// and after every completed step.
template <typename S, typename Config>
concept StageLimit = requires(const S& limit, const Config& config) {
  { limit.reached(config) } -> std::same_as<bool>;
};

/// Ends when program time reaches tEnd.
/// With a fixed dt, accumulated floating-point time may land just below tEnd
/// and cost one extra step; choose tEnd with that in mind.
struct TimeLimit {
  double tEnd = 0.0;

  template <typename Config>
  bool reached(const Config& config) const { return config.clock.t >= tEnd; }
};

/// Ends when the scale factor reaches aEnd.
struct ScaleFactorLimit {
  double aEnd = 1.0;

  template <typename Config>
  bool reached(const Config& config) const { return config.clock.a >= aEnd; }
};

/// Ends when the absolute step counter (clock.step, cumulative across stages)
/// reaches `step`.
struct StepLimit {
  std::uint64_t step = 0;

  template <typename Config>
  bool reached(const Config& config) const { return config.clock.step >= step; }
};

/// Ends when any of the given limits is reached.
template <typename... Limits>
struct AnyOf {
  std::tuple<Limits...> limits;

  template <typename Config>
    requires(StageLimit<Limits, Config> && ...)
  bool reached(const Config& config) const {
    return std::apply([&](const auto&... l) { return (l.reached(config) || ...); }, limits);
  }
};

} // namespace kosmic::core::stage
