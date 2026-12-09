#pragma once

#include <cstdint>

namespace kosmic::core::configuration {

/// Time and homogeneous background state.
/// Plain value: copied, never shared, by configuration copies.
struct Clock {
  double t = 0.0;     // program time
  double dt = 0.0;    // current time step
  double a = 1.0;     // scale factor
  double aDot = 0.0;  // da/dt
  std::uint64_t step = 0;

  double hubble() const { return aDot / a; }
};

} // namespace kosmic::core::configuration
