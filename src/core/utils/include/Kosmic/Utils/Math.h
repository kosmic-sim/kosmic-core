#pragma once

#include <Kosmic/Utils/Portability.h>

/// Device-portable scalar math.
///
/// Default: standard C++. A backend may substitute its own implementation by
/// defining KOSMIC_MATH_HEADER at build level (see backends/kokkos/portability).
/// That header must define the complete kosmic::utils::math interface below,
/// with every function except isFinite device-callable:
///   floor, round (half away from zero), sqrt, log, exp, sin, cos, isFinite.
#ifdef KOSMIC_MATH_HEADER
#include KOSMIC_MATH_HEADER
#else

#include <cmath>

namespace kosmic::utils::math {

KOSMIC_FUNCTION inline double floor(double x) { return std::floor(x); }

/// Rounds half away from zero (matches std::round).
KOSMIC_FUNCTION inline double round(double x) { return std::round(x); }

KOSMIC_FUNCTION inline double sqrt(double x) { return std::sqrt(x); }
KOSMIC_FUNCTION inline double log(double x) { return std::log(x); }
KOSMIC_FUNCTION inline double exp(double x) { return std::exp(x); }
KOSMIC_FUNCTION inline double sin(double x) { return std::sin(x); }
KOSMIC_FUNCTION inline double cos(double x) { return std::cos(x); }

/// Host-only: used for validation before any kernel runs.
inline bool isFinite(double x) { return std::isfinite(x); }

} // namespace kosmic::utils::math

#endif

namespace kosmic::utils::math {

/// pi to double precision; independent of the selected implementation.
inline constexpr double pi = 3.141592653589793238462643383279502884;

} // namespace kosmic::utils::math

namespace kosmic::core::utils {
namespace math = ::kosmic::utils::math;
}
