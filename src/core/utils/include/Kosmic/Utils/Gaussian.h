#pragma once

#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Math.h>
#include <Kosmic/Utils/Portability.h>

#include <cstdint>

/// Gaussian sampling on CounterRNG: stateless, decomposition-independent,
/// device-callable. Fully specified (Box-Muller), not delegated to
/// standard-library distributions.
///
/// Draw indexing (per (seed, index, stream)):
///  - normal pair p uses uniformDouble draws 2p and 2p + 1;
///  - standardNormal draw d is component (d mod 2) of pair floor(d / 2).
/// Do not mix Gaussian and uniform draws on the same (index, stream) with
/// overlapping draw numbers; use distinct streams.
/// Precondition: p < 2^32 (equivalently d < 2^33).
namespace kosmic::utils {

/// Two independent N(0, 1) samples.
struct NormalPair {
  double first = 0.0;
  double second = 0.0;
};

/// Complex sample with independent real and imaginary parts.
/// Returned as a plain struct; callers build their own complex type
/// (Kokkos::complex on devices).
struct ComplexSample {
  double re = 0.0;
  double im = 0.0;
};

/// Box-Muller transform of normal pair `pair`:
///   u1 = 1 - U(2p) in (0, 1]   (log finite; u1 = 1 gives radius 0)
///   u2 = U(2p + 1) in [0, 1)
///   r = sqrt(-2 ln u1), theta = 2 pi u2
///   -> (r cos theta, r sin theta)
KOSMIC_FUNCTION inline NormalPair normalPair(const CounterRNG& rng, CounterRNG::index_type index,
                                             CounterRNG::stream_type stream, std::uint64_t pair) {
  const double u1 = 1.0 - rng.uniformDouble(index, stream, 2 * pair);
  const double u2 = rng.uniformDouble(index, stream, 2 * pair + 1);
  const double r = math::sqrt(-2.0 * math::log(u1));
  const double theta = 2.0 * math::pi * u2;
  return {r * math::cos(theta), r * math::sin(theta)};
}

/// One N(0, 1) sample: component (draw mod 2) of pair floor(draw / 2).
KOSMIC_FUNCTION inline double standardNormal(const CounterRNG& rng, CounterRNG::index_type index,
                                             CounterRNG::stream_type stream, std::uint64_t draw = 0) {
  const NormalPair p = normalPair(rng, index, stream, draw >> 1);
  return (draw & 1u) ? p.second : p.first;
}

/// Complex Gaussian with E|z|^2 = 1: Re, Im independent N(0, 1/2).
/// Consumes normal pair `pair`.
KOSMIC_FUNCTION inline ComplexSample complexStandardNormal(const CounterRNG& rng,
                                                           CounterRNG::index_type index,
                                                           CounterRNG::stream_type stream,
                                                           std::uint64_t pair = 0) {
  constexpr double invSqrt2 = 0.70710678118654752440084436210484903928;
  const NormalPair p = normalPair(rng, index, stream, pair);
  return {invSqrt2 * p.first, invSqrt2 * p.second};
}

} // namespace kosmic::utils
