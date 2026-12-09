#pragma once

namespace kosmic::core::theory {

/// Sign convention of the metric.
///   MOSTLY_PLUS  : (-, +, +, +)
///   MOSTLY_MINUS : (+, -, -, -)
enum class MetricSignature { MOSTLY_PLUS, MOSTLY_MINUS };

/// Compile-time description of the spacetime a theory lives in.
///
/// @tparam SpatialDimension  Number of spatial dimensions d (lattice rank);
///                           the full spacetime dimension is d + 1.
/// @tparam Signature         Metric sign convention used by all sectors.
///
/// Carries conventions only; dynamical geometry (a(t), BSSN variables)
/// belongs to the Background, not here.
template <unsigned SpatialDimension, MetricSignature Signature>
struct Spacetime {
  static_assert(SpatialDimension >= 1, "Spacetime: spatial dimension must be >= 1");

  static constexpr unsigned spatialDimension = SpatialDimension;
  static constexpr unsigned dimension = SpatialDimension + 1;
  static constexpr MetricSignature signature = Signature;

};

} // namespace kosmic::core::theory
