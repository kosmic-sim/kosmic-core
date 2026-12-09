#pragma once

#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Utils/Math.h>

#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <string_view>

/// In-stage validity guards.
///
/// A constraint declares its reads with the law dependency vocabulary and
/// evaluates a dimensionless, normalized residual r >= 0 such that
///   violation  <=>  !(r <= tolerance)
/// The negated form makes a NaN residual a violation; `r > tolerance` would
/// let NaN pass silently.
namespace kosmic::core::stage {

/// Consequence of a violation.
enum class ViolationAction {
  WARN,                 // log and continue
  CHECKPOINT_AND_WARN,  // write a checkpoint immediately, log, continue
  ABORT                 // stop the stage (outcome ABORTED)
};

/// A constraint evaluable on Config in Context.
///
///   using reads = law::ReadSet<...>;
///   static constexpr std::string_view name = "...";
///   double evaluate(Context& ctx, const Config& config) const;
///
/// Contract (semantic):
///  - reads only declared fields within declared footprints;
///  - may assume its declared reads are synchronized on entry (the executor
///    synchronizes them immediately before this evaluation);
///  - returns a dimensionless residual normalized so that the tolerance
///    criterion above is meaningful;
///  - reduces over owned physical elements (each element counted once
///    globally); never modifies the configuration.
template <typename C, typename Config, typename Context>
concept Constraint =
  requires { typename C::reads; } &&
  law::IsReadSet<typename C::reads>::value &&
  requires(const C& constraint, Context& ctx, const Config& config) {
    { C::name } -> std::convertible_to<std::string_view>;
    { constraint.evaluate(ctx, config) } -> std::same_as<double>;
  };

/// Runtime policy of one constraint (filled from the spec).
struct ConstraintPolicy {
  double tolerance = 0.0;
  ViolationAction onViolation = ViolationAction::WARN;
  std::uint64_t every = 1;  // evaluate when clock.step % every == 0

  /// Host-side validation before the stage runs.
  void validate() const {
    if (!utils::math::isFinite(tolerance) || tolerance < 0.0)
      throw std::invalid_argument("ConstraintPolicy: tolerance must be finite and >= 0");
    if (every == 0)
      throw std::invalid_argument("ConstraintPolicy: evaluation interval must be >= 1");
  }
};

/// A constraint instance with its policy, as held by a stage specification.
template <typename C>
struct ScheduledConstraint {
  C constraint;
  ConstraintPolicy policy;
};

/// Record of one violation.
struct Violation {
  std::string_view name;  // refers to C::name (static storage)
  double residual = 0.0;
  double tolerance = 0.0;
  std::uint64_t step = 0;
  ViolationAction action = ViolationAction::WARN;
};

/// The tolerance criterion; NaN counts as a violation.
constexpr bool isViolation(double residual, double tolerance) {
  return !(residual <= tolerance);
}

} // namespace kosmic::core::stage
