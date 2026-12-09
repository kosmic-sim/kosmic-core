#pragma once

#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <concepts>

/// Homogeneous backgrounds: bind the clock's background variables
/// (t, a, aDot) of a state to their values at a requested time.
///
/// Evolvers own the schedule (which times are needed) and always call
/// evaluateAt on the state being evaluated (the stage state in RK); the
/// background owns what the values are.
///
/// Two kinds:
///  - prescribed (Minkowski, analytic a(t)): values are functions of t;
///  - self-consistent: a and da/dt are HOMOGENEOUS fields of a sector,
///    integrated by the same scheme as the other fields; the background only
///    binds the clock to the state's values.
///
/// Evaluation is order-independent: stage times may be non-monotonic or lie
/// outside [t0, t0 + dt]. No reversibility of a time integration is assumed.
namespace kosmic::core::law {

/// Stage-evaluable background.
///
///   void beginStep(Context& ctx, Config& config);
///     Captures the step-start background state, if any is needed.
///   void evaluateAt(Context& ctx, Config& state, double t);
///     Sets state.clock.t = t and state.clock.a, state.clock.aDot to the
///     background values for `state` at time t.
///
/// Contract (semantic):
///  - evaluateAt may be called any number of times, at any times, in any
///    order within a step; its result depends only on t, the state passed,
///    and what beginStep captured;
///  - modifies only clock.t, clock.a, clock.aDot; never field data.
template <typename B, typename Config, typename Context>
concept BackgroundLaw = requires(B& background, Context& ctx, Config& config, double t) {
  background.beginStep(ctx, config);
  background.evaluateAt(ctx, config, t);
};

/// Flat, non-expanding background: a = 1, aDot = 0.
struct MinkowskiBackground {
  template <typename Context, typename Config>
  void beginStep(Context&, Config&) const {}

  template <typename Context, typename Config>
  void evaluateAt(Context&, Config& state, double t) const {
    state.clock.t = t;
    state.clock.a = 1.0;
    state.clock.aDot = 0.0;
  }
};

/// Analytic scale factor model: a(t) and da/dt(t).
template <typename M>
concept ScaleFactorModel = requires(const M& model, double t) {
  { model.scaleFactor(t) } -> std::convertible_to<double>;
  { model.scaleFactorRate(t) } -> std::convertible_to<double>;
};

/// Background with a prescribed analytic a(t) (e.g. radiation or matter
/// domination). Stateless: evaluateAt is a direct function evaluation.
template <ScaleFactorModel Model>
struct AnalyticBackground {
  Model model;

  template <typename Context, typename Config>
  void beginStep(Context&, Config&) const {}

  template <typename Context, typename Config>
  void evaluateAt(Context&, Config& state, double t) const {
    state.clock.t = t;
    state.clock.a = model.scaleFactor(t);
    state.clock.aDot = model.scaleFactorRate(t);
  }
};

/// Self-consistent background: a and da/dt are HOMOGENEOUS fields A and ADot
/// of sector S, evolved by the dynamical law (e.g. a Friedmann rate term
/// reading Global energy reductions). This binding makes the state's clock
/// the single view of those fields, so every rate evaluated on a stage state
/// sees that stage's a and da/dt.
///
/// ADot holds da/dt in program time, the same convention as clock.aDot; a
/// sector evolving other variables must provide fields in this convention.
///
/// Context requirement:
///   ctx.hostRead(storage) -> the single HOMOGENEOUS value of `storage`,
///   readable on the host (a one-value device-to-host copy on GPU backends).
template <theory::SectorType S, theory::FieldType A, theory::FieldType ADot>
struct SelfConsistentBackground {
  static_assert(A::placement == theory::LatticePlacement::HOMOGENEOUS &&
                    ADot::placement == theory::LatticePlacement::HOMOGENEOUS,
                "SelfConsistentBackground: scale factor fields must be HOMOGENEOUS");
  static_assert(S::fields::template has<A> && S::fields::template has<ADot>,
                "SelfConsistentBackground: fields must belong to the sector");

  template <typename Context, typename Config>
  void beginStep(Context&, Config&) const {}

  template <typename Context, typename Config>
    requires requires(Context& ctx, const Config& state) {
      { ctx.hostRead(state.template field<S, A>()) } -> std::convertible_to<double>;
      { ctx.hostRead(state.template field<S, ADot>()) } -> std::convertible_to<double>;
    }
  void evaluateAt(Context& ctx, Config& state, double t) const {
    state.clock.t = t;
    state.clock.a = ctx.hostRead(state.template field<S, A>());
    state.clock.aDot = ctx.hostRead(state.template field<S, ADot>());
  }
};

} // namespace kosmic::core::law
