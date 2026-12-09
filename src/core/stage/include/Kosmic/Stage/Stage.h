#pragma once

#include <Kosmic/Evolution/Evolver.h>
#include <Kosmic/Stage/Constraint.h>
#include <Kosmic/Stage/Logger.h>
#include <Kosmic/Stage/Recorder.h>
#include <Kosmic/Stage/StageLimit.h>
#include <Kosmic/Stage/TimeStepController.h>
#include <Kosmic/Strategy/Strategy.h>
#include <Kosmic/Utils/Math.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

/// A stage: one unit of doable simulation on one fixed configuration type.
///
/// StageSpec     : what to run — owns the strategy instances and their policies.
/// StageExecutor : how to run it — owns execution order and execution state.
///
/// Representation-changing lattice operations are not part of a stage; they
/// are transitions between stages.
namespace kosmic::core::stage {

/// Description of one stage. Holds no execution state (no step counters).
///
/// @tparam EvolverT    evolver on Config (evolution::Evolver)
/// @tparam LatticeT    in-place lattice strategy on Config (default Identity)
/// @tparam LimitT      StageLimit on Config
/// @tparam TimestepT   TimestepController
/// @tparam Constraints constraint types, each with a runtime policy
template <typename Config, typename EvolverT, typename LatticeT, typename LimitT,
          typename TimestepT, typename... Constraints>
struct StageSpec {
  using config_type = Config;

  std::string name;
  EvolverT evolver;
  LatticeT latticeStrategy;
  LimitT limit;
  TimestepT timestep;
  std::tuple<ScheduledConstraint<Constraints>...> constraints;
};

enum class StageOutcome { COMPLETED, ABORTED };

/// Outcome of one stage run.
///  - steps: completed in this run only (clock.step stays cumulative);
///  - lastViolation: last violation in evaluation order, if any.
template <typename ClockT>
struct StageResult {
  StageOutcome outcome = StageOutcome::COMPLETED;
  std::uint64_t steps = 0;
  ClockT finalClock{};
  std::optional<Violation> lastViolation;
};

template <typename Spec>
class StageExecutor;

/// Executes a StageSpec.
///
/// Order, per run:
///   record(initial) ; if limit reached -> recordFinal, COMPLETED (zero steps)
///   loop:
///     1. timestep.update        (sets clock.dt; verified finite and non-zero)
///     2. evolver.apply
///     3. latticeStrategy.apply
///     4. clock.step += 1
///     5. constraints on schedule: synchronize each one's reads immediately
///        before evaluating it; apply its violation action
///     6. ABORT -> recordFinal, ABORTED
///     7. record
///     8. limit reached -> recordFinal, COMPLETED
///
/// recordFinal runs exactly once per run, on completion and on abort.
/// Physics violations never throw; setup/programming errors do.
/// The spec is referenced, not owned: stateful strategies keep their state
/// across runs (e.g. restart continuation).
template <typename Config, typename EvolverT, typename LatticeT, typename LimitT,
          typename TimestepT, typename... Constraints>
class StageExecutor<StageSpec<Config, EvolverT, LatticeT, LimitT, TimestepT, Constraints...>> {
public:
  using Spec = StageSpec<Config, EvolverT, LatticeT, LimitT, TimestepT, Constraints...>;
  using ClockT = std::remove_cvref_t<decltype(std::declval<Config&>().clock)>;
  using Result = StageResult<ClockT>;

  explicit StageExecutor(Spec& spec) : spec_(spec) {}

  template <typename Context, typename RecorderT, typename LoggerT>
    requires evolution::Evolver<EvolverT, Context> &&
             std::same_as<typename EvolverT::input, Config> &&
             strategy::InPlace<LatticeT, Context> &&
             std::same_as<typename LatticeT::input, Config> &&
             StageLimit<LimitT, Config> &&
             TimestepController<TimestepT, Config, Context> &&
             (Constraint<Constraints, Config, Context> && ...) &&
             (requires(Context& ctx, Config& config) {
                ctx.template synchronize<typename Constraints::reads>(config);
              } && ...) &&
             Recorder<RecorderT, Config, Context> &&
             Logger<LoggerT>
  Result run(Context& ctx, Config& config, RecorderT& recorder, LoggerT& logger) {
    validatePolicies<RecorderT, Context>();

    Result result;
    recorder.record(ctx, config);

    if (spec_.limit.reached(config)) {
      recorder.recordFinal(ctx, config);
      result.finalClock = config.clock;
      return result;
    }

    for (;;) {
      spec_.timestep.update(ctx, config);
      if (!utils::math::isFinite(config.clock.dt) || config.clock.dt == 0.0)
        throw std::logic_error("StageExecutor: timestep controller set a non-finite or zero dt");

      spec_.evolver.apply(ctx, config);
      spec_.latticeStrategy.apply(ctx, config);
      ++config.clock.step;
      ++result.steps;

      const bool abort = evaluateConstraints(ctx, config, recorder, logger, result);
      if (abort) {
        recorder.recordFinal(ctx, config);
        result.outcome = StageOutcome::ABORTED;
        result.finalClock = config.clock;
        return result;
      }

      recorder.record(ctx, config);

      if (spec_.limit.reached(config)) {
        recorder.recordFinal(ctx, config);
        result.finalClock = config.clock;
        return result;
      }
    }
  }

private:
  /// Setup-time checks: valid policies; a checkpoint-capable recorder whenever
  /// any policy asks for CHECKPOINT_AND_WARN.
  template <typename RecorderT, typename Context>
  void validatePolicies() const {
    bool needsCheckpoint = false;
    std::apply(
        [&](const auto&... c) {
          ((c.policy.validate(),
            needsCheckpoint = needsCheckpoint ||
                              c.policy.onViolation == ViolationAction::CHECKPOINT_AND_WARN),
           ...);
        },
        spec_.constraints);

    if constexpr (!CheckpointRecorder<RecorderT, Config, Context>) {
      if (needsCheckpoint)
        throw std::invalid_argument(
            "StageExecutor: CHECKPOINT_AND_WARN requires a CheckpointRecorder");
    }
  }

  /// Evaluates scheduled constraints in declaration order. Returns true if any
  /// violation requests ABORT (remaining constraints are still evaluated and
  /// logged, so the run log is complete).
  template <typename Context, typename RecorderT, typename LoggerT>
  bool evaluateConstraints(Context& ctx, Config& config, RecorderT& recorder,
                           LoggerT& logger, Result& result) {
    bool abort = false;
    std::apply(
        [&](auto&... c) {
          (evaluateOne(c, ctx, config, recorder, logger, result, abort), ...);
        },
        spec_.constraints);
    return abort;
  }

  template <typename C, typename Context, typename RecorderT, typename LoggerT>
  void evaluateOne(ScheduledConstraint<C>& scheduled, Context& ctx, Config& config,
                   RecorderT& recorder, LoggerT& logger, Result& result, bool& abort) {
    const ConstraintPolicy& policy = scheduled.policy;
    if (config.clock.step % policy.every != 0) return;

    ctx.template synchronize<typename C::reads>(config);
    const double residual = scheduled.constraint.evaluate(ctx, config);
    if (!isViolation(residual, policy.tolerance)) return;

    const Violation v{C::name, residual, policy.tolerance, config.clock.step, policy.onViolation};
    result.lastViolation = v;
    logger.violation(v);

    switch (policy.onViolation) {
      case ViolationAction::WARN:
        break;
      case ViolationAction::CHECKPOINT_AND_WARN:
        if constexpr (CheckpointRecorder<RecorderT, Config, Context>) {
          recorder.checkpoint(ctx, config);
        }
        break;
      case ViolationAction::ABORT:
        abort = true;
        break;
    }
  }

  Spec& spec_;
};

/// Deduction helper: StageExecutor executor(spec);
template <typename Spec>
StageExecutor(Spec&) -> StageExecutor<Spec>;

} // namespace kosmic::core::stage
