#pragma once

#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Transition.h>
#include <Kosmic/Stage/Logger.h>
#include <Kosmic/Stage/Stage.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

/// Executes a SimulationSpec.
///
///  - Setup (discretization, decomposition, allocation, initialization) is
///    outside the Simulator: it receives the starting configuration.
///  - Each stage runs through a StageExecutor; between stages the transition
///    maps the configuration to the next stage's type.
///  - An ABORTED stage ends the simulation; no further transition runs.
///  - Recorders are per stage (typed by configuration); one shared logger.
///  - resumeFrom<K> starts at stage K with a loaded configuration; stages
///    before K are reported as not executed.
///  - The spec is referenced, not owned; the Simulator owns only execution
///    state.
namespace kosmic::core::simulation {

enum class SimulationOutcome { COMPLETED, ABORTED };

template <typename Spec>
struct SimulationResult;

/// Outcome of one simulation run.
///  - stages: result of every executed stage; empty for stages not reached
///    (or skipped by resume);
///  - firstStage / lastStage: indices of the first and last executed stage;
///  - finalConfiguration: configuration of the last executed stage, held at
///    alternative index lastStage (handle copy: shares field data).
template <typename... Stages, typename... Transitions>
struct SimulationResult<SimulationSpec<std::tuple<Stages...>, std::tuple<Transitions...>>> {
  SimulationOutcome outcome = SimulationOutcome::COMPLETED;
  std::size_t firstStage = 0;
  std::size_t lastStage = 0;
  std::tuple<std::optional<typename stage::StageExecutor<Stages>::Result>...> stages;
  std::optional<std::variant<typename Stages::config_type...>> finalConfiguration;
};

template <typename Spec>
class Simulator;

template <typename... Stages, typename... Transitions>
class Simulator<SimulationSpec<std::tuple<Stages...>, std::tuple<Transitions...>>> {
public:
  using Spec = SimulationSpec<std::tuple<Stages...>, std::tuple<Transitions...>>;
  using Result = SimulationResult<Spec>;
  static constexpr std::size_t stageCount = Spec::stageCount;

  explicit Simulator(Spec& spec) : spec_(spec) {}

  /// Runs the whole chain from stage 0.
  ///
  /// @param recorders  tuple with exactly one recorder per stage, in order
  template <typename Context, typename RecorderTuple, typename LoggerT>
    requires stage::Logger<LoggerT>
  Result run(Context& ctx, typename Spec::template config_type<0> initial,
             RecorderTuple& recorders, LoggerT& logger) {
    return resumeFrom<0>(ctx, std::move(initial), recorders, logger);
  }

  /// Runs the chain starting at stage K with a (loaded) configuration.
  template <std::size_t K, typename Context, typename RecorderTuple, typename LoggerT>
    requires stage::Logger<LoggerT>
  Result resumeFrom(Context& ctx, typename Spec::template config_type<K> config,
                    RecorderTuple& recorders, LoggerT& logger) {
    static_assert(K < stageCount, "Simulator: resume stage index out of range");
    static_assert(std::tuple_size_v<RecorderTuple> == stageCount,
                  "Simulator: exactly one recorder per stage is required");

    Result result;
    result.firstStage = K;
    runFrom<K>(ctx, std::move(config), recorders, logger, result);
    return result;
  }

private:
  template <std::size_t I, typename Context, typename RecorderTuple, typename LoggerT>
  void runFrom(Context& ctx, typename Spec::template config_type<I> config,
               RecorderTuple& recorders, LoggerT& logger, Result& result) {
    auto& stageSpec = std::get<I>(spec_.stages);
    logger.log(stage::LogLevel::INFO, std::string("stage start: ") + stageSpec.name);

    stage::StageExecutor executor(stageSpec);
    auto stageResult = executor.run(ctx, config, std::get<I>(recorders), logger);

    const bool aborted = stageResult.outcome == stage::StageOutcome::ABORTED;
    logger.log(aborted ? stage::LogLevel::ERROR : stage::LogLevel::INFO,
               std::string(aborted ? "stage aborted: " : "stage completed: ") + stageSpec.name);

    std::get<I>(result.stages) = std::move(stageResult);
    result.lastStage = I;

    if (aborted) {
      finish<I>(std::move(config), SimulationOutcome::ABORTED, result);
      return;
    }

    if constexpr (I + 1 == stageCount) {
      finish<I>(std::move(config), SimulationOutcome::COMPLETED, result);
    } else {
      using TransitionT = std::tuple_element_t<I, std::tuple<Transitions...>>;
      static_assert(Transition<TransitionT, Context>,
                    "Simulator: transition is not a Mapping in this context");

      auto& transition = std::get<I>(spec_.transitions);
      auto next = transition.apply(ctx, config);
      verifyContinuity(config.clock, next.clock);
      logger.log(stage::LogLevel::INFO, std::string("transition after stage: ") + stageSpec.name);

      runFrom<I + 1>(ctx, std::move(next), recorders, logger, result);
    }
  }

  template <std::size_t I, typename ConfigT>
  static void finish(ConfigT config, SimulationOutcome outcome, Result& result) {
    result.outcome = outcome;
    result.finalConfiguration.emplace(std::in_place_index<I>, std::move(config));
  }

  /// A transition must carry t and step unchanged. Exact comparison: the
  /// values are required to be copied, not recomputed.
  template <typename ClockA, typename ClockB>
  static void verifyContinuity(const ClockA& before, const ClockB& after) {
    if (after.t != before.t || after.step != before.step)
      throw std::logic_error("Simulator: transition did not carry clock.t and clock.step");
  }

  Spec& spec_;
};

/// Deduction helper: Simulator simulator(spec);
template <typename Spec>
Simulator(Spec&) -> Simulator<Spec>;

} // namespace kosmic::core::simulation
