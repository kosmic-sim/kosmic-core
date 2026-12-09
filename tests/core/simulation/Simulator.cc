#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Simulator.h>
#include <Kosmic/Simulation/Transition.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Stage/Constraint.h>
#include <Kosmic/Stage/LatticeStrategy.h>
#include <Kosmic/Stage/Logger.h>
#include <Kosmic/Stage/Recorder.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Stage/StageLimit.h>
#include <Kosmic/Stage/TimeStepController.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <tuple>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::simulation;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::stage;
using namespace kosmic::core::theory;

namespace {

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using TestSector = Sector<"test", FieldSet<Phi>>;
using Config = FieldConfiguration<Lat1D, SerialBackend, TestSector>;

struct DummyLaw {
  using reads = ReadSet<Reads<TestSector, Phi, Point>>;
  using writes = WriteSet<AccumulatesRate<TestSector, Phi>>;
};

struct StepEvolver {
  using input = Config;
  using output = Config;
  using law_type = DummyLaw;
  static constexpr unsigned order = 1;

  template <typename Context>
  void apply(Context&, Config& cfg) const {
    cfg.clock.t += cfg.clock.dt;
  }
};

struct AlwaysAbortConstraint {
  using reads = ReadSet<Reads<TestSector, Phi, Point>>;
  static constexpr std::string_view name = "always_abort";

  template <typename Context>
  double evaluate(Context&, const Config&) const {
    return 10.0;
  }
};

struct SpyTransition {
  using input = Config;
  using output = Config;

  std::uint64_t calls = 0;

  template <typename Context>
  output apply(Context&, const input& cfg) {
    ++calls;
    return cfg;
  }
};

struct BadTimeTransition {
  using input = Config;
  using output = Config;

  template <typename Context>
  output apply(Context&, const input& cfg) const {
    Config out = cfg;
    out.clock.t += 1.0;
    return out;
  }
};

struct BadStepTransition {
  using input = Config;
  using output = Config;

  template <typename Context>
  output apply(Context&, const input& cfg) const {
    Config out = cfg;
    out.clock.step += 1;
    return out;
  }
};

struct NoOpContext {
  template <typename ReadSetT>
  void synchronize(Config&) {}
};

Config makeConfig(Clock clk = Clock{.t = 0.0, .dt = 0.0, .a = 1.0, .aDot = 0.0, .step = 0}) {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {2});
  SerialBackend backend;
  return Config(backend, lat, clk);
}

template <typename Exc, typename Fn>
void expectThrow(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

} // namespace

int main() {
  using StageBasic = StageSpec<Config, StepEvolver, FixedLattice<Config>, StepLimit, FixedTimestep>;

  // 2. Two stages, PassThrough, StepLimit{5} then StepLimit{10}:
  //    5 + 5 steps; clock.step == 10; COMPLETED; finalConfiguration holds alternative index 1.
  {
    using Spec = SimulationSpec<std::tuple<StageBasic, StageBasic>,
                                std::tuple<PassThrough<Config>>>;
    Spec spec{
        std::tuple{
            StageBasic{"stage0", StepEvolver{}, FixedLattice<Config>{}, StepLimit{5}, FixedTimestep{0.1}, {}},
            StageBasic{"stage1", StepEvolver{}, FixedLattice<Config>{}, StepLimit{10}, FixedTimestep{0.1}, {}}},
        std::tuple{PassThrough<Config>{}}};

    Simulator sim(spec);
    NoOpContext ctx;
    auto recorders = std::tuple{NullRecorder{}, NullRecorder{}};
    NullLogger log;

    const auto res = sim.run(ctx, makeConfig(), recorders, log);
    assert(res.outcome == SimulationOutcome::COMPLETED);
    assert(res.firstStage == 0);
    assert(res.lastStage == 1);
    assert(std::get<0>(res.stages).has_value());
    assert(std::get<1>(res.stages).has_value());
    assert(std::get<0>(res.stages)->steps == 5);
    assert(std::get<1>(res.stages)->steps == 5);
    assert(std::get<1>(res.stages)->finalClock.step == 10);
    assert(res.finalConfiguration.has_value());
    assert(res.finalConfiguration->index() == 1);
    assert(std::get<1>(*res.finalConfiguration).clock.step == 10);
  }

  // 3. Stage 0 aborts: stage 1 result empty, transition never called, ABORTED,
  //    finalConfiguration alternative index 0.
  {
    using StageAbort = StageSpec<Config, StepEvolver, FixedLattice<Config>, StepLimit,
                                 FixedTimestep, AlwaysAbortConstraint>;
    using Spec = SimulationSpec<std::tuple<StageAbort, StageBasic>,
                                std::tuple<SpyTransition>>;

    Spec spec{
        std::tuple{
            StageAbort{"stage0_abort", StepEvolver{}, FixedLattice<Config>{}, StepLimit{5},
                       FixedTimestep{0.1},
                       std::tuple{ScheduledConstraint<AlwaysAbortConstraint>{
                           AlwaysAbortConstraint{},
                           ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::ABORT, .every = 1}}}},
            StageBasic{"stage1", StepEvolver{}, FixedLattice<Config>{}, StepLimit{10}, FixedTimestep{0.1}, {}}},
        std::tuple{SpyTransition{}}};

    Simulator sim(spec);
    NoOpContext ctx;
    auto recorders = std::tuple{NullRecorder{}, NullRecorder{}};
    NullLogger log;

    const auto res = sim.run(ctx, makeConfig(), recorders, log);
    assert(res.outcome == SimulationOutcome::ABORTED);
    assert(std::get<0>(res.stages).has_value());
    assert(!std::get<1>(res.stages).has_value());
    assert(std::get<0>(spec.transitions).calls == 0);
    assert(res.finalConfiguration.has_value());
    assert(res.finalConfiguration->index() == 0);
  }

  // 4. A transition altering clock.t or clock.step: run() throws std::logic_error.
  {
    using SpecBadT = SimulationSpec<std::tuple<StageBasic, StageBasic>,
                                    std::tuple<BadTimeTransition>>;
    SpecBadT specT{
        std::tuple{
            StageBasic{"s0", StepEvolver{}, FixedLattice<Config>{}, StepLimit{2}, FixedTimestep{0.1}, {}},
            StageBasic{"s1", StepEvolver{}, FixedLattice<Config>{}, StepLimit{4}, FixedTimestep{0.1}, {}}},
        std::tuple{BadTimeTransition{}}};

    Simulator simT(specT);
    NoOpContext ctx;
    auto recorders = std::tuple{NullRecorder{}, NullRecorder{}};
    NullLogger log;
    expectThrow<std::logic_error>([&] { (void)simT.run(ctx, makeConfig(), recorders, log); });

    using SpecBadStep = SimulationSpec<std::tuple<StageBasic, StageBasic>,
                                       std::tuple<BadStepTransition>>;
    SpecBadStep specS{
        std::tuple{
            StageBasic{"s0", StepEvolver{}, FixedLattice<Config>{}, StepLimit{2}, FixedTimestep{0.1}, {}},
            StageBasic{"s1", StepEvolver{}, FixedLattice<Config>{}, StepLimit{4}, FixedTimestep{0.1}, {}}},
        std::tuple{BadStepTransition{}}};

    Simulator simS(specS);
    expectThrow<std::logic_error>([&] { (void)simS.run(ctx, makeConfig(), recorders, log); });
  }

  // 5. resumeFrom<1>: stage 0 result empty, firstStage == 1, stage 1 runs from the given clock.
  {
    using Spec = SimulationSpec<std::tuple<StageBasic, StageBasic>,
                                std::tuple<PassThrough<Config>>>;
    Spec spec{
        std::tuple{
            StageBasic{"stage0", StepEvolver{}, FixedLattice<Config>{}, StepLimit{5}, FixedTimestep{0.1}, {}},
            StageBasic{"stage1", StepEvolver{}, FixedLattice<Config>{}, StepLimit{10}, FixedTimestep{0.25}, {}}},
        std::tuple{PassThrough<Config>{}}};

    Simulator sim(spec);
    NoOpContext ctx;
    auto recorders = std::tuple{NullRecorder{}, NullRecorder{}};
    NullLogger log;

    auto resumedCfg = makeConfig(Clock{.t = 3.0, .dt = 0.0, .a = 2.0, .aDot = 0.5, .step = 6});
    const auto res = sim.resumeFrom<1>(ctx, resumedCfg, recorders, log);
    assert(res.outcome == SimulationOutcome::COMPLETED);
    assert(res.firstStage == 1);
    assert(res.lastStage == 1);
    assert(!std::get<0>(res.stages).has_value());
    assert(std::get<1>(res.stages).has_value());
    assert(std::get<1>(res.stages)->steps == 4);
    assert(std::get<1>(res.stages)->finalClock.step == 10);
    assert(std::get<1>(res.stages)->finalClock.t == 4.0);
  }

  return 0;
}
