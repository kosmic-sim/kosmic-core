#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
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
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <typeindex>
#include <vector>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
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

struct CountingEvolver {
  using input = Config;
  using output = Config;
  using law_type = DummyLaw;
  static constexpr unsigned order = 1;

  std::uint64_t calls = 0;

  template <typename Context>
  void apply(Context&, Config& cfg) {
    ++calls;
    cfg.clock.t += cfg.clock.dt;
  }
};

struct TraceContext {
  std::vector<std::string> events;
  std::vector<std::type_index> syncedTypes;

  template <typename ReadSetT>
  void synchronize(Config&) {
    events.push_back("sync");
    syncedTypes.emplace_back(typeid(ReadSetT));
  }
};

struct CountingRecorder {
  std::uint64_t recordCalls = 0;
  std::uint64_t recordFinalCalls = 0;
  std::uint64_t checkpointCalls = 0;

  void record(TraceContext&, const Config&) { ++recordCalls; }
  void recordFinal(TraceContext&, const Config&) { ++recordFinalCalls; }
  void checkpoint(TraceContext&, const Config&) { ++checkpointCalls; }
};

struct NonCheckpointRecorder {
  std::uint64_t recordCalls = 0;
  std::uint64_t recordFinalCalls = 0;

  void record(TraceContext&, const Config&) { ++recordCalls; }
  void recordFinal(TraceContext&, const Config&) { ++recordFinalCalls; }
};

struct TraceConstraint {
  using reads = ReadSet<Reads<TestSector, Phi, Star<1>>>;
  static constexpr std::string_view name = "trace";

  double returnValue = 0.0;
  std::vector<std::uint64_t>* evalSteps = nullptr;
  std::vector<std::string>* events = nullptr;

  double evaluate(TraceContext&, const Config& cfg) const {
    if (events) events->push_back("eval");
    if (evalSteps) evalSteps->push_back(cfg.clock.step);
    return returnValue;
  }
};

struct SecondConstraint {
  using reads = ReadSet<Reads<TestSector, Phi, Point>>;
  static constexpr std::string_view name = "second";

  mutable std::uint64_t evalCount = 0;

  double evaluate(TraceContext&, const Config&) const {
    ++evalCount;
    return 0.0;
  }
};

Config makeConfig() {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {2});
  SerialBackend backend;
  return Config(backend, lat, Clock{.t = 0.0, .dt = 0.0, .a = 1.0, .aDot = 0.0, .step = 0});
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
  // 1. Limit already reached: zero steps, COMPLETED, record and recordFinal each called once.
  {
    auto cfg = makeConfig();
    cfg.clock.step = 5;

    StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep> spec{
        "already_done", CountingEvolver{}, FixedLattice<Config>{}, StepLimit{5}, FixedTimestep{0.1}, {}};
    StageExecutor executor(spec);
    TraceContext ctx;
    CountingRecorder rec;
    NullLogger log;

    const auto res = executor.run(ctx, cfg, rec, log);
    assert(res.steps == 0);
    assert(res.outcome == StageOutcome::COMPLETED);
    assert(spec.evolver.calls == 0);
    assert(rec.recordCalls == 1);
    assert(rec.recordFinalCalls == 1);
  }

  // 2. StepLimit{N}: exactly N steps; record called N+1 times; recordFinal once.
  {
    auto cfg = makeConfig();
    constexpr std::uint64_t N = 7;

    StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep> spec{
        "n_steps", CountingEvolver{}, FixedLattice<Config>{}, StepLimit{N}, FixedTimestep{0.1}, {}};
    StageExecutor executor(spec);
    TraceContext ctx;
    CountingRecorder rec;
    NullLogger log;

    const auto res = executor.run(ctx, cfg, rec, log);
    assert(res.steps == N);
    assert(cfg.clock.step == N);
    assert(res.outcome == StageOutcome::COMPLETED);
    assert(spec.evolver.calls == N);
    assert(rec.recordCalls == N + 1);
    assert(rec.recordFinalCalls == 1);
  }

  // 3. Constraint with every = 3: evaluated at steps 3, 6, 9 only;
  //    synchronize<reads> called immediately before each evaluation (order and type recorded).
  {
    auto cfg = makeConfig();
    std::vector<std::uint64_t> evalSteps;
    TraceContext ctx;

    StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
        "every3",
        CountingEvolver{},
        FixedLattice<Config>{},
        StepLimit{10},
        FixedTimestep{0.1},
        std::tuple{ScheduledConstraint<TraceConstraint>{
            TraceConstraint{0.0, &evalSteps, &ctx.events},
            ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::WARN, .every = 3}}}};

    StageExecutor executor(spec);
    CountingRecorder rec;
    NullLogger log;
    const auto res = executor.run(ctx, cfg, rec, log);
    assert(res.outcome == StageOutcome::COMPLETED);
    assert((evalSteps == std::vector<std::uint64_t>{3, 6, 9}));
    assert((ctx.events == std::vector<std::string>{"sync", "eval", "sync", "eval", "sync", "eval"}));
    assert(ctx.syncedTypes.size() == 3);
    const std::type_index expected(typeid(TraceConstraint::reads));
    for (const auto& ti : ctx.syncedTypes) assert(ti == expected);
  }

  // 4. NaN residual is treated as a violation.
  {
    auto cfg = makeConfig();
    StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
        "nan_violation",
        CountingEvolver{},
        FixedLattice<Config>{},
        StepLimit{5},
        FixedTimestep{0.1},
        std::tuple{ScheduledConstraint<TraceConstraint>{
            TraceConstraint{std::numeric_limits<double>::quiet_NaN(), nullptr, nullptr},
            ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::ABORT, .every = 1}}}};

    StageExecutor executor(spec);
    TraceContext ctx;
    CountingRecorder rec;
    NullLogger log;
    const auto res = executor.run(ctx, cfg, rec, log);
    assert(res.outcome == StageOutcome::ABORTED);
    assert(res.steps == 1);
    assert(res.lastViolation.has_value());
    assert(res.lastViolation->name == "trace");
  }

  // 5. ABORT: outcome ABORTED, recordFinal once, later constraints in that step still evaluated.
  {
    auto cfg = makeConfig();
    StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep,
              TraceConstraint, SecondConstraint>
        spec{"abort_order",
             CountingEvolver{},
             FixedLattice<Config>{},
             StepLimit{5},
             FixedTimestep{0.1},
             std::tuple{
                 ScheduledConstraint<TraceConstraint>{
                     TraceConstraint{10.0, nullptr, nullptr},
                     ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::ABORT, .every = 1}},
                 ScheduledConstraint<SecondConstraint>{
                     SecondConstraint{},
                     ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::WARN, .every = 1}}}};

    StageExecutor executor(spec);
    TraceContext ctx;
    CountingRecorder rec;
    NullLogger log;
    const auto res = executor.run(ctx, cfg, rec, log);
    assert(res.outcome == StageOutcome::ABORTED);
    assert(res.steps == 1);
    assert(rec.recordFinalCalls == 1);
    assert(std::get<1>(spec.constraints).constraint.evalCount == 1);
  }

  // 6. CHECKPOINT_AND_WARN with NullRecorder (and CountingRecorder): checkpoint called;
  //    with a recorder lacking checkpoint(): run() throws std::invalid_argument before any step.
  {
    // With NullRecorder (satisfies CheckpointRecorder)
    {
      auto cfg = makeConfig();
      StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
          "ckpt_null",
          CountingEvolver{},
          FixedLattice<Config>{},
          StepLimit{2},
          FixedTimestep{0.1},
          std::tuple{ScheduledConstraint<TraceConstraint>{
              TraceConstraint{5.0, nullptr, nullptr},
              ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::CHECKPOINT_AND_WARN, .every = 1}}}};
      StageExecutor executor(spec);
      TraceContext ctx;
      NullRecorder rec;
      NullLogger log;
      const auto res = executor.run(ctx, cfg, rec, log);
      assert(res.outcome == StageOutcome::COMPLETED);
      assert(res.steps == 2);
    }

    // With CountingRecorder: verify checkpoint() actually invoked on violation
    {
      auto cfg = makeConfig();
      StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
          "ckpt_count",
          CountingEvolver{},
          FixedLattice<Config>{},
          StepLimit{2},
          FixedTimestep{0.1},
          std::tuple{ScheduledConstraint<TraceConstraint>{
              TraceConstraint{5.0, nullptr, nullptr},
              ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::CHECKPOINT_AND_WARN, .every = 1}}}};
      StageExecutor executor(spec);
      TraceContext ctx;
      CountingRecorder rec;
      NullLogger log;
      const auto res = executor.run(ctx, cfg, rec, log);
      assert(res.outcome == StageOutcome::COMPLETED);
      assert(rec.checkpointCalls == 2);
    }

    // With NonCheckpointRecorder: throws std::invalid_argument before any step
    {
      auto cfg = makeConfig();
      StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
          "ckpt_missing",
          CountingEvolver{},
          FixedLattice<Config>{},
          StepLimit{2},
          FixedTimestep{0.1},
          std::tuple{ScheduledConstraint<TraceConstraint>{
              TraceConstraint{5.0, nullptr, nullptr},
              ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::CHECKPOINT_AND_WARN, .every = 1}}}};
      StageExecutor executor(spec);
      TraceContext ctx;
      NonCheckpointRecorder rec;
      NullLogger log;
      expectThrow<std::invalid_argument>([&] { (void)executor.run(ctx, cfg, rec, log); });
      assert(spec.evolver.calls == 0);
      assert(rec.recordCalls == 0);
    }
  }

  // 7. Invalid policy (negative tolerance, every == 0): run() throws before any step.
  {
    auto cfg = makeConfig();
    TraceContext ctx;
    CountingRecorder rec;
    NullLogger log;

    {
      StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
          "neg_tol",
          CountingEvolver{},
          FixedLattice<Config>{},
          StepLimit{3},
          FixedTimestep{0.1},
          std::tuple{ScheduledConstraint<TraceConstraint>{
              TraceConstraint{},
              ConstraintPolicy{.tolerance = -1e-6, .onViolation = ViolationAction::WARN, .every = 1}}}};
      StageExecutor executor(spec);
      expectThrow<std::invalid_argument>([&] { (void)executor.run(ctx, cfg, rec, log); });
      assert(spec.evolver.calls == 0);
    }

    {
      StageSpec<Config, CountingEvolver, FixedLattice<Config>, StepLimit, FixedTimestep, TraceConstraint> spec{
          "zero_every",
          CountingEvolver{},
          FixedLattice<Config>{},
          StepLimit{3},
          FixedTimestep{0.1},
          std::tuple{ScheduledConstraint<TraceConstraint>{
              TraceConstraint{},
              ConstraintPolicy{.tolerance = 1.0, .onViolation = ViolationAction::WARN, .every = 0}}}};
      StageExecutor executor(spec);
      expectThrow<std::invalid_argument>([&] { (void)executor.run(ctx, cfg, rec, log); });
      assert(spec.evolver.calls == 0);
    }
  }

  return 0;
}
