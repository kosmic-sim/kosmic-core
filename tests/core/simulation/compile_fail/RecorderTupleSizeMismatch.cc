#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Simulator.h>
#include <Kosmic/Simulation/Transition.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Stage/LatticeStrategy.h>
#include <Kosmic/Stage/Logger.h>
#include <Kosmic/Stage/Recorder.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Stage/StageLimit.h>
#include <Kosmic/Stage/TimeStepController.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <tuple>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::simulation;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::stage;
using namespace kosmic::core::theory;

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

struct DummyEvolver {
  using input = Config;
  using output = Config;
  using law_type = DummyLaw;
  static constexpr unsigned order = 1;
  template <typename Context>
  void apply(Context&, Config&) const {}
};

struct NoOpContext {
  template <typename ReadSetT>
  void synchronize(Config&) {}
};

int main() {
  using StageBasic = StageSpec<Config, DummyEvolver, FixedLattice<Config>, StepLimit, FixedTimestep>;
  using Spec = SimulationSpec<std::tuple<StageBasic, StageBasic>, std::tuple<PassThrough<Config>>>;

  Spec spec{
      std::tuple{
          StageBasic{"s0", DummyEvolver{}, FixedLattice<Config>{}, StepLimit{1}, FixedTimestep{0.1}, {}},
          StageBasic{"s1", DummyEvolver{}, FixedLattice<Config>{}, StepLimit{2}, FixedTimestep{0.1}, {}}},
      std::tuple{PassThrough<Config>{}}};

  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {2});
  SerialBackend backend;
  Config cfg(backend, lat);

  Simulator sim(spec);
  NoOpContext ctx;
  auto tooFewRecorders = std::tuple{NullRecorder{}}; // size 1 != stageCount 2
  NullLogger log;

  // Expected compile-fail: recorder tuple size != stage count.
  (void)sim.run(ctx, cfg, tooFewRecorders, log);
  return 0;
}
