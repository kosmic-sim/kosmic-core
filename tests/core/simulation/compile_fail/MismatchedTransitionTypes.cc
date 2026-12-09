#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Transition.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Stage/LatticeStrategy.h>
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
using Lat1D = UniformLattice<EuclideanGeometry<ST1D>>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Chi = Field<"chi", LatticePlacement::SITE, double>;
using SectorA = Sector<"a", FieldSet<Phi>>;
using SectorB = Sector<"b", FieldSet<Chi>>;

using ConfigA = FieldConfiguration<Lat1D, SerialBackend, SectorA>;
using ConfigB = FieldConfiguration<Lat1D, SerialBackend, SectorB>;

struct DummyLawA {
  using reads = ReadSet<Reads<SectorA, Phi, Point>>;
  using writes = WriteSet<AccumulatesRate<SectorA, Phi>>;
};
struct DummyLawB {
  using reads = ReadSet<Reads<SectorB, Chi, Point>>;
  using writes = WriteSet<AccumulatesRate<SectorB, Chi>>;
};

template <typename Cfg, typename LawT>
struct DummyEvolver {
  using input = Cfg;
  using output = Cfg;
  using law_type = LawT;
  static constexpr unsigned order = 1;
  template <typename Context>
  void apply(Context&, Cfg&) const {}
};

using Stage0 = StageSpec<ConfigA, DummyEvolver<ConfigA, DummyLawA>, FixedLattice<ConfigA>, StepLimit, FixedTimestep>;
using Stage1 = StageSpec<ConfigB, DummyEvolver<ConfigB, DummyLawB>, FixedLattice<ConfigB>, StepLimit, FixedTimestep>;

// Expected compile-fail: PassThrough<ConfigA> outputs ConfigA, not ConfigB.
using BadSpec = SimulationSpec<std::tuple<Stage0, Stage1>, std::tuple<PassThrough<ConfigA>>>;

int main() {
  (void)sizeof(BadSpec);
  return 0;
}
