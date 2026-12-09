#if __has_include(<Kosmic/Setup/SimulationSetup.h>)
#include <Kosmic/Setup/SimulationSetup.h>
#else
#include <Kosmic/Configuration/SimulationSetup.h>
#endif

#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Simulation/SimulationSpec.h>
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
using namespace kosmic::core::setup;
using namespace kosmic::core::simulation;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::stage;
using namespace kosmic::core::theory;

using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3D = EuclideanGeometry<ST3D>;
using Disc3D = UniformDiscretizer<Geom3D>;
using LocalLat3D = LocalLattice<UniformLattice<Geom3D>>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Chi = Field<"chi", LatticePlacement::SITE, double>;
using SectorA = Sector<"a", FieldSet<Phi>>;
using SectorB = Sector<"b", FieldSet<Chi>>;

using ConfigA = FieldConfiguration<LocalLat3D, SerialBackend, SectorA>;

struct DummyLaw {
  using reads = ReadSet<Reads<SectorA, Phi, Point>>;
  using writes = WriteSet<AccumulatesRate<SectorA, Phi>>;
};

struct DummyEvolver {
  using input = ConfigA;
  using output = ConfigA;
  using law_type = DummyLaw;
  static constexpr unsigned order = 1;
  template <typename Context>
  void apply(Context&, ConfigA&) const {}
};

using Stage0 = StageSpec<ConfigA, DummyEvolver, FixedLattice<ConfigA>, StepLimit, FixedTimestep>;
using Spec = SimulationSpec<std::tuple<Stage0>, std::tuple<>>;

int main() {
  const Geom3D geom(periodicBox<3>(4.0));
  // Request has SectorB, whereas Spec's stage 0 expects ConfigA (SectorA).
  SetupRequest<Disc3D, SerialBackend, SectorB> req{
      .discretizer = Disc3D{},
      .discretization = Discretization<Geom3D, UniformParameters<3>>{geom, UniformParameters<3>{{4, 4, 4}}},
      .processGrid = {1, 1, 1},
      .ghostWidth = std::nullopt,
      .backend = SerialBackend{},
      .clock = Clock{},
      .parameters = std::tuple{NoParameters{}}};

  // Expected compile-fail: request configuration type differs from Spec's stage 0.
  (void)allocate<Spec>(req);
  return 0;
}
