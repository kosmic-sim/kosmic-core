#if __has_include(<Kosmic/Setup/Initializer.h>)
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Setup/SimulationSetup.h>
#else
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Configuration/SimulationSetup.h>
#endif

#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Stage/Constraint.h>
#include <Kosmic/Stage/LatticeStrategy.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Stage/StageLimit.h>
#include <Kosmic/Stage/TimeStepController.h>
#include <Kosmic/Strategy/Sequence.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cassert>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <tuple>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::setup;
using namespace kosmic::core::simulation;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::stage;
using namespace kosmic::core::strategy;
using namespace kosmic::core::theory;

namespace {

using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3D = EuclideanGeometry<ST3D>;
using Disc3D = UniformDiscretizer<Geom3D>;
using GlobalLat3D = UniformLattice<Geom3D>;
using LocalLat3D = LocalLattice<GlobalLat3D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
struct ScalarParams {
  double mass = 0.0;
  double lambda = 0.0;
};
using ScalarSector = Sector<"scalar", FieldSet<Phi>, ConjugateSet<>, ScalarParams>;
using Config = FieldConfiguration<LocalLat3D, SerialBackend, ScalarSector>;

struct Star1Law {
  using reads = ReadSet<Reads<ScalarSector, Phi, Star<1>>>;
  using writes = WriteSet<AccumulatesRate<ScalarSector, Phi>>;
};

struct DummyEvolver {
  using input = Config;
  using output = Config;
  using law_type = Star1Law;
  static constexpr unsigned order = 1;

  template <typename Context>
  void apply(Context&, Config&) const {}
};

struct PointConstraint {
  using reads = ReadSet<Reads<ScalarSector, Phi, Point>>;
  static constexpr std::string_view name = "point_c";
  template <typename Context>
  double evaluate(Context&, const Config&) const {
    return 0.0;
  }
};

struct Star2Constraint {
  using reads = ReadSet<Reads<ScalarSector, Phi, Star<2>>>;
  static constexpr std::string_view name = "star2_c";
  template <typename Context>
  double evaluate(Context&, const Config&) const {
    return 0.0;
  }
};

using StageStar1Point = StageSpec<Config, DummyEvolver, FixedLattice<Config>,
                                  StepLimit, FixedTimestep, PointConstraint>;
using SpecStar1Point = SimulationSpec<std::tuple<StageStar1Point>, std::tuple<>>;

using StageStar1Star2 = StageSpec<Config, DummyEvolver, FixedLattice<Config>,
                                  StepLimit, FixedTimestep, Star2Constraint>;
using SpecStar1Star2 = SimulationSpec<std::tuple<StageStar1Star2>, std::tuple<>>;

// 1. requiredGhostWidth == 1 for a Star<1> law with Point constraints; == 2 with a Star<2> constraint.
static_assert(requiredGhostWidth<SpecStar1Point> == 1);
static_assert(requiredGhostWidth<SpecStar1Star2> == 2);

struct ConstantFieldInit {
  using input = Config;
  using output = Config;
  double value = 3.25;

  template <typename Context>
  void apply(Context&, Config& cfg) const {
    const auto phi = cfg.field<ScalarSector, Phi>();
    const SerialBackend b;
    forEachOwnedElement<LatticePlacement::SITE>(b, cfg.lattice(), [phi, v = value](LocalSite s) { phi(s) = v; });
  }
};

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

SetupRequest<Disc3D, SerialBackend, ScalarSector> makeRequest() {
  const Geom3D geom(periodicBox<3>(8.0));
  SetupRequest<Disc3D, SerialBackend, ScalarSector> req{
      .discretizer = Disc3D{},
      .discretization = Discretization<Geom3D, UniformParameters<3>>{geom, UniformParameters<3>{{8, 8, 8}}},
      .processGrid = {1, 1, 1},
      .ghostWidth = std::nullopt,
      .backend = SerialBackend{},
      .clock = Clock{.t = 99.0, .dt = 0.1, .a = 9.0, .aDot = 9.0, .step = 42},
      .parameters = std::tuple{ScalarParams{.mass = 1.5, .lambda = 0.25}}};
  return req;
}

} // namespace

int main() {
  // 2. Requested ghost width narrower than required: allocate throws std::invalid_argument.
  {
    auto req = makeRequest();
    req.ghostWidth = std::array<std::size_t, 3>{1, 1, 1}; // SpecStar1Star2 requires 2
    expectThrow<std::invalid_argument>([&] { (void)allocate<SpecStar1Star2>(req); });
  }

  // 3 & 5. Serial (SingleProcess, grid (1,1,1)): rank 0, owned extents equal global extents,
  //        every face PERIODIC_SELF on a periodic box; sector parameters applied.
  {
    auto req = makeRequest();
    const auto res = allocate<SpecStar1Point>(req);

    assert(res.rank == 0);
    assert(res.localLattice.ownedExtents() == res.globalLattice.extents());
    for (std::size_t a = 0; a < 3; ++a) {
      assert(res.decomposition.faceKind(0, a, Side::LOWER) == FaceKind::PERIODIC_SELF);
      assert(res.decomposition.faceKind(0, a, Side::UPPER) == FaceKind::PERIODIC_SELF);
    }

    // 5. Sector parameters appear in config.sector<S>().parameters after allocate.
    assert(res.configuration.sector<ScalarSector>().parameters.mass == 1.5);
    assert(res.configuration.sector<ScalarSector>().parameters.lambda == 0.25);
  }

  // 4. Process grid with rankCount != dist.size(): throws.
  {
    auto req = makeRequest();
    req.processGrid = {2, 1, 1}; // rankCount == 2 != SingleProcess::size() == 1
    expectThrow<std::invalid_argument>([&] { (void)allocate<SpecStar1Point>(req); });
  }

  // 6. initialize with Sequence<InitialClock<Config>, ...>: t, a, aDot set, step == 0.
  {
    auto req = makeRequest();
    Sequence<InitialClock<Config>, ConstantFieldInit> init(
        InitialClock<Config>{.t = 1.25, .a = 2.5, .aDot = 0.75},
        ConstantFieldInit{.value = 7.5});
    NullContext ctx;

    const auto res = initialize<SpecStar1Point>(req, init, ctx);
    assert(res.configuration.clock.t == 1.25);
    assert(res.configuration.clock.a == 2.5);
    assert(res.configuration.clock.aDot == 0.75);
    assert(res.configuration.clock.step == 0);

    const auto& phi = res.configuration.field<ScalarSector, Phi>();
    const SerialBackend b;
    forEachOwnedElement<LatticePlacement::SITE>(b, res.localLattice,
                                                [&](LocalSite s) { assert(phi(s) == 7.5); });
  }

  return 0;
}
