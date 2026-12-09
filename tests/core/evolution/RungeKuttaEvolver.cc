#include <Kosmic/Configuration/ConfigurationAlgebra.h>
#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Evolution/RungeKuttaEvolver.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/RateLaw.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <typeindex>
#include <vector>

using namespace kosmic::core::configuration;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

// 1. ButcherTableau holds for ClassicRK4, SSPRK3, Heun2;
//    LowStorage2NScheme<CarpenterKennedyRK45> holds.
static_assert(ButcherTableau<ClassicRK4>);
static_assert(ButcherTableau<SSPRK3>);
static_assert(ButcherTableau<Heun2>);
static_assert(LowStorage2NScheme<CarpenterKennedyRK45>);

// VectorSpaceValue holds for double and std::complex<double>.
static_assert(VectorSpaceValue<double>);
static_assert(VectorSpaceValue<std::complex<double>>);

struct TestCountingMemory {
  inline static std::size_t allocations = 0;

  template <typename T>
  using Buffer = HostBuffer<T>;

  template <typename T>
  static Buffer<T> allocate(std::string_view label, std::size_t count) {
    ++allocations;
    return HostMemory::allocate<T>(label, count);
  }
};

template <>
struct kosmic::core::execution::Accessible<kosmic::core::execution::SerialExecution, TestCountingMemory>
    : std::true_type {};

namespace {

using CountingMemory = TestCountingMemory;
static_assert(MemoryPolicy<CountingMemory>);

using CountingBackend = Backend<SerialExecution, CountingMemory, SingleProcess>;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;

using Y = Field<"y", LatticePlacement::SITE, double>;
using Aux = Field<"aux", LatticePlacement::SITE, double>;
using DecaySector = Sector<"decay", FieldSet<Y, Aux>>;
using Config = FieldConfiguration<Lat1D, CountingBackend, DecaySector>;

// Context with NO synchronize member: must compile for pointwise rate laws (both Butcher and 2N).
struct BackendOnlyContext {
  CountingBackend backend_;
  const CountingBackend& backend() const { return backend_; }
};

struct InstrumentedContext {
  CountingBackend backend_;
  std::vector<std::type_index> syncedTypes;
  std::vector<const double*> syncedYDataPtrs;

  const CountingBackend& backend() const { return backend_; }

  template <typename ReadSetT>
  void synchronize(Config& cfg) {
    syncedTypes.emplace_back(typeid(ReadSetT));
    syncedYDataPtrs.push_back(&cfg.field<DecaySector, Y>()(GlobalSite{0}));
  }
};

struct RecordingBackground {
  std::vector<double>* evalTimes = nullptr;
  std::size_t beginStepCalls = 0;

  template <typename Context>
  void beginStep(Context&, Config&) {
    ++beginStepCalls;
  }

  template <typename Context>
  void evaluateAt(Context&, Config& state, double t) {
    if (evalTimes) evalTimes->push_back(t);
    state.clock.t = t;
    state.clock.a = 1.0;
    state.clock.aDot = 0.0;
  }
};

// Linear decay: dy/dt = -coeff * y (Point read).
struct LinearDecayPoint {
  using reads = ReadSet<Reads<DecaySector, Y, Point>>;
  using writes = WriteSet<AccumulatesRate<DecaySector, Y>>;

  double coeff = 1.0;
  std::vector<double>* stageTimes = nullptr;

  template <typename Context>
  void accumulate(Context&, const Config& cfg, Config& rates, double scale) const {
    if (stageTimes) stageTimes->push_back(cfg.clock.t);
    const auto y = cfg.field<DecaySector, Y>();
    const auto r = rates.field<DecaySector, Y>();
    for (std::size_t i = 0; i < cfg.lattice().validSiteCount(); ++i) {
      r(GlobalSite{i}) += scale * (-coeff * y(GlobalSite{i}));
    }
  }
};

// Linear decay with Star<1> read to test synchronization.
struct LinearDecayStar1 {
  using reads = ReadSet<Reads<DecaySector, Y, Star<1>>>;
  using writes = WriteSet<AccumulatesRate<DecaySector, Y>>;

  template <typename Context>
  void accumulate(Context&, const Config& cfg, Config& rates, double scale) const {
    const auto y = cfg.field<DecaySector, Y>();
    const auto r = rates.field<DecaySector, Y>();
    for (std::size_t i = 0; i < cfg.lattice().validSiteCount(); ++i) {
      r(GlobalSite{i}) += scale * (-y(GlobalSite{i}));
    }
  }
};

// 8. Non-vector-space value type rejected by RK evolver apply() constraint.
struct GroupLike {
  double angle = 0.0;
};
using GroupField = Field<"U", LatticePlacement::SITE, GroupLike>;
using GroupSector = Sector<"group", FieldSet<GroupField>>;
using GroupConfig = FieldConfiguration<Lat1D, SerialBackend, GroupSector>;

struct GroupRateLaw {
  using reads = ReadSet<Reads<GroupSector, GroupField, Point>>;
  using writes = WriteSet<AccumulatesRate<GroupSector, GroupField>>;
  template <typename Context>
  void accumulate(Context&, const GroupConfig&, GroupConfig&, double) const {}
};
struct GroupCtx {
  SerialBackend b;
  const SerialBackend& backend() const { return b; }
};

template <typename EvolverT, typename Ctx, typename Cfg>
concept CanApply = requires(EvolverT& e, Ctx& c, Cfg& cfg) { e.apply(c, cfg); };

static_assert(!CanApply<ClassicRK4Evolver<GroupConfig, GroupRateLaw, MinkowskiBackground>, GroupCtx, GroupConfig>);
static_assert(!CanApply<LowStorageRK4Evolver<GroupConfig, GroupRateLaw, MinkowskiBackground>, GroupCtx, GroupConfig>);

// Pointwise rate law compiles with a context that has no synchronize member, for both families.
static_assert(CanApply<ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground>, BackendOnlyContext, Config>);
static_assert(CanApply<LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground>, BackendOnlyContext, Config>);
static_assert(!CanApply<ClassicRK4Evolver<Config, LinearDecayStar1, MinkowskiBackground>, BackendOnlyContext, Config>);
static_assert(!CanApply<LowStorageRK4Evolver<Config, LinearDecayStar1, MinkowskiBackground>, BackendOnlyContext, Config>);

template <typename EvolverT>
double decayErrorAtT1(std::size_t steps) {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {1});
  BackendOnlyContext ctx;
  Config cfg(ctx.backend(), lat, Clock{.t = 0.0, .dt = 1.0 / static_cast<double>(steps)});
  cfg.field<DecaySector, Y>()(GlobalSite{0}) = 1.0;

  EvolverT evolver(LinearDecayPoint{1.0}, MinkowskiBackground{});
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
  }
  return std::fabs(cfg.field<DecaySector, Y>()(GlobalSite{0}) - std::exp(-1.0));
}

bool near(double a, double b, double tol = 1e-12) {
  return std::fabs(a - b) <= tol;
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
  const Geom1D geom(periodicBox<1>(4.0));
  const Lat1D lat(geom, {4});

  // Additive identity T{} + x == x for double and std::complex<double>.
  {
    const double xd = 3.25;
    assert(double{} + xd == xd);
    const std::complex<double> xc{1.5, -2.75};
    assert(std::complex<double>{} + xc == xc);
  }

  // 2. Linear decay dy/dt = -y: error at T = 1 scales as dt^order.
  {
    const auto checkOrder = [](auto tag, double expectedRatio) {
      using EvolverT = decltype(tag);
      const double errCoarse = decayErrorAtT1<EvolverT>(10);
      const double errFine = decayErrorAtT1<EvolverT>(20);
      const double ratio = errCoarse / errFine;
      assert(ratio > 0.90 * expectedRatio && ratio < 1.15 * expectedRatio);
    };
    checkOrder(ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground>(LinearDecayPoint{}, MinkowskiBackground{}), 16.0);
    checkOrder(LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground>(LinearDecayPoint{}, MinkowskiBackground{}), 16.0);
    checkOrder(SSPRK3Evolver<Config, LinearDecayPoint, MinkowskiBackground>(LinearDecayPoint{}, MinkowskiBackground{}), 8.0);
    checkOrder(Heun2Evolver<Config, LinearDecayPoint, MinkowskiBackground>(LinearDecayPoint{}, MinkowskiBackground{}), 4.0);
  }

  // 3. Duplicate write targets (two terms writing one field) give the same result
  //    as one combined term.
  {
    using SplitLaw = LawSum<LinearDecayPoint, LinearDecayPoint>;
    BackendOnlyContext ctx;

    Config cSingle(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.1});
    Config cSplit(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.1});
    for (std::size_t i = 0; i < 4; ++i) {
      cSingle.field<DecaySector, Y>()(GlobalSite{i}) = 1.0 + 0.5 * static_cast<double>(i);
      cSplit.field<DecaySector, Y>()(GlobalSite{i}) = 1.0 + 0.5 * static_cast<double>(i);
    }

    ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> evSingle(
        LinearDecayPoint{1.0}, MinkowskiBackground{});
    ClassicRK4Evolver<Config, SplitLaw, MinkowskiBackground> evSplit(
        SplitLaw{{LinearDecayPoint{0.4}, LinearDecayPoint{0.6}}}, MinkowskiBackground{});

    evSingle.apply(ctx, cSingle);
    evSplit.apply(ctx, cSplit);

    for (std::size_t i = 0; i < 4; ++i) {
      assert(near(cSingle.field<DecaySector, Y>()(GlobalSite{i}),
                  cSplit.field<DecaySector, Y>()(GlobalSite{i}), 1e-14));
    }
  }

  // 4. Non-written fields are shared: unchanged buffers, and no allocation after first step.
  {
    BackendOnlyContext ctx;
    Config cfg(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.05});
    for (std::size_t i = 0; i < 4; ++i) {
      cfg.field<DecaySector, Y>()(GlobalSite{i}) = 1.0;
      cfg.field<DecaySector, Aux>()(GlobalSite{i}) = 42.0 + static_cast<double>(i);
    }
    const double* auxPtrBefore = &cfg.field<DecaySector, Aux>()(GlobalSite{0});

    {
      ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev(LinearDecayPoint{1.0}, MinkowskiBackground{});
      ev.apply(ctx, cfg);
      const std::size_t allocsAfterStep1 = CountingMemory::allocations;
      ev.apply(ctx, cfg);
      ev.apply(ctx, cfg);
      assert(CountingMemory::allocations == allocsAfterStep1);
      assert((&cfg.field<DecaySector, Aux>()(GlobalSite{0}) == auxPtrBefore));
      assert((cfg.field<DecaySector, Aux>()(GlobalSite{2}) == 44.0));
    }

    {
      LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev(LinearDecayPoint{1.0}, MinkowskiBackground{});
      ev.apply(ctx, cfg);
      const std::size_t allocsAfterStep1 = CountingMemory::allocations;
      ev.apply(ctx, cfg);
      ev.apply(ctx, cfg);
      assert(CountingMemory::allocations == allocsAfterStep1);
      assert((&cfg.field<DecaySector, Aux>()(GlobalSite{0}) == auxPtrBefore));
    }
  }

  // 5 & sameLayout: Applying to a configuration with different extents, different spacing,
  //    or shifted domain bounds throws std::logic_error; sameLayout is false.
  {
    BackendOnlyContext ctx;
    Config cfg4(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.05});

    // Different extents
    const Lat1D lat6(geom, {6});
    Config cfg6(ctx.backend(), lat6, Clock{.t = 0.0, .dt = 0.05});
    assert(!lat.sameLayout(lat6));

    // Same extents (4), different spacing (L = 8 vs L = 4)
    const Geom1D geomWide(periodicBox<1>(8.0));
    const Lat1D latWide(geomWide, {4});
    Config cfgWide(ctx.backend(), latWide, Clock{.t = 0.0, .dt = 0.05});
    assert(!lat.sameLayout(latWide));

    // Same extents (4) and spacing (1.0), shifted domain bounds [1, 5) vs [0, 4)
    CoordinateDomain<1> shiftedDom;
    shiftedDom.lower = {1.0};
    shiftedDom.upper = {5.0};
    shiftedDom.periodic = {true};
    const Lat1D latShifted(Geom1D(shiftedDom), {4});
    Config cfgShifted(ctx.backend(), latShifted, Clock{.t = 0.0, .dt = 0.05});
    assert(!lat.sameLayout(latShifted));

    ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> evB(LinearDecayPoint{1.0}, MinkowskiBackground{});
    evB.apply(ctx, cfg4);
    expectThrow<std::logic_error>([&] { evB.apply(ctx, cfg6); });
    expectThrow<std::logic_error>([&] { evB.apply(ctx, cfgWide); });
    expectThrow<std::logic_error>([&] { evB.apply(ctx, cfgShifted); });

    LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev2N(LinearDecayPoint{1.0}, MinkowskiBackground{});
    ev2N.apply(ctx, cfg4);
    expectThrow<std::logic_error>([&] { ev2N.apply(ctx, cfg6); });
    expectThrow<std::logic_error>([&] { ev2N.apply(ctx, cfgWide); });
    expectThrow<std::logic_error>([&] { ev2N.apply(ctx, cfgShifted); });
  }

  // 6. After a step clock.t == t0 + dt exactly; per-stage clock equals t0 + c_i*dt (Butcher) /
  //    t0 + C_i*dt (2N); SSPRK3's non-monotonic stage times (0, 1, 1/2) observed via background.
  {
    const double t0 = 1.25;
    const double dt = 0.2;
    BackendOnlyContext ctx;

    // ClassicRK4
    {
      std::vector<double> times;
      Config cfg(ctx.backend(), lat, Clock{.t = t0, .dt = dt});
      ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev(
          LinearDecayPoint{1.0, &times}, MinkowskiBackground{});
      ev.apply(ctx, cfg);
      assert(cfg.clock.t == t0 + dt);
      assert(times.size() == ClassicRK4::stages);
      for (std::size_t i = 0; i < ClassicRK4::stages; ++i) {
        assert(near(times[i], t0 + ClassicRK4::c[i] * dt));
      }
    }

    // SSPRK3 non-monotonic stage times (0, 1, 1/2) observed through instrumented background
    {
      std::vector<double> bgTimes, lawTimes;
      Config cfg(ctx.backend(), lat, Clock{.t = t0, .dt = dt});
      SSPRK3Evolver<Config, LinearDecayPoint, RecordingBackground> ev(
          LinearDecayPoint{1.0, &lawTimes}, RecordingBackground{&bgTimes});
      ev.apply(ctx, cfg);
      assert(ev.background().beginStepCalls == 1);
      assert(cfg.clock.t == t0 + dt);
      assert(lawTimes.size() == 3);
      assert(bgTimes.size() == 4); // 3 stages + final t0 + dt
      assert(near(bgTimes[0], t0 + 0.0 * dt));
      assert(near(bgTimes[1], t0 + 1.0 * dt));
      assert(near(bgTimes[2], t0 + 0.5 * dt));
      assert(bgTimes[2] < bgTimes[1]); // non-monotonic
      assert(bgTimes[3] == t0 + dt);
      assert(near(lawTimes[0], t0 + 0.0 * dt));
      assert(near(lawTimes[1], t0 + 1.0 * dt));
      assert(near(lawTimes[2], t0 + 0.5 * dt));
    }

    // Low-storage 2N (CarpenterKennedyRK45)
    {
      std::vector<double> times;
      Config cfg(ctx.backend(), lat, Clock{.t = t0, .dt = dt});
      LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev(
          LinearDecayPoint{1.0, &times}, MinkowskiBackground{});
      ev.apply(ctx, cfg);
      assert(cfg.clock.t == t0 + dt);
      assert(times.size() == CarpenterKennedyRK45::C.size());
      for (std::size_t i = 0; i < CarpenterKennedyRK45::C.size(); ++i) {
        assert(near(times[i], t0 + CarpenterKennedyRK45::C[i] * dt));
      }
    }
  }

  // 7. Synchronization: exact ReadSet type, once per stage, on stage state (Butcher)
  //    or on U (2N); none when all reads are Point.
  {
    const std::type_index expectedStar(typeid(ReadSet<Reads<DecaySector, Y, Star<1>>>));

    {
      InstrumentedContext ctx;
      Config cfg(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.1});
      ClassicRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> evB(LinearDecayPoint{}, MinkowskiBackground{});
      evB.apply(ctx, cfg);
      LowStorageRK4Evolver<Config, LinearDecayPoint, MinkowskiBackground> ev2N(LinearDecayPoint{}, MinkowskiBackground{});
      ev2N.apply(ctx, cfg);
      assert(ctx.syncedTypes.empty());
    }

    {
      InstrumentedContext ctx;
      Config cfg(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.1});
      const double* cfgYPtr = &cfg.field<DecaySector, Y>()(GlobalSite{0});
      ClassicRK4Evolver<Config, LinearDecayStar1, MinkowskiBackground> evB(LinearDecayStar1{}, MinkowskiBackground{});
      evB.apply(ctx, cfg);
      assert(ctx.syncedTypes.size() == ClassicRK4::stages);
      for (std::size_t i = 0; i < ClassicRK4::stages; ++i) {
        assert(ctx.syncedTypes[i] == expectedStar);
        assert(ctx.syncedYDataPtrs[i] != cfgYPtr);
      }
    }

    {
      InstrumentedContext ctx;
      Config cfg(ctx.backend(), lat, Clock{.t = 0.0, .dt = 0.1});
      const double* cfgYPtr = &cfg.field<DecaySector, Y>()(GlobalSite{0});
      LowStorageRK4Evolver<Config, LinearDecayStar1, MinkowskiBackground> ev2N(LinearDecayStar1{}, MinkowskiBackground{});
      ev2N.apply(ctx, cfg);
      assert(ctx.syncedTypes.size() == CarpenterKennedyRK45::A.size());
      for (std::size_t i = 0; i < CarpenterKennedyRK45::A.size(); ++i) {
        assert(ctx.syncedTypes[i] == expectedStar);
        assert(ctx.syncedYDataPtrs[i] == cfgYPtr);
      }
    }
  }

  return 0;
}
