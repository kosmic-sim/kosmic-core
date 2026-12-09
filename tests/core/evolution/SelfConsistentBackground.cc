#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/RungeKuttaEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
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
#include <cstddef>
#include <vector>

using namespace kosmic::core::configuration;
using namespace kosmic::core::context;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

namespace {

using GlobalHomogeneous = Index<IndexSpace::GLOBAL, LatticePlacement::HOMOGENEOUS>;
using LocalHomogeneous = Index<IndexSpace::LOCAL, LatticePlacement::HOMOGENEOUS>;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;
using Local1D = LocalLattice<Lat1D>;

using ScaleFactor = Field<"a", LatticePlacement::HOMOGENEOUS, double>;
using ScaleFactorDot = Field<"aDot", LatticePlacement::HOMOGENEOUS, double>;

struct RadiationParams {
  // Radiation domination: rho(a) = rho0 / a^4 => (aDot/a)^2 = H0^2 / a^4
  // => aDot = H0 / a, aDDot = -H0^2 / a^3, exact a(t) = sqrt(a0^2 + 2 * H0 * t).
  double H0 = 1.0;
};

using BgSector = Sector<"bg", FieldSet<ScaleFactor, ScaleFactorDot>, ConjugateSet<>, RadiationParams>;
using LocalConfig = FieldConfiguration<Local1D, SerialBackend, BgSector>;
using GlobalConfig = FieldConfiguration<Lat1D, SerialBackend, BgSector>;

using SelfConsistentBg = SelfConsistentBackground<BgSector, ScaleFactor, ScaleFactorDot>;

// Context without hostRead: SelfConsistentBackground fails BackgroundLaw concept.
struct ContextWithoutHostRead {
  SerialBackend b;
  const SerialBackend& backend() const { return b; }
};
static_assert(!BackgroundLaw<SelfConsistentBg, LocalConfig, ContextWithoutHostRead>);
static_assert(BackgroundLaw<SelfConsistentBg, LocalConfig, SerialContext<1>>);

// Friedmann-like radiation-domination rate law:
//   da/dt    = aDot
//   daDot/dt = -H0^2 / a^3
template <typename ConfigT>
struct RadiationFriedmannLaw {
  using reads = ReadSet<Reads<BgSector, ScaleFactor, Point>,
                        Reads<BgSector, ScaleFactorDot, Point>>;
  using writes = WriteSet<AccumulatesRate<BgSector, ScaleFactor>,
                          AccumulatesRate<BgSector, ScaleFactorDot>>;

  std::vector<std::pair<double, double>>* observedClockVsField = nullptr;

  template <typename Context>
  void accumulate(Context&, const ConfigT& cfg, ConfigT& rates, double scale) const {
    using Idx = IndexOf<typename ConfigT::lattice_type, LatticePlacement::HOMOGENEOUS>;
    const double a = cfg.template field<BgSector, ScaleFactor>()(Idx{0});
    const double aDot = cfg.template field<BgSector, ScaleFactorDot>()(Idx{0});
    if (observedClockVsField) {
      observedClockVsField->emplace_back(cfg.clock.a, a);
    }
    const double H0 = cfg.template sector<BgSector>().parameters.H0;
    rates.template field<BgSector, ScaleFactor>()(Idx{0}) += scale * aDot;
    rates.template field<BgSector, ScaleFactorDot>()(Idx{0}) += scale * (-(H0 * H0) / (a * a * a));
  }
};

template <typename EvolverT>
double radiationErrorAtT(double T, std::size_t steps) {
  const Geom1D geom(periodicBox<1>(4.0));
  const Lat1D global(geom, {4});
  SerialContext<1> ctx(SerialBackend{});

  GlobalConfig cfg(ctx.backend(), global, Clock{.t = 0.0, .dt = T / static_cast<double>(steps)});
  cfg.sector<BgSector>().parameters.H0 = 1.0;
  cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0}) = 1.0;
  cfg.field<BgSector, ScaleFactorDot>()(GlobalHomogeneous{0}) = 1.0;

  EvolverT ev(RadiationFriedmannLaw<GlobalConfig>{}, SelfConsistentBg{});
  for (std::size_t n = 0; n < steps; ++n) {
    ev.apply(ctx, cfg);
  }
  const double aExact = std::sqrt(1.0 + 2.0 * T);
  const double aNum = cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0});
  return std::fabs(aNum - aExact);
}

} // namespace

int main() {
  const Geom1D geom(periodicBox<1>(8.0));
  const Lat1D global(geom, {8});

  // 1. Replica consistency: after an RK step with a Friedmann-like rate term,
  //    the homogeneous value is bit-identical on every simulated rank.
  {
    const Decomposition<Lat1D> decomp(global, {4}, {1});
    std::vector<double> aValues;
    std::vector<double> aDotValues;

    for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
      SerialContext<1> ctx(SerialBackend{});
      const auto local = decomp.local(r);
      LocalConfig cfg(ctx.backend(), local, Clock{.t = 0.0, .dt = 0.05});
      cfg.sector<BgSector>().parameters.H0 = 1.25;
      cfg.field<BgSector, ScaleFactor>()(LocalHomogeneous{0}) = 1.0;
      cfg.field<BgSector, ScaleFactorDot>()(LocalHomogeneous{0}) = 1.25;

      ClassicRK4Evolver<LocalConfig, RadiationFriedmannLaw<LocalConfig>, SelfConsistentBg> ev(
          RadiationFriedmannLaw<LocalConfig>{}, SelfConsistentBg{});
      ev.apply(ctx, cfg);

      aValues.push_back(cfg.field<BgSector, ScaleFactor>()(LocalHomogeneous{0}));
      aDotValues.push_back(cfg.field<BgSector, ScaleFactorDot>()(LocalHomogeneous{0}));
    }

    for (std::size_t r = 1; r < decomp.rankCount(); ++r) {
      assert(aValues[r] == aValues[0]);
      assert(aDotValues[r] == aDotValues[0]);
    }
  }

  // 2. Stage-state binding: with SelfConsistentBackground, an instrumented rate law
  //    observes at stage i the clock a equal to stage i's ScaleFactor value (Butcher and 2N).
  {
    SerialContext<1> ctx(SerialBackend{});

    // Butcher (ClassicRK4)
    {
      std::vector<std::pair<double, double>> obs;
      GlobalConfig cfg(ctx.backend(), global, Clock{.t = 0.0, .dt = 0.1});
      cfg.sector<BgSector>().parameters.H0 = 1.0;
      cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0}) = 1.0;
      cfg.field<BgSector, ScaleFactorDot>()(GlobalHomogeneous{0}) = 1.0;

      ClassicRK4Evolver<GlobalConfig, RadiationFriedmannLaw<GlobalConfig>, SelfConsistentBg> ev(
          RadiationFriedmannLaw<GlobalConfig>{&obs}, SelfConsistentBg{});
      ev.apply(ctx, cfg);

      assert(obs.size() == ClassicRK4::stages);
      for (const auto& [clockA, fieldA] : obs) {
        assert(clockA == fieldA);
      }
      // Verify later stages actually changed a (not all equal to 1.0)
      assert(obs[1].second != obs[0].second);
      assert((cfg.clock.a == cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0})));
    }

    // Low-storage 2N (CarpenterKennedyRK45)
    {
      std::vector<std::pair<double, double>> obs;
      GlobalConfig cfg(ctx.backend(), global, Clock{.t = 0.0, .dt = 0.1});
      cfg.sector<BgSector>().parameters.H0 = 1.0;
      cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0}) = 1.0;
      cfg.field<BgSector, ScaleFactorDot>()(GlobalHomogeneous{0}) = 1.0;

      LowStorageRK4Evolver<GlobalConfig, RadiationFriedmannLaw<GlobalConfig>, SelfConsistentBg> ev(
          RadiationFriedmannLaw<GlobalConfig>{&obs}, SelfConsistentBg{});
      ev.apply(ctx, cfg);

      assert(obs.size() == CarpenterKennedyRK45::A.size());
      for (const auto& [clockA, fieldA] : obs) {
        assert(clockA == fieldA);
      }
      assert(obs[1].second != obs[0].second);
      assert((cfg.clock.a == cfg.field<BgSector, ScaleFactor>()(GlobalHomogeneous{0})));
    }
  }

  // 3. Self-consistent vs analytic (radiation domination a(t) = sqrt(1 + 2*H0*t)):
  //    RK reproduces a(t) with the scheme's order.
  {
    const double T = 1.0;
    const auto checkOrder = [&](auto tag, double expectedRatio) {
      using EvolverT = decltype(tag);
      const double errCoarse = radiationErrorAtT<EvolverT>(T, 20);
      const double errFine = radiationErrorAtT<EvolverT>(T, 40);
      const double ratio = errCoarse / errFine;
      assert(ratio > 0.85 * expectedRatio && ratio < 1.20 * expectedRatio);
    };
    using Law = RadiationFriedmannLaw<GlobalConfig>;
    checkOrder(ClassicRK4Evolver<GlobalConfig, Law, SelfConsistentBg>(Law{}, SelfConsistentBg{}), 16.0);
    checkOrder(LowStorageRK4Evolver<GlobalConfig, Law, SelfConsistentBg>(Law{}, SelfConsistentBg{}), 16.0);
    checkOrder(SSPRK3Evolver<GlobalConfig, Law, SelfConsistentBg>(Law{}, SelfConsistentBg{}), 8.0);
    checkOrder(Heun2Evolver<GlobalConfig, Law, SelfConsistentBg>(Law{}, SelfConsistentBg{}), 4.0);
  }

  return 0;
}
