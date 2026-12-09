#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Evolution/Evolver.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/SeparableHamiltonianLaw.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <typeindex>
#include <vector>

using namespace kosmic::core::configuration;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

// 1. SplittingScheme<Leapfrog> and SplittingScheme<Yoshida4> hold;
//    a mock scheme with drift.size() != kick.size() + 1 fails.
static_assert(SplittingScheme<Leapfrog>);
static_assert(SplittingScheme<Yoshida4>);

struct BadSizeScheme {
  static constexpr unsigned order = 2;
  static constexpr std::array<double, 2> drift{0.5, 0.5};
  static constexpr std::array<double, 2> kick{0.5, 0.5}; // should be size 1
};
static_assert(!SplittingScheme<BadSizeScheme>);

namespace {

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;

using Q = Field<"q", LatticePlacement::SITE, double>;
using P = Field<"p", LatticePlacement::SITE, double>;

struct OscParams {
  double omega = 1.0;
};

using OscSector = Sector<"osc", FieldSet<Q, P>, ConjugateSet<Conjugate<Q, P>>, OscParams>;
using Config = FieldConfiguration<Lat1D, SerialBackend, OscSector>;

// Context with NO synchronize member: must compile for pointwise laws.
struct NoSyncMemberContext {};

struct RecordingContext {
  SerialBackend backend_;
  std::vector<std::type_index> syncedTypes;

  const SerialBackend& backend() const { return backend_; }

  template <typename ReadSetT>
  void synchronize(Config&) {
    syncedTypes.emplace_back(typeid(ReadSetT));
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

// Harmonic oscillator drift: q += scale * p
struct OscDrift {
  using reads = ReadSet<Reads<OscSector, P, Point>>;
  using writes = WriteSet<AccumulatesCoordinate<OscSector, Q>>;

  std::vector<double>* clockLog = nullptr;

  template <typename Context>
  void drift(Context&, Config& config, double scale) const {
    if (clockLog) clockLog->push_back(config.clock.t);
    const auto q = config.field<OscSector, Q>();
    const auto p = config.field<OscSector, P>();
    for (std::size_t i = 0; i < config.lattice().validSiteCount(); ++i) {
      q(GlobalSite{i}) += scale * p(GlobalSite{i});
    }
  }
};

// Harmonic oscillator kick with Point reads: p += scale * (-omega^2 * q)
struct OscKickPoint {
  using reads = ReadSet<Reads<OscSector, Q, Point>>;
  using writes = WriteSet<AccumulatesMomentum<OscSector, P>>;

  std::vector<double>* clockLog = nullptr;

  template <typename Context>
  void kick(Context&, Config& config, double scale) const {
    if (clockLog) clockLog->push_back(config.clock.t);
    const double w2 = config.sector<OscSector>().parameters.omega *
                      config.sector<OscSector>().parameters.omega;
    const auto q = config.field<OscSector, Q>();
    const auto p = config.field<OscSector, P>();
    for (std::size_t i = 0; i < config.lattice().validSiteCount(); ++i) {
      p(GlobalSite{i}) -= scale * w2 * q(GlobalSite{i});
    }
  }
};

// Kick term with Star<1> read footprint to verify synchronization ReadSet type.
struct OscKickStar1 {
  using reads = ReadSet<Reads<OscSector, Q, Star<1>>>;
  using writes = WriteSet<AccumulatesMomentum<OscSector, P>>;

  template <typename Context>
  void kick(Context&, Config& config, double scale) const {
    const auto q = config.field<OscSector, Q>();
    const auto p = config.field<OscSector, P>();
    for (std::size_t i = 0; i < config.lattice().validSiteCount(); ++i) {
      p(GlobalSite{i}) -= scale * q(GlobalSite{i});
    }
  }
};

using OscLawPoint = LawSum<OscDrift, OscKickPoint>;
using OscLawStar = LawSum<OscDrift, OscKickStar1>;

double oscillatorEnergy(const Config& config) {
  const double w = config.sector<OscSector>().parameters.omega;
  const double q = config.field<OscSector, Q>()(GlobalSite{0});
  const double p = config.field<OscSector, P>()(GlobalSite{0});
  return 0.5 * (p * p + w * w * q * q);
}

double wrapAngleDiff(double a, double b) {
  return std::fabs(std::remainder(a - b, 2.0 * std::numbers::pi));
}

template <typename Scheme>
double phaseErrorAtFixedTime(double T, std::size_t steps) {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {1});
  SerialBackend backend;
  Config cfg(backend, lat, Clock{.t = 0.0, .dt = T / static_cast<double>(steps)});
  cfg.sector<OscSector>().parameters.omega = 1.0;
  cfg.field<OscSector, Q>()(GlobalSite{0}) = 1.0;
  cfg.field<OscSector, P>()(GlobalSite{0}) = 0.0;

  SplittingEvolver<Config, OscLawPoint, MinkowskiBackground, Scheme> evolver(
      OscLawPoint{{OscDrift{}, OscKickPoint{}}}, MinkowskiBackground{});
  NoSyncMemberContext ctx;
  for (std::size_t n = 0; n < steps; ++n) {
    evolver.apply(ctx, cfg);
  }
  const double q = cfg.field<OscSector, Q>()(GlobalSite{0});
  const double p = cfg.field<OscSector, P>()(GlobalSite{0});
  const double numericPhase = std::atan2(-p, q);
  return wrapAngleDiff(numericPhase, T);
}

bool near(double a, double b, double tol = 1e-12) {
  return std::fabs(a - b) <= tol;
}

} // namespace

int main() {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {1});
  SerialBackend backend;

  // 2. Harmonic oscillator, Minkowski: energy error bounded over 10^4 steps (no secular drift).
  {
    Config cfg(backend, lat, Clock{.t = 0.0, .dt = 0.05});
    cfg.sector<OscSector>().parameters.omega = 1.0;
    cfg.field<OscSector, Q>()(GlobalSite{0}) = 1.0;
    cfg.field<OscSector, P>()(GlobalSite{0}) = 0.0;

    const double e0 = oscillatorEnergy(cfg);
    LeapfrogEvolver<Config, OscLawPoint, MinkowskiBackground> evolver(
        OscLawPoint{{OscDrift{}, OscKickPoint{}}}, MinkowskiBackground{});
    NoSyncMemberContext ctx; // also verifies pointwise law compiles without synchronize()

    double maxErrFirstHalf = 0.0;
    double maxErrSecondHalf = 0.0;
    for (std::size_t step = 0; step < 10000; ++step) {
      evolver.apply(ctx, cfg);
      const double err = std::fabs(oscillatorEnergy(cfg) - e0);
      if (step < 5000) {
        if (err > maxErrFirstHalf) maxErrFirstHalf = err;
      } else {
        if (err > maxErrSecondHalf) maxErrSecondHalf = err;
      }
    }
    assert(maxErrFirstHalf < 1e-3);
    assert(maxErrSecondHalf < 1e-3);
    assert(maxErrSecondHalf <= 1.05 * maxErrFirstHalf + 1e-12);
  }

  // 3. Convergence order from phase error at fixed physical time:
  //    halving dt reduces it ~4x (Leapfrog), ~16x (Yoshida4).
  {
    const double T = 10.0;
    const double lfCoarse = phaseErrorAtFixedTime<Leapfrog>(T, 200);
    const double lfFine = phaseErrorAtFixedTime<Leapfrog>(T, 400);
    const double lfRatio = lfCoarse / lfFine;
    assert(lfRatio > 3.9 && lfRatio < 4.1);

    const double y4Coarse = phaseErrorAtFixedTime<Yoshida4>(T, 40);
    const double y4Fine = phaseErrorAtFixedTime<Yoshida4>(T, 80);
    const double y4Ratio = y4Coarse / y4Fine;
    assert(y4Ratio > 15.0 && y4Ratio < 17.0);
  }

  // 4. evaluateAt times: each drift midpoint t0 + (s_{i-1} + c_i/2)*dt,
  //    each drift end t0 + s_i*dt, and exactly t0 + dt at step end,
  //    for Leapfrog and Yoshida4 including Yoshida's backward sub-step.
  {
    const double t0 = 2.0;
    const double dt = 0.4;

    // Leapfrog
    {
      std::vector<double> evalTimes, driftTimes, kickTimes;
      Config cfg(backend, lat, Clock{.t = t0, .dt = dt});
      LeapfrogEvolver<Config, OscLawPoint, RecordingBackground> evolver(
          OscLawPoint{{OscDrift{&driftTimes}, OscKickPoint{&kickTimes}}},
          RecordingBackground{&evalTimes});
      NoSyncMemberContext ctx;
      evolver.apply(ctx, cfg);

      assert(evolver.background().beginStepCalls == 1);
      assert(evalTimes.size() == 2 * Leapfrog::drift.size());
      assert(driftTimes.size() == Leapfrog::drift.size());
      assert(kickTimes.size() == Leapfrog::kick.size());

      double sPrev = 0.0;
      for (std::size_t i = 0; i < Leapfrog::drift.size(); ++i) {
        const double c = Leapfrog::drift[i];
        const double mid = t0 + (sPrev + 0.5 * c) * dt;
        const double sCur = sPrev + c;
        const double endT = (i + 1 == Leapfrog::drift.size()) ? (t0 + dt) : (t0 + sCur * dt);
        assert(near(evalTimes[2 * i], mid));
        assert(near(driftTimes[i], mid));
        assert(near(evalTimes[2 * i + 1], endT));
        if (i < Leapfrog::kick.size()) {
          assert(near(kickTimes[i], endT));
        }
        sPrev = sCur;
      }
      assert(evalTimes.back() == t0 + dt);
      assert(cfg.clock.t == t0 + dt);
    }

    // Yoshida4
    {
      std::vector<double> evalTimes, driftTimes, kickTimes;
      Config cfg(backend, lat, Clock{.t = t0, .dt = dt});
      Yoshida4Evolver<Config, OscLawPoint, RecordingBackground> evolver(
          OscLawPoint{{OscDrift{&driftTimes}, OscKickPoint{&kickTimes}}},
          RecordingBackground{&evalTimes});
      NoSyncMemberContext ctx;
      evolver.apply(ctx, cfg);

      assert(evolver.background().beginStepCalls == 1);
      assert(evalTimes.size() == 2 * Yoshida4::drift.size());
      assert(driftTimes.size() == Yoshida4::drift.size());
      assert(kickTimes.size() == Yoshida4::kick.size());

      double sPrev = 0.0;
      for (std::size_t i = 0; i < Yoshida4::drift.size(); ++i) {
        const double c = Yoshida4::drift[i];
        const double mid = t0 + (sPrev + 0.5 * c) * dt;
        const double sCur = sPrev + c;
        const double endT = (i + 1 == Yoshida4::drift.size()) ? (t0 + dt) : (t0 + sCur * dt);
        assert(near(evalTimes[2 * i], mid));
        assert(near(driftTimes[i], mid));
        assert(near(evalTimes[2 * i + 1], endT));
        if (i < Yoshida4::kick.size()) {
          assert(near(kickTimes[i], endT));
        }
        sPrev = sCur;
      }
      // Exact step-end time and backward sub-step check (kick 1 earlier than kick 0).
      assert(evalTimes.back() == t0 + dt);
      assert(cfg.clock.t == t0 + dt);
      assert(kickTimes[1] < kickTimes[0]);
    }
  }

  // 5. Synchronization: exact ReadSet type passed equals union of kick reads;
  //    no call when all reads are Point.
  {
    Config cfg(backend, lat, Clock{.t = 0.0, .dt = 0.1});

    {
      RecordingContext ctx;
      LeapfrogEvolver<Config, OscLawPoint, MinkowskiBackground> evolver(
          OscLawPoint{{OscDrift{}, OscKickPoint{}}}, MinkowskiBackground{});
      evolver.apply(ctx, cfg);
      assert(ctx.syncedTypes.empty());
    }

    {
      RecordingContext ctx;
      Yoshida4Evolver<Config, OscLawStar, MinkowskiBackground> evolver(
          OscLawStar{{OscDrift{}, OscKickStar1{}}}, MinkowskiBackground{});
      evolver.apply(ctx, cfg);
      assert(ctx.syncedTypes.size() == Yoshida4::kick.size());
      const std::type_index expected(typeid(ReadSet<Reads<OscSector, Q, Star<1>>>));
      for (const auto& ti : ctx.syncedTypes) {
        assert(ti == expected);
      }
    }
  }

  return 0;
}
