#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Serialization/CheckpointPayload.h>
#include <Kosmic/Serialization/FieldExport.h>
#include <Kosmic/Serialization/MetadataTree.h>
#include <Kosmic/Serialization/Restore.h>
#include <Kosmic/Serialization/Serializable.h>
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Setup/SimulationSetup.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Simulator.h>
#include <Kosmic/Stage/Logger.h>
#include <Kosmic/Stage/Recorder.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Strategy/Sequence.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cassert>
#include <complex>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace k = kosmic::core;
namespace ser = kosmic::core::serialization;

static_assert(ser::SerializableValue<double>);
static_assert(ser::SerializableValue<std::complex<double>>);
static_assert(!ser::SerializableValue<char>);
static_assert(!ser::SerializableValue<long double>);
static_assert(k::execution::HostCopyableBuffer<k::execution::HostBuffer<double>, double>);

struct ScalarParams {
  double mass2 = 0.25;
  void toMetadata(ser::MetadataTree &t) const { t.set("mass2", mass2); }
  void fromMetadata(const ser::MetadataTree &t) { mass2 = t.require<double>("mass2"); }
};

using Phi = k::theory::Field<"phi", k::lattice::LatticePlacement::SITE, double>;
using Pi = k::theory::Field<"pi", k::lattice::LatticePlacement::SITE, double>;
using ScalarSector = k::theory::Sector<
    "scalar", k::theory::FieldSet<Phi, Pi>,
    k::theory::ConjugateSet<k::theory::Conjugate<Phi, Pi>>, ScalarParams>;

struct Drift {
  using reads = k::law::ReadSet<k::law::Reads<ScalarSector, Pi, k::law::Point>>;
  using writes = k::law::WriteSet<k::law::AccumulatesCoordinate<ScalarSector, Phi>>;
  template <typename Ctx, typename Cfg>
  void drift(Ctx &ctx, Cfg &cfg, double h) const {
    const auto &l = cfg.lattice();
    const auto phi = cfg.template field<ScalarSector, Phi>();
    const auto pi = cfg.template field<ScalarSector, Pi>();
    k::configuration::forEachOwnedElement<k::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, [=](k::lattice::LocalSite s) { phi(s) += h * pi(s); });
  }
};

struct Kick {
  using reads = k::law::ReadSet<k::law::Reads<ScalarSector, Phi, k::law::Star<1>>>;
  using writes = k::law::WriteSet<k::law::AccumulatesMomentum<ScalarSector, Pi>>;
  template <typename Ctx, typename Cfg>
  void kick(Ctx &ctx, Cfg &cfg, double h) const {
    const auto &l = cfg.lattice();
    const auto g = k::operators::stencilGeometry(l);
    const auto phi = cfg.template field<ScalarSector, Phi>();
    const auto pi = cfg.template field<ScalarSector, Pi>();
    const double m2 = cfg.template sector<ScalarSector>().parameters.mass2;
    k::configuration::forEachOwnedElement<k::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, [=](k::lattice::LocalSite s) {
          pi(s) += h * (k::operators::Laplacian2::apply(l, g, phi, s) - m2 * phi(s));
        });
  }
};

int main() {
  using Space = k::theory::Spacetime<3, k::theory::MetricSignature::MOSTLY_PLUS>;
  using Geom = k::spacetime::EuclideanGeometry<Space>;
  using Disc = k::lattice::UniformDiscretizer<Geom>;
  using Backend = k::execution::SerialBackend;
  using Cfg = k::setup::ConfigurationFor<Disc, Backend, ScalarSector>;
  using Law = k::law::LawSum<Drift, Kick>;
  using Ev = k::evolution::LeapfrogEvolver<Cfg, Law, k::law::MinkowskiBackground>;
  using Stage = k::stage::StageSpec<Cfg, Ev, k::strategy::Identity<Cfg>,
                                    k::stage::StepLimit, k::stage::FixedTimestep>;
  using Spec = k::simulation::SimulationSpec<std::tuple<Stage>, std::tuple<>>;

  auto makeSetup = []() {
    k::setup::SetupRequest<Disc, Backend, ScalarSector> req{
        .discretizer = Disc{},
        .discretization = k::lattice::Discretization<Geom, k::lattice::UniformParameters<3>>{
            Geom(k::spacetime::periodicBox<3>(8.0)), {{8, 8, 8}}},
        .processGrid = {1, 1, 1},
        .ghostWidth = std::nullopt,
        .backend = Backend{},
        .clock = {},
        .parameters = std::tuple{ScalarParams{0.5}},
    };
    return k::setup::allocate<Spec>(req);
  };

  auto initFields = [](Cfg &cfg) {
    const auto &l = cfg.lattice();
    const auto phi = cfg.field<ScalarSector, Phi>();
    const auto pi = cfg.field<ScalarSector, Pi>();
    Backend b{};
    k::configuration::forEachOwnedElement<k::lattice::LatticePlacement::SITE>(
        b, l, [=](k::lattice::LocalSite s) {
          const auto g = l.toGlobal(s).index.value;
          phi(s) = 0.1 * static_cast<double>(g % 7u) - 0.3;
          pi(s) = -0.05 * static_cast<double>((g * 3u) % 5u);
        });
  };

  // 1. Uninterrupted 10-step reference run
  auto refSetup = makeSetup();
  initFields(refSetup.configuration);
  Spec refSpec{std::tuple{Stage{"evolve", Ev{Law{}, {}}, {}, k::stage::StepLimit{10},
                                k::stage::FixedTimestep{0.05}, {}}},
               {}};
  k::context::SingleProcessContext<Backend, 3> ctx(Backend{}, {});
  k::simulation::Simulator refSim(refSpec);
  auto rec = std::tuple{k::stage::NullRecorder{}};
  k::stage::NullLogger log;
  const auto refRes = refSim.run(ctx, refSetup.configuration, rec, log);
  assert(refRes.outcome == k::simulation::SimulationOutcome::COMPLETED);

  // 2. Run 4 steps, checkpoint into in-memory store, restore into fresh config, run to step 10
  auto partSetup = makeSetup();
  initFields(partSetup.configuration);
  Spec partSpec{std::tuple{Stage{"evolve", Ev{Law{}, {}}, {}, k::stage::StepLimit{4},
                                 k::stage::FixedTimestep{0.05}, {}}},
                {}};
  k::simulation::Simulator partSim(partSpec);
  const auto partRes = partSim.run(ctx, partSetup.configuration, rec, log);
  assert(partRes.outcome == k::simulation::SimulationOutcome::COMPLETED);

  const auto &midCfg = std::get<0>(*partRes.finalConfiguration);
  const auto ckptRec = ser::captureRecord(midCfg, partSetup.decomposition.metadata(0), 0, "evolve");
  std::map<std::string, std::vector<std::byte>> blobs;
  ser::exportFields(midCfg, [&](const ser::FieldInfo &fi, std::span<const std::byte> data) {
    blobs[fi.sector + "." + fi.field].assign(data.begin(), data.end());
  });

  auto freshSetup = makeSetup();
  freshSetup.configuration.sector<ScalarSector>().parameters.mass2 = 999.0; // must be overwritten
  const auto pos = ser::restoreInto(
      freshSetup.configuration, ckptRec, freshSetup.decomposition.metadata(0),
      [&](const ser::FieldInfo &fi, std::span<std::byte> dst) {
        const auto &src = blobs.at(fi.sector + "." + fi.field);
        assert(src.size() == dst.size());
        std::memcpy(dst.data(), src.data(), dst.size());
      });
  assert(pos.stageIndex == 0 && pos.stageName == "evolve");
  assert(freshSetup.configuration.sector<ScalarSector>().parameters.mass2 == 0.5);

  Spec resumeSpec{std::tuple{Stage{"evolve", Ev{Law{}, {}}, {}, k::stage::StepLimit{10},
                                   k::stage::FixedTimestep{0.05}, {}}},
                  {}};
  k::simulation::Simulator resumeSim(resumeSpec);
  const auto resumeRes = resumeSim.resumeFrom<0>(ctx, freshSetup.configuration, rec, log);
  assert(resumeRes.outcome == k::simulation::SimulationOutcome::COMPLETED);

  // 3. Verify bit-for-bit equality with uninterrupted run
  const auto &finalRef = std::get<0>(*refRes.finalConfiguration);
  const auto &finalRes = std::get<0>(*resumeRes.finalConfiguration);
  assert(finalRef.clock.step == finalRes.clock.step);
  assert(finalRef.clock.t == finalRes.clock.t);
  const auto rPhi = finalRef.field<ScalarSector, Phi>();
  const auto sPhi = finalRes.field<ScalarSector, Phi>();
  const auto rPi = finalRef.field<ScalarSector, Pi>();
  const auto sPi = finalRes.field<ScalarSector, Pi>();
  Backend b{};
  k::configuration::forEachOwnedElement<k::lattice::LatticePlacement::SITE>(
      b, finalRef.lattice(), [&](k::lattice::LocalSite s) {
        assert(rPhi(s) == sPhi(s));
        assert(rPi(s) == sPi(s));
      });

  std::cout << "Serialization & bit-exact restart OK\n";
  return 0;
}
