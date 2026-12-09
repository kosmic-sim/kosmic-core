#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <cassert>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;
using GaugeA = Field<"A", LatticePlacement::LINK, double>;

struct HiggsParams {
  double lambda = 1.0;
  double vev = 1.0;
};

struct GaugeParams {
  double coupling = 0.5;
};

using HiggsSector = Sector<"higgs", FieldSet<Phi, Pi>,
                           ConjugateSet<Conjugate<Phi, Pi>>, HiggsParams>;
using GaugeSector = Sector<"gauge", FieldSet<GaugeA>, ConjugateSet<>, GaugeParams>;

int main() {
  CoordinateDomain<2> dom;
  dom.lower = {0.0, 0.0};
  dom.upper = {4.0, 4.0};
  dom.periodic = {true, true};
  Geom2D geom(dom);
  Lat2D global(geom, {4, 4});
  Decomposition<Lat2D> decomp(global, {1, 1}, {1, 1});
  auto local = decomp.local(0);

  SerialBackend backend;
  using Config = FieldConfiguration<decltype(local), SerialBackend, HiggsSector, GaugeSector>;

  Config config(backend, local, Clock{.t = 1.0, .dt = 0.1, .a = 1.5, .aDot = 0.3, .step = 10});
  config.sector<HiggsSector>().parameters.lambda = 2.5;
  config.sector<GaugeSector>().parameters.coupling = 0.75;

  const auto& phi = config.field<HiggsSector, Phi>();
  forEachElement(backend, phi, [=](LocalSite s) { phi(s) = 4.0; });

  // 3. Copy: writing a field via the copy is visible in the original; clock change is not.
  Config view = config;
  const auto& viewPhi = view.field<HiggsSector, Phi>();
  viewPhi(LocalSite{0}) = 9.0;
  view.clock.t = 99.0;
  view.clock.step = 999;

  assert((config.field<HiggsSector, Phi>()(LocalSite{0}) == 9.0));
  assert(config.clock.t == 1.0);
  assert(config.clock.step == 10);

  // 4. clone(): field writes and clock changes are both independent.
  Config snapshot = config.clone();
  snapshot.field<HiggsSector, Phi>()(LocalSite{0}) = -5.0;
  snapshot.clock.t = 42.0;

  assert((config.field<HiggsSector, Phi>()(LocalSite{0}) == 9.0));
  assert(config.clock.t == 1.0);
  assert((snapshot.field<HiggsSector, Phi>()(LocalSite{0}) == -5.0));
  assert(snapshot.clock.t == 42.0);

  // 5. Parameters set on the original are copied, not shared.
  assert(view.sector<HiggsSector>().parameters.lambda == 2.5);
  assert(snapshot.sector<HiggsSector>().parameters.lambda == 2.5);
  view.sector<HiggsSector>().parameters.lambda = 7.0;
  snapshot.sector<GaugeSector>().parameters.coupling = 0.1;
  assert(config.sector<HiggsSector>().parameters.lambda == 2.5);
  assert(config.sector<GaugeSector>().parameters.coupling == 0.75);

  return 0;
}
