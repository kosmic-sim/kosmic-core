#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Chi = Field<"chi", LatticePlacement::SITE, double>;

using SectorA = Sector<"a", FieldSet<Phi>>;
using Config = FieldConfiguration<Lat1D, SerialBackend, SectorA>;

int main() {
  const Geom1D geom(periodicBox<1>(1.0));
  const Lat1D lat(geom, {2});
  SerialBackend backend;
  Config cfg(backend, lat);

  // Expected compile-fail: Chi is not a field of SectorA.
  (void)cfg.field<SectorA, Chi>();
  return 0;
}
