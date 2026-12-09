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
using Lat1D = UniformLattice<EuclideanGeometry<ST1D>>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Chi = Field<"chi", LatticePlacement::SITE, double>;

using SectorA = Sector<"dup", FieldSet<Phi>>;
using SectorB = Sector<"dup", FieldSet<Chi>>;

// Expected compile-fail: duplicate sector names in FieldConfiguration.
using BadConfig = FieldConfiguration<Lat1D, SerialBackend, SectorA, SectorB>;

int main() {
  (void)sizeof(BadConfig);
  return 0;
}
