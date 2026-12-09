#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Lat1D = UniformLattice<EuclideanGeometry<ST1D>>;

using A = Field<"a", LatticePlacement::HOMOGENEOUS, double>;
using ADot = Field<"aDot", LatticePlacement::HOMOGENEOUS, double>;
using BgSector = Sector<"bg", FieldSet<A, ADot>>;
using Config = FieldConfiguration<Lat1D, SerialBackend, BgSector>;

struct NoHostReadContext {};

// Expected compile-fail: SelfConsistentBackground requires ctx.hostRead().
static_assert(BackgroundLaw<SelfConsistentBackground<BgSector, A, ADot>, Config, NoHostReadContext>);

int main() { return 0; }
