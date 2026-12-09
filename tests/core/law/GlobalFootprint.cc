#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

using namespace kosmic::core::law;
using namespace kosmic::core::theory;
using kosmic::core::lattice::LatticePlacement;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;
using ScalarSector = Sector<"scalar", FieldSet<Phi, Pi>>;

// Global<Star<1>> has radius 1, diagonal == false, collective == true.
using GlobalStar1 = Global<Star<1>>;
static_assert(StencilType<GlobalStar1>);
static_assert(GlobalStar1::radius == 1);
static_assert(!GlobalStar1::diagonal);
static_assert(GlobalStar1::collective);

using GlobalBox2 = Global<Box<2>>;
static_assert(StencilType<GlobalBox2>);
static_assert(GlobalBox2::radius == 2);
static_assert(GlobalBox2::diagonal);
static_assert(GlobalBox2::collective);

// ReadSet::collective is true iff any read is Global.
using LocalReads = ReadSet<Reads<ScalarSector, Phi, Point>, Reads<ScalarSector, Pi, Star<1>>>;
using MixedReads = ReadSet<Reads<ScalarSector, Phi, Point>, Reads<ScalarSector, Pi, Global<Star<1>>>>;
using EmptyReads = ReadSet<>;

static_assert(!LocalReads::collective);
static_assert(MixedReads::collective);
static_assert(MixedReads::maxRadius == 1);
static_assert(!EmptyReads::collective);

int main() { return 0; }
