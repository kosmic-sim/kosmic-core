#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

using namespace kosmic::core::theory;
using kosmic::core::lattice::LatticePlacement;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;

struct ScalarParams {
  double mass = 1.0;
};

using ScalarSector = Sector<"scalar", FieldSet<Phi, Pi>,
                            ConjugateSet<Conjugate<Phi, Pi>>, ScalarParams>;

static_assert(FieldType<Phi>);
static_assert(Phi::name == "phi");
static_assert(SectorType<ScalarSector>);
static_assert(ScalarSector::name == "scalar");
static_assert(ScalarSector::fields::contains("phi"));
static_assert(ScalarSector::fields::contains("pi"));
static_assert(!ScalarSector::fields::contains("chi"));

int main() { return 0; }
