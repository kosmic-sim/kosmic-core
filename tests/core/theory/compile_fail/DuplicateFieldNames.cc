#include <Kosmic/Theory/Field.h>

using namespace kosmic::core::theory;
using kosmic::core::lattice::LatticePlacement;

using PhiA = Field<"phi", LatticePlacement::SITE, double>;
using PhiB = Field<"phi", LatticePlacement::SITE, float>;

// Expected compile-fail: duplicate field names in a FieldSet.
using BadSet = FieldSet<PhiA, PhiB>;

int main() {
  BadSet s{};
  (void)s;
  return 0;
}
