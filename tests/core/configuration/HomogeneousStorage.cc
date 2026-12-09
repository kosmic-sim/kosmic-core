#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>

#include <cassert>
#include <cmath>
#include <cstddef>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;
using Local2D = LocalLattice<Lat2D>;

using ScaleFactor = Field<"a", LatticePlacement::HOMOGENEOUS, double>;
using LocalHomogeneous = Index<IndexSpace::LOCAL, LatticePlacement::HOMOGENEOUS>;

int main() {
  const Geom2D geom(periodicBox<2>(8.0));
  const Lat2D global(geom, {8, 8});
  const SerialBackend backend;

  // 1. Exactly 1 slot on UniformLattice and LocalLattice.
  FieldStorage<ScaleFactor, Lat2D, SerialBackend> gHom(backend, global);
  assert(gHom.slots() == 1);
  assert(slotRange<LatticePlacement::HOMOGENEOUS>(global).size() == 1);

  const Decomposition<Lat2D> decomp(global, {2, 2}, {1, 1});
  assert(decomp.rankCount() == 4);

  // 2. forEachOwnedElement visits it on every rank;
  //    sumOverOwnedElements counts it once across all ranks.
  double totalSumAcrossRanks = 0.0;
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    FieldStorage<ScaleFactor, Local2D, SerialBackend> lHom(backend, local);
    assert(lHom.slots() == 1);
    assert(slotRange<LatticePlacement::HOMOGENEOUS>(local).size() == 1);

    std::size_t visits = 0;
    forEachOwnedElement<LatticePlacement::HOMOGENEOUS>(backend, local, [&](LocalHomogeneous idx) {
      assert(idx.value == 0);
      lHom(idx) = 3.5;
      ++visits;
    });
    assert(visits == 1);
    assert(lHom(LocalHomogeneous{0}) == 3.5);

    // Simulate allReduceSum across ranks by summing each rank's local contribution:
    // SingleProcess::allReduceSum returns the rank's local value unchanged.
    totalSumAcrossRanks += sumOverOwnedElements<LatticePlacement::HOMOGENEOUS>(
        backend, local, [&](LocalHomogeneous idx) { return lHom(idx); });
  }

  // Counted exactly once (rank 0 only) across all 4 ranks.
  assert(std::fabs(totalSumAcrossRanks - 3.5) < 1e-15);

  return 0;
}
