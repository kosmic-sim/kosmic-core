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
#include <vector>

using namespace kosmic::core::configuration;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;
using Local2D = LocalLattice<Lat2D>;

// 1. StorageLattice / OwnershipLattice concepts
static_assert(StorageLattice<Lat2D>);
static_assert(!OwnershipLattice<Lat2D>);
static_assert(StorageLattice<Local2D>);
static_assert(OwnershipLattice<Local2D>);

using SiteField = Field<"phi", LatticePlacement::SITE, double>;
using LinkField = Field<"A", LatticePlacement::LINK, double>;
using CellField = Field<"B", LatticePlacement::CELL, double>;

// 7. Indexing local storage with a global index, or a SITE field with a link index, is rejected.
template <typename Storage, typename Idx>
concept IndexableWith = requires(const Storage& s, Idx i) { s(i); };

using GlobalSiteStorage = FieldStorage<SiteField, Lat2D, SerialBackend>;
using LocalSiteStorage = FieldStorage<SiteField, Local2D, SerialBackend>;

static_assert(IndexableWith<GlobalSiteStorage, GlobalSite>);
static_assert(!IndexableWith<GlobalSiteStorage, GlobalLink>);
static_assert(!IndexableWith<GlobalSiteStorage, LocalSite>);
static_assert(IndexableWith<LocalSiteStorage, LocalSite>);
static_assert(!IndexableWith<LocalSiteStorage, GlobalSite>);
static_assert(!IndexableWith<LocalSiteStorage, LocalLink>);

int main() {
  CoordinateDomain<2> dom;
  dom.lower = {0.0, 0.0};
  dom.upper = {6.0, 4.0};
  dom.periodic = {true, false}; // slab: periodic x, bounded y
  Geom2D geom(dom);
  Lat2D global(geom, {6, 5});

  SerialBackend backend;

  // 2. slots() == slotRange<placement>(lattice).size() for SITE / LINK / CELL
  FieldStorage<SiteField, Lat2D, SerialBackend> gSite(backend, global);
  FieldStorage<LinkField, Lat2D, SerialBackend> gLink(backend, global);
  FieldStorage<CellField, Lat2D, SerialBackend> gCell(backend, global);

  assert(gSite.slots() == slotRange<LatticePlacement::SITE>(global).size());
  assert(gLink.slots() == slotRange<LatticePlacement::LINK>(global).size());
  assert(gCell.slots() == slotRange<LatticePlacement::CELL>(global).size());

  // 3. Copy shares data; clone() does not.
  gSite(GlobalSite{0}) = 3.5;
  auto sharedCopy = gSite;
  sharedCopy(GlobalSite{0}) = 7.25;
  assert(gSite(GlobalSite{0}) == 7.25);

  auto deepCopy = gSite.clone();
  deepCopy(GlobalSite{0}) = -1.0;
  assert(gSite(GlobalSite{0}) == 7.25);
  assert(deepCopy(GlobalSite{0}) == -1.0);

  // 4. forEachElement on a slab LINK field visits exactly validLinkCount() slots, none padded.
  forEachSlot<LatticePlacement::LINK>(backend, global, [&](GlobalLink k) { gLink(k) = 0.0; });
  std::size_t visitedLinks = 0;
  forEachElement(backend, gLink, [&](GlobalLink k) {
    assert(global.isValid(k));
    gLink(k) = 1.0;
    ++visitedLinks;
  });
  assert(visitedLinks == global.validLinkCount());

  // 5. forEachOwnedElement across all ranks of a decomposition visits each global element once.
  Decomposition<Lat2D> decomp(global, {2, 2}, {1, 1});
  std::vector<int> siteHits(global.siteSlots().size(), 0);
  std::vector<int> linkHits(global.linkSlots().size(), 0);
  std::vector<int> cellHits(global.cellSlots().size(), 0);

  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    forEachOwnedElement<LatticePlacement::SITE>(backend, local, [&](LocalSite s) {
      const auto gs = local.toGlobal(s);
      assert(gs.present);
      ++siteHits[gs.index.value];
    });
    forEachOwnedElement<LatticePlacement::LINK>(backend, local, [&](LocalLink k) {
      const auto gk = local.toGlobal(k);
      assert(gk.present);
      ++linkHits[gk.index.value];
    });
    forEachOwnedElement<LatticePlacement::CELL>(backend, local, [&](LocalCell c) {
      const auto gc = local.toGlobal(c);
      assert(gc.present);
      ++cellHits[gc.index.value];
    });
  }

  for (std::size_t i = 0; i < global.siteSlots().size(); ++i)
    assert(siteHits[i] == (global.isValid(GlobalSite{i}) ? 1 : 0));
  for (std::size_t i = 0; i < global.linkSlots().size(); ++i)
    assert(linkHits[i] == (global.isValid(GlobalLink{i}) ? 1 : 0));
  for (std::size_t i = 0; i < global.cellSlots().size(); ++i)
    assert(cellHits[i] == (global.isValid(GlobalCell{i}) ? 1 : 0));

  // 6. sumOverOwnedElements of 1.0 over SITE == global validSiteCount() (serial: rankCount == 1).
  Decomposition<Lat2D> serialDecomp(global, {1, 1}, {1, 1});
  const auto serialLocal = serialDecomp.local(0);
  const double totalSites = sumOverOwnedElements<LatticePlacement::SITE>(
      backend, serialLocal, [](LocalSite) { return 1.0; });
  assert(std::fabs(totalSites - static_cast<double>(global.validSiteCount())) < 1e-12);

  return 0;
}
