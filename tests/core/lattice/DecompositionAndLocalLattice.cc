#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using kosmic::core::strategy::NullContext;
using kosmic::core::theory::MetricSignature;
using kosmic::core::theory::Spacetime;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Lat1D = UniformLattice<Geom1D>;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;

static_assert(StructuredLattice<Lat2D>);
static_assert(StorageLattice<Lat2D>);
static_assert(StorageLattice<LocalLattice<Lat2D>>);
static_assert(OwnershipLattice<LocalLattice<Lat2D>>);
static_assert(DiscretizerStrategy<UniformDiscretizer<Geom2D>>);

static bool near(double a, double b, double tol = 1e-12) {
  return std::fabs(a - b) <= tol;
}

template <typename Exc, typename Fn>
static void expectThrow(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

int main() {
  // 1. N = 10, P = 3: blocks [0,4) [4,7) [7,10); blockOf inverts blockBegin for every node.
  {
    const Geom1D g1(periodicBox<1>(10.0));
    const Lat1D lat1(g1, {10});
    const Decomposition<Lat1D> d1(lat1, {3}, {1});
    assert(d1.blockBegin(0, 0) == 0 && d1.blockEnd(0, 0) == 4);
    assert(d1.blockBegin(0, 1) == 4 && d1.blockEnd(0, 1) == 7);
    assert(d1.blockBegin(0, 2) == 7 && d1.blockEnd(0, 2) == 10);
    for (std::size_t i = 0; i < 10; ++i) {
      const std::size_t b = d1.blockOf(0, i);
      assert(i >= d1.blockBegin(0, b) && i < d1.blockEnd(0, b));
    }
  }

  // 2. P_a = 0, P_a > N_a, or w_a > floor(N_a / P_a) throws.
  {
    const Geom1D g1(periodicBox<1>(10.0));
    const Lat1D lat1(g1, {10});
    expectThrow<std::invalid_argument>([&] { (void)Decomposition<Lat1D>(lat1, {0}, {1}); });
    expectThrow<std::invalid_argument>([&] { (void)Decomposition<Lat1D>(lat1, {11}, {1}); });
    // floor(10 / 3) == 3, so ghost width 4 must throw
    expectThrow<std::invalid_argument>([&] { (void)Decomposition<Lat1D>(lat1, {3}, {4}); });
  }

  // Slab domain: axis 0 periodic [0, 8), axis 1 bounded [0, 6]
  CoordinateDomain<2> dom;
  dom.lower = {0.0, 0.0};
  dom.upper = {8.0, 6.0};
  dom.periodic = {true, false};
  Geom2D geom(dom);

  // Build via UniformDiscretizer (verifying Discretizer abstraction)
  UniformDiscretizer<Geom2D> disc;
  NullContext ctx;
  const Lat2D global = disc.apply(ctx, Discretization<Geom2D, UniformParameters<2>>{
                                           geom, UniformParameters<2>{{8, 7}}});

  assert(global.validSiteCount() == 56);
  // axis 0 periodic: 56 links; axis 1 bounded: 8 * 6 = 48 links -> 104
  assert(global.validLinkCount() == 104);
  // cells: 8 * 6 = 48
  assert(global.validCellCount() == 48);

  Decomposition<Lat2D> decomp(global, {2, 2}, {1, 1});
  assert(decomp.rankCount() == 4);

  // 3. Every global site, link and cell has exactly one owner; summed owned counts equal global counts.
  {
    std::vector<int> siteOwned(global.siteSlots().size(), 0);
    std::vector<int> linkOwned(global.linkSlots().size(), 0);
    std::vector<int> cellOwned(global.cellSlots().size(), 0);
    std::size_t sumSites = 0, sumLinks = 0, sumCells = 0;

    for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
      const auto local = decomp.local(r);
      for (std::size_t raw = 0; raw < local.siteSlots().size(); ++raw) {
        const LocalSite ls{raw};
        if (local.isOwned(ls) && local.isValid(ls)) {
          const auto g = local.toGlobal(ls);
          assert(g.present);
          assert(decomp.ownerOf(g.index) == r);
          ++siteOwned[g.index.value];
          ++sumSites;
        }
      }
      for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
        const LocalLink lk{raw};
        if (local.isOwned(lk) && local.isValid(lk)) {
          const auto g = local.toGlobal(lk);
          assert(g.present);
          assert(decomp.ownerOf(g.index) == r);
          ++linkOwned[g.index.value];
          ++sumLinks;
        }
      }
      for (std::size_t raw = 0; raw < local.cellSlots().size(); ++raw) {
        const LocalCell lc{raw};
        if (local.isOwned(lc) && local.isValid(lc)) {
          const auto g = local.toGlobal(lc);
          assert(g.present);
          assert(decomp.ownerOf(g.index) == r);
          ++cellOwned[g.index.value];
          ++sumCells;
        }
      }
    }

    assert(sumSites == global.validSiteCount());
    assert(sumLinks == global.validLinkCount());
    assert(sumCells == global.validCellCount());
    for (std::size_t i = 0; i < global.siteSlots().size(); ++i)
      assert(siteOwned[i] == (global.isValid(GlobalSite{i}) ? 1 : 0));
    for (std::size_t i = 0; i < global.linkSlots().size(); ++i)
      assert(linkOwned[i] == (global.isValid(GlobalLink{i}) ? 1 : 0));
    for (std::size_t i = 0; i < global.cellSlots().size(); ++i)
      assert(cellOwned[i] == (global.isValid(GlobalCell{i}) ? 1 : 0));
  }

  // 4. Faces: split periodic axis -> RANK_INTERFACE on both sides (including wrap ranks);
  //    unsplit periodic -> PERIODIC_SELF; bounded end blocks -> PHYSICAL_BOUNDARY.
  {
    for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
      // axis 0 is periodic and split (P_0 = 2) -> RANK_INTERFACE on both sides
      assert(decomp.faceKind(r, 0, Side::LOWER) == FaceKind::RANK_INTERFACE);
      assert(decomp.faceKind(r, 0, Side::UPPER) == FaceKind::RANK_INTERFACE);
      // axis 1 is bounded and split (P_1 = 2)
      const auto rc = decomp.rankCoordinate(r);
      assert(decomp.faceKind(r, 1, Side::LOWER) ==
             (rc[1] == 0 ? FaceKind::PHYSICAL_BOUNDARY : FaceKind::RANK_INTERFACE));
      assert(decomp.faceKind(r, 1, Side::UPPER) ==
             (rc[1] == 1 ? FaceKind::PHYSICAL_BOUNDARY : FaceKind::RANK_INTERFACE));
    }

    // Unsplit periodic axis -> PERIODIC_SELF
    const Decomposition<Lat2D> unsplitX(global, {1, 2}, {1, 1});
    assert(unsplitX.faceKind(0, 0, Side::LOWER) == FaceKind::PERIODIC_SELF);
    assert(unsplitX.faceKind(0, 0, Side::UPPER) == FaceKind::PERIODIC_SELF);
  }

  // 5. neighbourRank wraps on periodic axes; rankOf(rankCoordinate(r)) == r.
  {
    for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
      assert(decomp.rankOf(decomp.rankCoordinate(r)) == r);
    }
    const std::size_t r00 = decomp.rankOf({0, 0});
    const std::size_t r10 = decomp.rankOf({1, 0});
    assert(decomp.neighbourRank(r00, 0, Side::LOWER) == r10);
    assert(decomp.neighbourRank(r10, 0, Side::UPPER) == r00);
    assert(decomp.neighbourRank(r00, 0, Side::UPPER) == r10);
    assert(decomp.neighbourRank(r10, 0, Side::LOWER) == r00);
  }

  // 6. toGlobal(toLocal(g).index).index == g for every owned site.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    for (std::size_t raw = 0; raw < global.siteSlots().size(); ++raw) {
      const GlobalSite gs{raw};
      const auto loc = local.toLocal(gs);
      if (loc.presence == LocalPresence::OWNED) {
        const auto back = local.toGlobal(loc.index);
        assert(back.present);
        assert(back.index == gs);
      }
    }
  }

  // 7. Ghost beyond a bounded boundary: toGlobal(...).present == false and isValid == false.
  {
    const auto local0 = decomp.local(decomp.rankOf({0, 0})); // lower bounded end on axis 1
    const LocalSite belowLower = local0.linear(LocalMultiIndex<2>{{1, 0}});
    assert(local0.isGhost(belowLower));
    assert(!local0.toGlobal(belowLower).present);
    assert(!local0.isValid(belowLower));

    const auto localTop = decomp.local(decomp.rankOf({0, 1})); // upper bounded end on axis 1
    const LocalSite aboveUpper =
        localTop.linear(LocalMultiIndex<2>{{1, localTop.extents()[1] - 1}});
    assert(localTop.isGhost(aboveUpper));
    assert(!localTop.toGlobal(aboveUpper).present);
    assert(!localTop.isValid(aboveUpper));
  }

  // 8. Local link validity equals global validity of the mapped link.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      const auto gk = local.toGlobal(lk);
      if (gk.present) {
        assert(local.isValid(lk) == global.isValid(gk.index));
      } else {
        assert(!local.isValid(lk));
      }
    }
  }

  // 9. toLocal of a site on another rank outside the halo -> NOT_PRESENT; out of range -> INVALID_INDEX.
  {
    // Use a 1D periodic lattice with N = 12, P = 4, ghostWidth = 1:
    // rank 0 owns [0, 3), halo covers {11} and {3}; global site 6 is outside the halo.
    const Geom1D g1(periodicBox<1>(12.0));
    const Lat1D lat1(g1, {12});
    const Decomposition<Lat1D> d1(lat1, {4}, {1});
    const auto local0 = d1.local(0);
    assert(local0.toLocal(GlobalSite{6}).presence == LocalPresence::NOT_PRESENT);
    assert(local0.toLocal(GlobalSite{12}).presence == LocalPresence::INVALID_INDEX);
  }

  // 10. metadata(rank) round-trips grid, ghost widths, extents and domain.
  {
    const std::size_t r = decomp.rankOf({1, 0});
    const auto meta = decomp.metadata(r);
    assert(meta.globalExtents == global.extents());
    assert(meta.domainLower == dom.lower);
    assert(meta.domainUpper == dom.upper);
    assert(meta.periodic == dom.periodic);
    assert((meta.processGrid == std::array<std::size_t, 2>{2, 2}));
    assert((meta.rankCoordinate == std::array<std::size_t, 2>{1, 0}));
    assert((meta.ghostWidth == std::array<std::size_t, 2>{1, 1}));
  }

  // 11. Round trips for valid links and cells, including ghost-based ones.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);

    for (std::size_t raw = 0; raw < global.linkSlots().size(); ++raw) {
      const GlobalLink gk{raw};
      const auto loc = local.toLocal(gk);
      if (loc.presence == LocalPresence::OWNED || loc.presence == LocalPresence::GHOST) {
        const auto back = local.toGlobal(loc.index);
        assert(back.present);
        assert(back.index == gk);
      }
    }

    for (std::size_t raw = 0; raw < global.cellSlots().size(); ++raw) {
      const GlobalCell gc{raw};
      const auto loc = local.toLocal(gc);
      if (loc.presence == LocalPresence::OWNED || loc.presence == LocalPresence::GHOST) {
        const auto back = local.toGlobal(loc.index);
        assert(back.present);
        assert(back.index == gc);
      }
    }
  }

  // 12 & 16. toLocal(padded global link/cell) -> INVALID_ELEMENT; out-of-range -> INVALID_INDEX;
  //          ownerOf on padded slot -> invalid_argument; on non-slot -> out_of_range.
  {
    const auto local = decomp.local(0);
    const GlobalSite upperSite = global.linear(GlobalMultiIndex<2>{{0, 6}});
    const GlobalLink paddedLink = global.link(upperSite, 1);
    const GlobalCell paddedCell = global.cell(upperSite);
    assert(!global.isValid(paddedLink));
    assert(!global.isValid(paddedCell));

    assert(local.toLocal(paddedLink).presence == LocalPresence::INVALID_ELEMENT);
    assert(local.toLocal(paddedCell).presence == LocalPresence::INVALID_ELEMENT);

    assert(local.toLocal(GlobalSite{global.siteSlots().end.value}).presence == LocalPresence::INVALID_INDEX);
    assert(local.toLocal(GlobalLink{global.linkSlots().end.value}).presence == LocalPresence::INVALID_INDEX);
    assert(local.toLocal(GlobalCell{global.cellSlots().end.value}).presence == LocalPresence::INVALID_INDEX);

    expectThrow<std::invalid_argument>([&] { (void)decomp.ownerOf(paddedLink); });
    expectThrow<std::invalid_argument>([&] { (void)decomp.ownerOf(paddedCell); });
    expectThrow<std::out_of_range>(
        [&] { (void)decomp.ownerOf(GlobalSite{global.siteSlots().end.value}); });
  }

  // 13. isValid(LocalSite/Link/Cell) == global isValid of mapped element; false if not present.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    for (std::size_t raw = 0; raw < local.siteSlots().size(); ++raw) {
      const LocalSite ls{raw};
      const auto gs = local.toGlobal(ls);
      assert(local.isValid(ls) == (gs.present && global.isValid(gs.index)));
    }
    for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      const auto gk = local.toGlobal(lk);
      assert(local.isValid(lk) == (gk.present && global.isValid(gk.index)));
    }
    for (std::size_t raw = 0; raw < local.cellSlots().size(); ++raw) {
      const LocalCell lc{raw};
      const auto gc = local.toGlobal(lc);
      assert(local.isValid(lc) == (gc.present && global.isValid(gc.index)));
    }
  }

  // 14. position(LocalLink) midpoint and position(LocalCell) centre agree with global
  //     for owned elements; periodic ghosts are unwrapped outside [lower, upper).
  {
    const auto local0 = decomp.local(0);
    for (std::size_t raw = 0; raw < local0.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      if (local0.isOwned(lk) && local0.isValid(lk)) {
        const auto gk = local0.toGlobal(lk).index;
        const auto lp = local0.position(lk);
        const auto gp = global.position(gk);
        assert(near(lp[0], gp[0]) && near(lp[1], gp[1]));
      }
    }
    for (std::size_t raw = 0; raw < local0.cellSlots().size(); ++raw) {
      const LocalCell lc{raw};
      if (local0.isOwned(lc) && local0.isValid(lc)) {
        const auto gc = local0.toGlobal(lc).index;
        const auto lp = local0.position(lc);
        const auto gp = global.position(gc);
        assert(near(lp[0], gp[0]) && near(lp[1], gp[1]));
      }
    }

    const LocalSite ghostSite = local0.linear(LocalMultiIndex<2>{{0, 1}});
    assert(local0.isGhost(ghostSite));
    const auto gsPos = local0.position(ghostSite);
    assert(gsPos[0] < dom.lower[0]);
    assert(near(gsPos[0], -1.0));

    const auto glPos = local0.position(local0.link(ghostSite, 0));
    assert(glPos[0] < dom.lower[0]);
    assert(near(glPos[0], -0.5));

    const auto gcPos = local0.position(local0.cell(ghostSite));
    assert(gcPos[0] < dom.lower[0]);
    assert(near(gcPos[0], -0.5) && near(gcPos[1], 0.5));
  }

  // 15. Argument validation: rankOf/blockBegin/blockEnd/blockOf/faceKind throw std::out_of_range.
  expectThrow<std::out_of_range>([&] { (void)decomp.rankOf({2, 0}); });
  expectThrow<std::out_of_range>([&] { (void)decomp.blockBegin(2, 0); });
  expectThrow<std::out_of_range>([&] { (void)decomp.blockBegin(0, 3); });
  expectThrow<std::out_of_range>([&] { (void)decomp.blockEnd(0, 2); });
  expectThrow<std::out_of_range>([&] { (void)decomp.blockOf(0, 8); });
  expectThrow<std::out_of_range>([&] { (void)decomp.faceKind(0, 2, Side::LOWER); });
  expectThrow<std::out_of_range>([&] { (void)decomp.neighbourRank(0, 2, Side::UPPER); });

  return 0;
}
