#include <Kosmic/Lattice/Lattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using kosmic::core::theory::MetricSignature;
using kosmic::core::theory::Spacetime;

using Spacetime3p1 = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3 = EuclideanGeometry<Spacetime3p1>;
using Lat3 = UniformLattice<Geom3>;

// 1. StructuredLattice<UniformLattice<EuclideanGeometry<Spacetime3p1>>> holds (compile-time).
static_assert(StructuredLattice<Lat3>);

// 12. A mock lattice whose dimension differs from its geometry's fails the Lattice concept.
struct BadDimensionLattice {
  using geometry_type = Geom3; // spatialDimension == 3
  static constexpr unsigned dimension = 2;
  static constexpr IndexSpace indexSpace = IndexSpace::GLOBAL;

  const Geom3& geometry() const;
  IndexRange<IndexSpace::GLOBAL, LatticePlacement::SITE> siteSlots() const;
  IndexRange<IndexSpace::GLOBAL, LatticePlacement::LINK> linkSlots() const;
  IndexRange<IndexSpace::GLOBAL, LatticePlacement::CELL> cellSlots() const;
  std::size_t validSiteCount() const;
  std::size_t validLinkCount() const;
  std::size_t validCellCount() const;
  bool isValid(GlobalSite) const;
  bool isValid(GlobalLink) const;
  bool isValid(GlobalCell) const;
  Position<3> position(GlobalSite) const;
  Position<3> position(GlobalLink) const;
  Position<3> position(GlobalCell) const;
};
static_assert(!Lattice<BadDimensionLattice>);

// 13. Passing a GlobalLink where a GlobalSite is expected is rejected at compile time.
template <typename L, typename Idx>
concept AcceptsMulti = requires(const L& lat, Idx i) { lat.multi(i); };
template <typename L, typename Idx>
concept AcceptsNeighbour = requires(const L& lat, Idx i) { lat.neighbour(i, 0, Side::UPPER); };

static_assert(AcceptsMulti<Lat3, GlobalSite>);
static_assert(!AcceptsMulti<Lat3, GlobalLink>);
static_assert(AcceptsNeighbour<Lat3, GlobalSite>);
static_assert(!AcceptsNeighbour<Lat3, GlobalLink>);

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
  // 2. linear(multi(s)) == s for every site of a small 3x4x5 lattice.
  {
    const Geom3 geom(periodicBox<3>(12.0));
    const Lat3 lat(geom, {3, 4, 5});
    assert(lat.validSiteCount() == 60);
    for (std::size_t raw = 0; raw < lat.siteSlots().size(); ++raw) {
      const GlobalSite s{raw};
      assert(lat.linear(lat.multi(s)) == s);
    }
  }

  // 3. Periodic: neighbour(last, axis, UPPER) is the first site along that axis, and inverse.
  {
    const Geom3 geom(periodicBox<3>(12.0));
    const Lat3 lat(geom, {3, 4, 5});
    for (std::size_t a = 0; a < 3; ++a) {
      GlobalMultiIndex<3> firstM{{1, 2, 3}};
      firstM[a] = 0;
      GlobalMultiIndex<3> lastM = firstM;
      lastM[a] = lat.extents()[a] - 1;

      const GlobalSite first = lat.linear(firstM);
      const GlobalSite last = lat.linear(lastM);
      assert(lat.neighbour(last, a, Side::UPPER) == first);
      assert(lat.neighbour(first, a, Side::LOWER) == last);
    }
  }

  // 4, 5, 6, 7, 8, 10: Slab N = (4, 4, 5), periodic x, y and bounded z.
  {
    CoordinateDomain<3> dom;
    dom.lower = {1.0, 2.0, 3.0};
    dom.upper = {9.0, 10.0, 11.0};
    dom.periodic = {true, true, false};
    const Geom3 geom(dom);
    const Lat3 slab(geom, {4, 4, 5});

    // 4. isBoundary true only at z = 0 and z = N-1, never on x or y.
    for (std::size_t raw = 0; raw < slab.siteSlots().size(); ++raw) {
      const GlobalSite s{raw};
      const auto m = slab.multi(s);
      assert(!slab.isBoundary(s, 0, Side::LOWER));
      assert(!slab.isBoundary(s, 0, Side::UPPER));
      assert(!slab.isBoundary(s, 1, Side::LOWER));
      assert(!slab.isBoundary(s, 1, Side::UPPER));
      assert(slab.isBoundary(s, 2, Side::LOWER) == (m[2] == 0));
      assert(slab.isBoundary(s, 2, Side::UPPER) == (m[2] == 4));
    }

    // 5. Bounded axis: coordinate(axis, N-1) == upper;
    //    periodic axis: coordinate(axis, N-1) == upper - dx.
    assert(near(slab.coordinate(2, 4), dom.upper[2]));
    assert(near(slab.coordinate(0, 3), dom.upper[0] - slab.spacing(0)));
    assert(near(slab.coordinate(1, 3), dom.upper[1] - slab.spacing(1)));

    // 6. position(link) == site + 0.5*dx*e_axis; position(cell) == site + 0.5*dx*(1, ..., 1).
    {
      const GlobalSite s = slab.linear(GlobalMultiIndex<3>{{1, 2, 1}});
      const auto ps = slab.position(s);
      for (std::size_t a = 0; a < 3; ++a) {
        const auto pl = slab.position(slab.link(s, a));
        for (std::size_t b = 0; b < 3; ++b) {
          const double expected = ps[b] + (b == a ? 0.5 * slab.spacing(b) : 0.0);
          assert(near(pl[b], expected));
        }
      }
      const auto pc = slab.position(slab.cell(s));
      for (std::size_t b = 0; b < 3; ++b) {
        assert(near(pc[b], ps[b] + 0.5 * slab.spacing(b)));
      }
    }

    // 7. isValid(link) / isValid(cell) false exactly at upper-boundary nodes of bounded axes.
    std::size_t validLinks = 0;
    for (std::size_t raw = 0; raw < slab.linkSlots().size(); ++raw) {
      const GlobalLink k{raw};
      const GlobalSite base = slab.linkSite(k);
      const std::size_t axis = slab.linkAxis(k);
      const bool expectedValid = !(axis == 2 && slab.multi(base)[2] == 4);
      assert(slab.isValid(k) == expectedValid);
      if (slab.isValid(k)) ++validLinks;
    }

    std::size_t validCells = 0;
    for (std::size_t raw = 0; raw < slab.cellSlots().size(); ++raw) {
      const GlobalCell c{raw};
      const GlobalSite base = slab.cellSite(c);
      const bool expectedValid = (slab.multi(base)[2] != 4);
      assert(slab.isValid(c) == expectedValid);
      if (slab.isValid(c)) ++validCells;
    }

    // 8. Slab N = (4, 4, 5), bounded z: validLinkCount == 224, linkSlots().size() == 240.
    assert(slab.validLinkCount() == 224);
    assert(slab.linkSlots().size() == 240);

    // 10. Number of slots with isValid == true equals validLinkCount (and likewise for cells).
    assert(validLinks == slab.validLinkCount());
    assert(validCells == slab.validCellCount());
  }

  // 9. Fully bounded N = (3, 3, 3): validCellCount == 8, cellSlots().size() == 27.
  {
    CoordinateDomain<3> dom;
    dom.lower = {0.0, 0.0, 0.0};
    dom.upper = {2.0, 2.0, 2.0};
    dom.periodic = {false, false, false};
    const Geom3 geom(dom);
    const Lat3 bounded(geom, {3, 3, 3});

    assert(bounded.validCellCount() == 8);
    assert(bounded.cellSlots().size() == 27);

    std::size_t validCells = 0;
    for (std::size_t raw = 0; raw < bounded.cellSlots().size(); ++raw) {
      const GlobalCell c{raw};
      const auto m = bounded.multi(bounded.cellSite(c));
      const bool expected = (m[0] < 2 && m[1] < 2 && m[2] < 2);
      assert(bounded.isValid(c) == expected);
      if (bounded.isValid(c)) ++validCells;
    }
    assert(validCells == bounded.validCellCount());
  }

  // 11. Overflow: extents near sqrt(SIZE_MAX) per axis throw std::overflow_error.
  {
    const Geom3 geom(periodicBox<3>(1.0));
    const std::size_t big = std::size_t{1} << (sizeof(std::size_t) * 4); // sqrt(SIZE_MAX + 1)
    expectThrow<std::overflow_error>([&] { (void)Lat3(geom, {big, big, 1}); });
  }

  return 0;
}
