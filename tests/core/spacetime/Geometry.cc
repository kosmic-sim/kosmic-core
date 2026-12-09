#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace kosmic::core::spacetime;
using kosmic::core::theory::MetricSignature;
using kosmic::core::theory::Spacetime;

using ST1D = Spacetime<1, MetricSignature::MOSTLY_PLUS>;
using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom1D = EuclideanGeometry<ST1D>;
using Geom3D = EuclideanGeometry<ST3D>;

static_assert(SpacetimeGeometry<Geom1D>);
static_assert(MetricGeometry<Geom1D>);
static_assert(SpacetimeGeometry<Geom3D>);
static_assert(MetricGeometry<Geom3D>);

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
  // 1. Periodic box L = 10: separation({1}, {9}) == {-2} and separation({9}, {1}) == {+2}.
  {
    const Geom1D box(periodicBox<1>(10.0));
    const auto d19 = box.separation(Position<1>{{1.0}}, Position<1>{{9.0}});
    const auto d91 = box.separation(Position<1>{{9.0}}, Position<1>{{1.0}});
    assert(near(d19[0], -2.0));
    assert(near(d91[0], +2.0));
  }

  // 2. Tie: separation({0}, {5}) == {-5} and separation({5}, {0}) == {+5}
  //    (antisymmetric at the tie).
  {
    const Geom1D box(periodicBox<1>(10.0));
    const auto d05 = box.separation(Position<1>{{0.0}}, Position<1>{{5.0}});
    const auto d50 = box.separation(Position<1>{{5.0}}, Position<1>{{0.0}});
    assert(near(d05[0], -5.0));
    assert(near(d50[0], +5.0));
    assert(near(d05[0], -d50[0]));
  }

  // 3. Slab (periodic x, y; bounded z): z-separation is the plain difference.
  {
    CoordinateDomain<3> dom;
    dom.lower = {0.0, 0.0, 0.0};
    dom.upper = {10.0, 10.0, 10.0};
    dom.periodic = {true, true, false};
    const Geom3D slab(dom);

    const auto d = slab.separation(Position<3>{{1.0, 9.0, 1.0}}, Position<3>{{9.0, 1.0, 9.0}});
    assert(near(d[0], -2.0));
    assert(near(d[1], +2.0));
    assert(near(d[2], +8.0));

    const auto dRev = slab.separation(Position<3>{{9.0, 1.0, 9.0}}, Position<3>{{1.0, 9.0, 1.0}});
    assert(near(dRev[2], -8.0));
  }

  // 4. wrap({-1, 11, 5}) on a periodic box L = 10 -> {9, 1, 5}; wrap({10}) == {0} (half-open).
  {
    const Geom3D box3(periodicBox<3>(10.0));
    const auto w3 = box3.wrap(Position<3>{{-1.0, 11.0, 5.0}});
    assert(near(w3[0], 9.0));
    assert(near(w3[1], 1.0));
    assert(near(w3[2], 5.0));

    const Geom1D box1(periodicBox<1>(10.0));
    const auto w1 = box1.wrap(Position<1>{{10.0}});
    assert(near(w1[0], 0.0));
  }

  // 5. contains on a bounded axis: both endpoints -> true; outside -> false.
  {
    CoordinateDomain<1> dom;
    dom.lower = {2.0};
    dom.upper = {7.0};
    dom.periodic = {false};
    const Geom1D bounded(dom);

    assert(bounded.contains(Position<1>{{2.0}}));
    assert(bounded.contains(Position<1>{{7.0}}));
    assert(bounded.contains(Position<1>{{4.5}}));
    assert(!bounded.contains(Position<1>{{1.999}}));
    assert(!bounded.contains(Position<1>{{7.001}}));
  }

  // 6. validate throws for upper <= lower, a NaN bound, and an infinite bound.
  {
    CoordinateDomain<1> eq;
    eq.lower = {5.0};
    eq.upper = {5.0};
    eq.periodic = {true};
    expectThrow<std::invalid_argument>([&] { eq.validate(); });

    CoordinateDomain<1> inv;
    inv.lower = {6.0};
    inv.upper = {5.0};
    inv.periodic = {false};
    expectThrow<std::invalid_argument>([&] { inv.validate(); });

    CoordinateDomain<1> nanBound;
    nanBound.lower = {std::numeric_limits<double>::quiet_NaN()};
    nanBound.upper = {10.0};
    nanBound.periodic = {true};
    expectThrow<std::invalid_argument>([&] { nanBound.validate(); });

    CoordinateDomain<1> infBound;
    infBound.lower = {0.0};
    infBound.upper = {std::numeric_limits<double>::infinity()};
    infBound.periodic = {false};
    expectThrow<std::invalid_argument>([&] { infBound.validate(); });
  }

  return 0;
}
