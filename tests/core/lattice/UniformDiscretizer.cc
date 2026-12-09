#include <Kosmic/Lattice/Discretizer.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>

#include <cassert>
#include <cmath>
#include <stdexcept>

using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using kosmic::core::strategy::NullContext;
using kosmic::core::theory::MetricSignature;
using kosmic::core::theory::Spacetime;

using Spacetime3 = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geometry3 = EuclideanGeometry<Spacetime3>;

// 1. DiscretizerStrategy<UniformDiscretizer<Geometry3>> holds (compile-time).
static_assert(DiscretizerStrategy<UniformDiscretizer<Geometry3>>);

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
  UniformDiscretizer<Geometry3> disc;
  NullContext ctx;

  // 2. Periodic box L = 64, N = 128: spacing 0.5 on all axes.
  {
    const Geometry3 geom(periodicBox<3>(64.0));
    const auto lat = disc.apply(ctx, Discretization<Geometry3, UniformParameters<3>>{
                                         geom, UniformParameters<3>{{128, 128, 128}}});
    for (std::size_t a = 0; a < 3; ++a) {
      assert(near(lat.spacing(a), 0.5));
    }
  }

  // 3. Slab with bounded z, N = 65 over [0, 64]: spacing(2) == 1.0, coordinate(2, 64) == 64.
  {
    CoordinateDomain<3> dom;
    dom.lower = {0.0, 0.0, 0.0};
    dom.upper = {64.0, 64.0, 64.0};
    dom.periodic = {true, true, false};
    const Geometry3 geom(dom);

    const auto lat = disc.apply(ctx, Discretization<Geometry3, UniformParameters<3>>{
                                         geom, UniformParameters<3>{{32, 32, 65}}});
    assert(near(lat.spacing(2), 1.0));
    assert(near(lat.coordinate(2, 64), 64.0));

    // 5. Output geometry equals input geometry (bounds and periodicity preserved).
    const auto& outDom = lat.geometry().domain();
    assert(outDom.lower == dom.lower);
    assert(outDom.upper == dom.upper);
    assert(outDom.periodic == dom.periodic);
  }

  // 4. A bounded axis with N = 1 throws std::invalid_argument.
  {
    CoordinateDomain<3> dom;
    dom.lower = {0.0, 0.0, 0.0};
    dom.upper = {10.0, 10.0, 10.0};
    dom.periodic = {true, true, false};
    const Geometry3 geom(dom);

    expectThrow<std::invalid_argument>([&] {
      (void)disc.apply(ctx, Discretization<Geometry3, UniformParameters<3>>{
                                geom, UniformParameters<3>{{4, 4, 1}}});
    });
  }

  return 0;
}
