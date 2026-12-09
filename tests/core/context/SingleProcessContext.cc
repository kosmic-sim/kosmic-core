#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/Evolver.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/SeparableHamiltonianLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>

using namespace kosmic::core::configuration;
using namespace kosmic::core::context;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::operators;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

// Counting execution policy to verify zero writes / single fill per synchronize call.
struct CountingExec {
  inline static std::size_t parallelForCalls = 0;

  template <typename F>
  void parallelFor(kosmic::core::utils::Range r, F&& f) const {
    ++parallelForCalls;
    for (std::size_t i = r.begin; i < r.end; ++i) f(i);
  }

  template <typename F>
  double parallelSum(kosmic::core::utils::Range r, F&& f) const {
    double acc = 0.0;
    for (std::size_t i = r.begin; i < r.end; ++i) acc += f(i);
    return acc;
  }

  void fence() const {}
};

template <>
struct kosmic::core::execution::Accessible<CountingExec, kosmic::core::execution::HostMemory>
    : std::true_type {};

// Multi-rank mock distribution to test SingleProcessContext constructor rejection (case 11).
struct FakeMultiRankDist {
  int rank() const { return 0; }
  int size() const { return 2; }
  double allReduceSum(double x) const { return x; }
  double allReduceMax(double x) const { return x; }
  void barrier() const {}
};

namespace {

using LocalHomogeneous = Index<IndexSpace::LOCAL, LatticePlacement::HOMOGENEOUS>;

static_assert(ExecutionPolicy<CountingExec>);
static_assert(DistributionPolicy<FakeMultiRankDist>);

using CountingBackend = Backend<CountingExec, HostMemory, SingleProcess>;
using MultiRankBackend = Backend<SerialExecution, HostMemory, FakeMultiRankDist>;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;
using Local2D = LocalLattice<Lat2D>;

using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3D = EuclideanGeometry<ST3D>;
using Lat3D = UniformLattice<Geom3D>;
using Local3D = LocalLattice<Lat3D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;
using LinkA = Field<"A", LatticePlacement::LINK, double>;
using HomH = Field<"H", LatticePlacement::HOMOGENEOUS, double>;

struct ScalarParams {
  double mass2 = 0.5;
};

using FullSector = Sector<"full", FieldSet<Phi, Pi, LinkA, HomH>,
                          ConjugateSet<Conjugate<Phi, Pi>>, ScalarParams>;

// 10. hostRead compiles for HOMOGENEOUS storage and does not compile for SITE/LINK/CELL storage.
template <typename Ctx, typename Storage>
concept HasHostRead = requires(const Ctx& ctx, const Storage& s) { ctx.hostRead(s); };

static_assert(HasHostRead<SerialContext<3>, FieldStorage<HomH, Local3D, SerialBackend>>);
static_assert(!HasHostRead<SerialContext<3>, FieldStorage<Phi, Local3D, SerialBackend>>);
static_assert(!HasHostRead<SerialContext<3>, FieldStorage<LinkA, Local3D, SerialBackend>>);

// Free scalar drift/kick laws parameterized by Config so the exact same physics runs on
// UniformLattice (NoSynchronization) and LocalLattice (SerialContext).
template <typename ConfigT>
struct FreeScalarDrift {
  using reads = ReadSet<Reads<FullSector, Pi, Point>>;
  using writes = WriteSet<AccumulatesCoordinate<FullSector, Phi>>;

  template <typename Context>
  void drift(Context&, ConfigT& cfg, double scale) const {
    const auto phi = cfg.template field<FullSector, Phi>();
    const auto pi = cfg.template field<FullSector, Pi>();
    const SerialBackend b;
    if constexpr (OwnershipLattice<typename ConfigT::lattice_type>) {
      forEachOwnedElement<LatticePlacement::SITE>(b, cfg.lattice(), [phi, pi, scale](LocalSite s) {
        phi(s) += scale * pi(s);
      });
    } else {
      forEachElement<LatticePlacement::SITE>(b, cfg.lattice(), [phi, pi, scale](GlobalSite s) {
        phi(s) += scale * pi(s);
      });
    }
  }
};

template <typename ConfigT>
struct FreeScalarKick {
  using reads = ReadSet<Reads<FullSector, Phi, Laplacian2::footprint>>;
  using writes = WriteSet<AccumulatesMomentum<FullSector, Pi>>;

  template <typename Context>
  void kick(Context&, ConfigT& cfg, double scale) const {
    const auto phi = cfg.template field<FullSector, Phi>();
    const auto pi = cfg.template field<FullSector, Pi>();
    const auto& l = cfg.lattice();
    const auto sg = stencilGeometry(l);
    const double m2 = cfg.template sector<FullSector>().parameters.mass2;
    const SerialBackend b;
    if constexpr (OwnershipLattice<typename ConfigT::lattice_type>) {
      forEachOwnedElement<LatticePlacement::SITE>(b, l, [l, sg, phi, pi, m2, scale](LocalSite s) {
        const double lap = Laplacian2::apply(l, sg, phi, s);
        pi(s) += scale * (lap - m2 * phi(s));
      });
    } else {
      forEachElement<LatticePlacement::SITE>(b, l, [l, sg, phi, pi, m2, scale](GlobalSite s) {
        const double lap = Laplacian2::apply(l, sg, phi, s);
        pi(s) += scale * (lap - m2 * phi(s));
      });
    }
  }
};

double siteValue3D(std::size_t ix, std::size_t iy, std::size_t iz) {
  return 100.0 * static_cast<double>(ix) + 10.0 * static_cast<double>(iy) + static_cast<double>(iz) + 1.0;
}

double linkValue3D(std::size_t ix, std::size_t iy, std::size_t iz, std::size_t axis) {
  return 1000.0 * static_cast<double>(axis + 1) + siteValue3D(ix, iy, iz);
}

template <typename Exc, typename Fn>
void expectThrow(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

} // namespace

int main() {
  // 1 & 2. Periodic box, SITE field (Box<1>) and LINK field:
  //        every ghost (faces, edges, corners) equals owned value at wrapped position.
  {
    const Geom3D geom(periodicBox<3>(4.0));
    const Lat3D global(geom, {4, 5, 6});
    const Decomposition<Lat3D> decomp(global, {1, 1, 1}, {1, 1, 1});
    const auto local = decomp.local(0);

    SerialContext<3> ctx(SerialBackend{});
    using Cfg3 = FieldConfiguration<Local3D, SerialBackend, FullSector>;
    Cfg3 cfg(ctx.backend(), local);

    const auto phi = cfg.field<FullSector, Phi>();
    const auto linkA = cfg.field<FullSector, LinkA>();

    forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), local, [&](LocalSite s) {
      const auto gm = global.multi(local.toGlobal(s).index);
      phi(s) = siteValue3D(gm[0], gm[1], gm[2]);
    });
    forEachOwnedElement<LatticePlacement::LINK>(ctx.backend(), local, [&](LocalLink k) {
      const auto gk = local.toGlobal(k).index;
      const auto gm = global.multi(global.linkSite(gk));
      linkA(k) = linkValue3D(gm[0], gm[1], gm[2], global.linkAxis(gk));
    });

    using ReadBoxAndLink = ReadSet<Reads<FullSector, Phi, Box<1>>,
                                   Reads<FullSector, LinkA, Box<1>>>;
    ctx.synchronize<ReadBoxAndLink>(cfg);

    // Check every local site (owned + faces + edges + corners)
    for (std::size_t raw = 0; raw < local.siteSlots().size(); ++raw) {
      const LocalSite ls{raw};
      const auto gs = local.toGlobal(ls);
      assert(gs.present);
      const auto gm = global.multi(gs.index);
      assert(phi(ls) == siteValue3D(gm[0], gm[1], gm[2]));
    }
    // Check every local link
    for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      const auto gk = local.toGlobal(lk);
      assert(gk.present);
      const auto gm = global.multi(global.linkSite(gk.index));
      assert(linkA(lk) == linkValue3D(gm[0], gm[1], gm[2], global.linkAxis(gk.index)));
    }
  }

  // 3. Slab (bounded z) with each policy: ghost values at depth 1 and 2 match
  //    ZERO_GRADIENT, REFLECT_EVEN, REFLECT_ODD, DIRICHLET.
  {
    CoordinateDomain<2> dom;
    dom.lower = {0.0, 0.0};
    dom.upper = {4.0, 5.0};
    dom.periodic = {true, false};
    const Geom2D geom(dom);
    const Lat2D global(geom, {4, 6}); // N_z = 6 > ghost width 2
    const Decomposition<Lat2D> decomp(global, {1, 1}, {1, 2});
    const auto local = decomp.local(0);

    using Cfg2 = FieldConfiguration<Local2D, SerialBackend, FullSector>;
    using ReadPhi = ReadSet<Reads<FullSector, Phi, Box<2>>>;

    const auto runPolicy = [&](BoundaryPolicy pol) {
      BoundaryPolicies<2> policies{};
      policies[1][0] = pol;
      policies[1][1] = pol;
      SerialContext<2> ctx(SerialBackend{}, policies);
      Cfg2 cfg(ctx.backend(), local);
      const auto phi = cfg.field<FullSector, Phi>();

      forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), local, [&](LocalSite s) {
        const auto gm = global.multi(local.toGlobal(s).index);
        phi(s) = 10.0 * static_cast<double>(gm[0] + 1) + static_cast<double>(gm[1] + 1);
      });
      ctx.synchronize<ReadPhi>(cfg);

      // Owned indices on axis 1 are [2, 8): lower boundary at j=2, upper at j=7.
      // Lower ghosts: j=1 (depth 1), j=0 (depth 2).
      // Upper ghosts: j=8 (depth 1), j=9 (depth 2).
      for (std::size_t ix = 0; ix < 4; ++ix) {
        const std::size_t lx = ix + 1;
        const auto at = [&](std::size_t ly) { return phi(local.linear(LocalMultiIndex<2>{{lx, ly}})); };
        for (std::size_t depth = 1; depth <= 2; ++depth) {
          const double gLo = at(2 - depth);
          const double gHi = at(7 + depth);
          if (pol.kind == BoundaryKind::ZERO_GRADIENT) {
            assert(gLo == at(2));
            assert(gHi == at(7));
          } else if (pol.kind == BoundaryKind::REFLECT_EVEN) {
            assert(gLo == at(2 + depth));
            assert(gHi == at(7 - depth));
          } else if (pol.kind == BoundaryKind::REFLECT_ODD) {
            assert(gLo == -at(2 + depth));
            assert(gHi == -at(7 - depth));
          } else if (pol.kind == BoundaryKind::DIRICHLET) {
            assert(gLo == pol.value);
            assert(gHi == pol.value);
          }
        }
      }
    };

    runPolicy(BoundaryPolicy{BoundaryKind::ZERO_GRADIENT, 0.0});
    runPolicy(BoundaryPolicy{BoundaryKind::REFLECT_EVEN, 0.0});
    runPolicy(BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0});
    runPolicy(BoundaryPolicy{BoundaryKind::DIRICHLET, -7.25});

    // 4. Mixed corner (periodic x, bounded z, REFLECT_ODD):
    //    corner ghost = -(owned value at wrapped x, mirrored z).
    {
      BoundaryPolicies<2> policies{};
      policies[1][0] = BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0};
      policies[1][1] = BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0};
      SerialContext<2> ctx(SerialBackend{}, policies);
      Cfg2 cfg(ctx.backend(), local);
      const auto phi = cfg.field<FullSector, Phi>();

      forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), local, [&](LocalSite s) {
        const auto gm = global.multi(local.toGlobal(s).index);
        phi(s) = 10.0 * static_cast<double>(gm[0] + 1) + static_cast<double>(gm[1] + 1);
      });
      ctx.synchronize<ReadPhi>(cfg);

      // Corner (lx=0, ly=1): wrapped x -> ix=3 (lx=4), mirrored z depth 1 from edge ly=2 -> ly=3.
      const double corner = phi(local.linear(LocalMultiIndex<2>{{0, 1}}));
      const double mirroredWrapped = phi(local.linear(LocalMultiIndex<2>{{4, 3}}));
      assert(corner == -mirroredWrapped);
    }

    // 5. Physical face with UNSPECIFIED policy: synchronize throws std::invalid_argument.
    {
      SerialContext<2> ctx(SerialBackend{}, BoundaryPolicies<2>{});
      Cfg2 cfg(ctx.backend(), local);
      expectThrow<std::invalid_argument>([&] { ctx.synchronize<ReadPhi>(cfg); });
    }

    // 6. LINK field on a lattice with a physical face: throws std::logic_error.
    {
      BoundaryPolicies<2> policies = uniformBoundary<2>(BoundaryPolicy{BoundaryKind::ZERO_GRADIENT, 0.0});
      SerialContext<2> ctx(SerialBackend{}, policies);
      Cfg2 cfg(ctx.backend(), local);
      using ReadLink = ReadSet<Reads<FullSector, LinkA, Star<1>>>;
      expectThrow<std::logic_error>([&] { ctx.synchronize<ReadLink>(cfg); });
    }
  }

  // 7. Reflection with ghost width >= owned extent along that axis: throws.
  {
    CoordinateDomain<2> dom;
    dom.lower = {0.0, 0.0};
    dom.upper = {4.0, 2.0};
    dom.periodic = {true, false};
    const Geom2D geom(dom);
    const Lat2D global(geom, {4, 2}); // owned extent on axis 1 is 2; ghost width 2 == owned extent
    const Decomposition<Lat2D> decomp(global, {1, 1}, {1, 2});
    const auto local = decomp.local(0);

    BoundaryPolicies<2> policies{};
    policies[1][0] = BoundaryPolicy{BoundaryKind::REFLECT_EVEN, 0.0};
    policies[1][1] = BoundaryPolicy{BoundaryKind::REFLECT_EVEN, 0.0};
    SerialContext<2> ctx(SerialBackend{}, policies);
    FieldConfiguration<Local2D, SerialBackend, FullSector> cfg(ctx.backend(), local);
    using ReadPhi = ReadSet<Reads<FullSector, Phi, Star<2>>>;
    expectThrow<std::invalid_argument>([&] { ctx.synchronize<ReadPhi>(cfg); });
  }

  // 8 & 9. Only Point reads (or only HOMOGENEOUS fields): no slot is written (0 parallelFor calls).
  //        A field read twice with different footprints is filled once per call.
  {
    const Geom2D geom(periodicBox<2>(4.0));
    const Lat2D global(geom, {4, 4});
    const Decomposition<Lat2D> decomp(global, {1, 1}, {1, 1});
    const auto local = decomp.local(0);

    SingleProcessContext<CountingBackend, 2> ctx(CountingBackend{});
    FieldConfiguration<Local2D, CountingBackend, FullSector> cfg(ctx.backend(), local);

    // 8. Point reads and HOMOGENEOUS reads -> 0 parallelFor calls.
    CountingExec::parallelForCalls = 0;
    using PointAndHomReads = ReadSet<Reads<FullSector, Phi, Point>,
                                     Reads<FullSector, HomH, Star<1>>>;
    ctx.synchronize<PointAndHomReads>(cfg);
    assert(CountingExec::parallelForCalls == 0);

    // 9. Same field read twice with Star<1> and Box<1> -> filled once (4 face slabs in 2D).
    CountingExec::parallelForCalls = 0;
    using SingleRead = ReadSet<Reads<FullSector, Phi, Box<1>>>;
    ctx.synchronize<SingleRead>(cfg);
    const std::size_t callsOnce = CountingExec::parallelForCalls;
    assert(callsOnce > 0);

    CountingExec::parallelForCalls = 0;
    using DuplicateRead = ReadSet<Reads<FullSector, Phi, Star<1>>,
                                  Reads<FullSector, Phi, Box<1>>>;
    ctx.synchronize<DuplicateRead>(cfg);
    assert(CountingExec::parallelForCalls == callsOnce);
  }

  // 10. hostRead of a homogeneous field returns its slot value.
  {
    const Geom3D geom(periodicBox<3>(4.0));
    const Lat3D global(geom, {4, 4, 4});
    const Decomposition<Lat3D> decomp(global, {1, 1, 1}, {1, 1, 1});
    const auto local = decomp.local(0);

    SerialContext<3> ctx(SerialBackend{});
    FieldConfiguration<Local3D, SerialBackend, FullSector> cfg(ctx.backend(), local);
    cfg.field<FullSector, HomH>()(LocalHomogeneous{0}) = 2.718281828;
    assert(ctx.hostRead(cfg.field<FullSector, HomH>()) == 2.718281828);
  }

  // 11. Constructing with a backend whose distribution size != 1 throws.
  {
    expectThrow<std::invalid_argument>([&] {
      (void)SingleProcessContext<MultiRankBackend, 3>(MultiRankBackend{});
    });
  }

  // 12. End to end: leapfrog on a free scalar with Star<1> kick on a LocalLattice
  //     with SerialContext matches the same run on a UniformLattice with NoSynchronization
  //     bit for bit.
  {
    const Geom3D geom(periodicBox<3>(6.0));
    const Lat3D global(geom, {6, 6, 6});
    const Decomposition<Lat3D> decomp(global, {1, 1, 1}, {1, 1, 1});
    const auto local = decomp.local(0);

    SerialBackend backend;
    using GlobalCfg = FieldConfiguration<Lat3D, SerialBackend, FullSector>;
    using LocalCfg = FieldConfiguration<Local3D, SerialBackend, FullSector>;

    GlobalCfg gCfg(backend, global, Clock{.t = 0.0, .dt = 0.05});
    LocalCfg lCfg(backend, local, Clock{.t = 0.0, .dt = 0.05});
    gCfg.sector<FullSector>().parameters.mass2 = 0.75;
    lCfg.sector<FullSector>().parameters.mass2 = 0.75;

    // Identical non-trivial initial condition on both lattices.
    for (std::size_t raw = 0; raw < global.siteSlots().size(); ++raw) {
      const GlobalSite gs{raw};
      const auto pos = global.position(gs);
      const double phi0 = std::sin(pos[0]) * std::cos(pos[1]) + 0.3 * std::sin(pos[2]);
      const double pi0 = 0.2 * std::cos(pos[0] + pos[2]);
      gCfg.field<FullSector, Phi>()(gs) = phi0;
      gCfg.field<FullSector, Pi>()(gs) = pi0;

      const auto ls = local.toLocal(gs);
      assert(ls.presence == LocalPresence::OWNED);
      lCfg.field<FullSector, Phi>()(ls.index) = phi0;
      lCfg.field<FullSector, Pi>()(ls.index) = pi0;
    }

    using GlobalLaw = LawSum<FreeScalarDrift<GlobalCfg>, FreeScalarKick<GlobalCfg>>;
    using LocalLaw = LawSum<FreeScalarDrift<LocalCfg>, FreeScalarKick<LocalCfg>>;

    LeapfrogEvolver<GlobalCfg, GlobalLaw, MinkowskiBackground> gEv(
        GlobalLaw{{FreeScalarDrift<GlobalCfg>{}, FreeScalarKick<GlobalCfg>{}}}, MinkowskiBackground{});
    LeapfrogEvolver<LocalCfg, LocalLaw, MinkowskiBackground> lEv(
        LocalLaw{{FreeScalarDrift<LocalCfg>{}, FreeScalarKick<LocalCfg>{}}}, MinkowskiBackground{});

    NoSynchronization noSyncCtx;
    SerialContext<3> serialCtx(backend);

    for (int step = 0; step < 25; ++step) {
      gEv.apply(noSyncCtx, gCfg);
      lEv.apply(serialCtx, lCfg);
    }

    for (std::size_t raw = 0; raw < global.siteSlots().size(); ++raw) {
      const GlobalSite gs{raw};
      const LocalSite ls = local.toLocal(gs).index;
      assert((lCfg.field<FullSector, Phi>()(ls) == gCfg.field<FullSector, Phi>()(gs)));
      assert((lCfg.field<FullSector, Pi>()(ls) == gCfg.field<FullSector, Pi>()(gs)));
    }
  }

  return 0;
}
