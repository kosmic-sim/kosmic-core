#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Utils/CounterRNG.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

using kosmic::utils::CounterRNG;
using kosmic::utils::streamId;

// 6. streamId("phi") != streamId("chi") (compile-time).
static_assert(streamId("phi") != streamId("chi"));

// 1. Known-answer tests against Random123 philox4x32_10 reference vectors
//    (checked at compile time and runtime).
constexpr auto katZero = CounterRNG(0ULL).block(0ULL, 0u, 0u);
static_assert(katZero == CounterRNG::block_type{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u});

constexpr auto katPi = CounterRNG(0x299f31d0a4093822ULL)
                           .block(0x85a308d3243f6a88ULL, 0x13198a2eu, 0x03707344u);
static_assert(katPi == CounterRNG::block_type{0xd16cfe09u, 0x94fdccebU, 0x5001e420u, 0x24126ea1u});

int main() {
  // 1. Runtime verification of Random123 philox4x32_10 reference vectors.
  {
    const CounterRNG rngZero(0ULL);
    const auto b0 = rngZero.block(0ULL, 0u, 0u);
    assert((b0 == CounterRNG::block_type{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}));

    const CounterRNG rngPi(0x299f31d0a4093822ULL);
    const auto b1 = rngPi.block(0x85a308d3243f6a88ULL, 0x13198a2eu, 0x03707344u);
    assert((b1 == CounterRNG::block_type{0xd16cfe09u, 0x94fdccebU, 0x5001e420u, 0x24126ea1u}));
  }

  // 2. bits(i, s, d) == block(i, s, d / 4)[d % 4] for d in [0, 16).
  {
    const CounterRNG rng(0x123456789abcdef0ULL);
    const std::uint64_t idx = 42;
    const std::uint32_t stream = streamId("phi");
    for (std::uint64_t d = 0; d < 16; ++d) {
      const auto blk = rng.block(idx, stream, static_cast<std::uint32_t>(d / 4));
      assert(rng.bits(idx, stream, d) == blk[static_cast<std::size_t>(d % 4)]);
    }
  }

  // 3. uniformFloat and uniformDouble lie in [0, 1); mean ~ 0.5, variance ~ 1/12.
  {
    const CounterRNG rng(0xdeadbeefcafebabeULL);
    const std::uint32_t stream = streamId("uniform");
    constexpr std::size_t N = 200000;

    double sumF = 0.0, sumSqF = 0.0;
    double sumD = 0.0, sumSqD = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const float uf = rng.uniformFloat(i, stream, 0);
      assert(uf >= 0.0f && uf < 1.0f);
      const double df = static_cast<double>(uf);
      sumF += df;
      sumSqF += df * df;

      const double ud = rng.uniformDouble(i, stream, 0);
      assert(ud >= 0.0 && ud < 1.0);
      sumD += ud;
      sumSqD += ud * ud;
    }

    const double meanF = sumF / static_cast<double>(N);
    const double varF = sumSqF / static_cast<double>(N) - meanF * meanF;
    const double meanD = sumD / static_cast<double>(N);
    const double varD = sumSqD / static_cast<double>(N) - meanD * meanD;

    assert(std::fabs(meanF - 0.5) < 5e-3);
    assert(std::fabs(varF - (1.0 / 12.0)) < 5e-3);
    assert(std::fabs(meanD - 0.5) < 5e-3);
    assert(std::fabs(varD - (1.0 / 12.0)) < 5e-3);
  }

  // 4. Different streams at the same (index, draw block) produce different full blocks.
  {
    const CounterRNG rng(0xabcdef0123456789ULL);
    const auto bPhi = rng.block(17, streamId("phi"), 3);
    const auto bChi = rng.block(17, streamId("chi"), 3);
    assert(bPhi != bChi);
  }

  // 5. Decomposition independence: a field filled on a 1-rank and an N-rank
  //    decomposition (ranks simulated via LocalLattice), keyed by toGlobal(),
  //    has identical owned values.
  {
    using namespace kosmic::core::configuration;
    using namespace kosmic::core::execution;
    using namespace kosmic::core::lattice;
    using namespace kosmic::core::spacetime;
    using namespace kosmic::core::theory;

    using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
    using Geom3D = EuclideanGeometry<ST3D>;
    using Lat3D = UniformLattice<Geom3D>;
    using Phi = Field<"phi", LatticePlacement::SITE, double>;

    const Geom3D geom(periodicBox<3>(8.0));
    const Lat3D global(geom, {8, 6, 4});
    const SerialBackend backend;

    const CounterRNG rng(0xfeedface12345678ULL);
    const std::uint32_t stream = streamId(Phi::name);

    // 1-rank reference
    const Decomposition<Lat3D> decomp1(global, {1, 1, 1}, {1, 1, 1});
    const auto local1 = decomp1.local(0);
    FieldStorage<Phi, LocalLattice<Lat3D>, SerialBackend> field1(backend, local1);
    forEachOwnedElement<LatticePlacement::SITE>(backend, local1, [&](LocalSite s) {
      const auto g = local1.toGlobal(s);
      assert(g.present);
      field1(s) = rng.uniformDouble(g.index.value, stream, 0);
    });

    std::vector<double> refValues(global.validSiteCount(), 0.0);
    forEachOwnedElement<LatticePlacement::SITE>(backend, local1, [&](LocalSite s) {
      refValues[local1.toGlobal(s).index.value] = field1(s);
    });

    // N-rank decomposition (2 x 3 x 2 = 12 ranks)
    const Decomposition<Lat3D> decompN(global, {2, 3, 2}, {1, 1, 1});
    std::vector<bool> seen(global.validSiteCount(), false);
    for (std::size_t r = 0; r < decompN.rankCount(); ++r) {
      const auto localR = decompN.local(r);
      FieldStorage<Phi, LocalLattice<Lat3D>, SerialBackend> fieldR(backend, localR);
      forEachOwnedElement<LatticePlacement::SITE>(backend, localR, [&](LocalSite s) {
        const auto g = localR.toGlobal(s);
        assert(g.present);
        fieldR(s) = rng.uniformDouble(g.index.value, stream, 0);
      });
      forEachOwnedElement<LatticePlacement::SITE>(backend, localR, [&](LocalSite s) {
        const std::size_t gi = localR.toGlobal(s).index.value;
        assert(!seen[gi]);
        seen[gi] = true;
        assert(fieldR(s) == refValues[gi]);
      });
    }
    for (bool v : seen) assert(v);
  }

  return 0;
}
