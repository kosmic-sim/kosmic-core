#pragma once

#include <Kosmic/Utils/Portability.h>

#include <array>
#include <cstdint>
#include <string_view>

/// Stateless counter-based random numbers: Philox4x32-10
/// (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3",
/// SC'11).
///
///   R = Philox(key = seed, counter = (globalIndex, stream, drawBlock))
///
/// Guarantees:
///  - decomposition independence: results depend only on (seed, global index,
///    stream, draw), never on rank, process grid or local index;
///  - traversal independence: no state, so evaluation order is irrelevant;
///  - nothing to checkpoint or synchronize;
///  - reproducibility: the algorithm and the integer-to-floating-point
///    conversions are fully specified here (no standard-library distributions).
///
/// Boundary: knows nothing about fields, lattices or initializers. Callers
/// supply the global element index and a stream identifier.
namespace kosmic::utils {

/// Stable 32-bit stream identifier from a name (FNV-1a).
/// Convenient for deriving streams from Field::name; not collision-proof.
constexpr std::uint32_t streamId(std::string_view name) {
  std::uint32_t hash = 2166136261u;
  for (char c : name) {
    hash ^= static_cast<std::uint8_t>(c);
    hash *= 16777619u;
  }
  return hash;
}

class CounterRNG {
public:
  using seed_type = std::uint64_t;
  using index_type = std::uint64_t;
  using stream_type = std::uint32_t;
  using draw_type = std::uint64_t;
  using block_type = std::array<std::uint32_t, 4>;

  /// Seed supplies the two-word Philox key: (low 32 bits, high 32 bits).
  KOSMIC_FUNCTION explicit constexpr CounterRNG(seed_type seed) noexcept
      : key0_(static_cast<std::uint32_t>(seed)),
        key1_(static_cast<std::uint32_t>(seed >> 32)) {}

  /// Raw Philox4x32-10 block for an explicit counter.
  /// Counter layout: (index low, index high, stream, block).
  KOSMIC_FUNCTION constexpr block_type block(index_type globalIndex, stream_type stream,
                                             std::uint32_t drawBlock) const noexcept {
    block_type ctr{static_cast<std::uint32_t>(globalIndex),
                   static_cast<std::uint32_t>(globalIndex >> 32),
                   stream,
                   drawBlock};
    std::uint32_t k0 = key0_;
    std::uint32_t k1 = key1_;
    for (int round = 0; round < 10; ++round) {
      ctr = philoxRound(ctr, k0, k1);
      k0 += W0;
      k1 += W1;
    }
    return ctr;
  }

  /// One 32-bit word. Draw d selects word d % 4 of block d / 4.
  /// Precondition: draw < 2^34.
  KOSMIC_FUNCTION constexpr std::uint32_t bits(index_type globalIndex, stream_type stream,
                                               draw_type draw = 0) const noexcept {
    const auto b = block(globalIndex, stream, static_cast<std::uint32_t>(draw >> 2));
    return b[static_cast<std::size_t>(draw & 3u)];
  }

  /// Uniform float in [0, 1) from the top 24 bits of bits(...).
  /// Same draw indexing and precondition as bits().
  KOSMIC_FUNCTION constexpr float uniformFloat(index_type globalIndex, stream_type stream,
                                               draw_type draw = 0) const noexcept {
    const std::uint32_t x = bits(globalIndex, stream, draw);
    return static_cast<float>(x >> 8) * 0x1.0p-24f;
  }

  /// Uniform double in [0, 1) from 53 bits of two words.
  /// Draw d uses words 2*(d % 2) and 2*(d % 2) + 1 of block d / 2:
  /// indexing is independent of bits()/uniformFloat(). Precondition: draw < 2^33.
  KOSMIC_FUNCTION constexpr double uniformDouble(index_type globalIndex, stream_type stream,
                                                 draw_type draw = 0) const noexcept {
    const auto b = block(globalIndex, stream, static_cast<std::uint32_t>(draw >> 1));
    const std::size_t w = static_cast<std::size_t>(draw & 1u) * 2;
    const std::uint64_t hi = b[w] >> 5;      // 27 bits
    const std::uint64_t lo = b[w + 1] >> 6;  // 26 bits
    return static_cast<double>((hi << 26) | lo) * 0x1.0p-53;
  }

private:
  // Philox4x32 constants (Salmon et al. 2011).
  static constexpr std::uint32_t M0 = 0xD2511F53u;
  static constexpr std::uint32_t M1 = 0xCD9E8D57u;
  static constexpr std::uint32_t W0 = 0x9E3779B9u;  // golden ratio
  static constexpr std::uint32_t W1 = 0xBB67AE85u;  // sqrt(3) - 1

  KOSMIC_FUNCTION static constexpr block_type philoxRound(const block_type& c, std::uint32_t k0,
                                                          std::uint32_t k1) noexcept {
    const std::uint64_t p0 = static_cast<std::uint64_t>(M0) * c[0];
    const std::uint64_t p1 = static_cast<std::uint64_t>(M1) * c[2];
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    return {hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0};
  }

  std::uint32_t key0_;
  std::uint32_t key1_;
};

} // namespace kosmic::utils
