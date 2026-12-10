#pragma once

#include <Kosmic/Configuration/Clock.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Serialization/ConfigurationVisit.h>
#include <Kosmic/Serialization/MetadataTree.h>
#include <Kosmic/Strategy/Strategy.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace kosmic::core::serialization {

inline constexpr std::uint32_t recordVersion = 1u;

struct StrategyState {
  std::string name;
  std::uint32_t version = 1u;
  std::vector<std::byte> bytes;
};

template <strategy::PersistentStrategy S>
StrategyState captureStrategyState(const S &s) {
  StrategyState st;
  st.name = std::string(S::stateName);
  st.version = S::stateVersion;
  s.saveState(st.bytes);
  return st;
}

template <strategy::PersistentStrategy S>
void restoreStrategyState(S &s, const StrategyState &st) {
  if (st.name != std::string_view(S::stateName))
    throw std::invalid_argument("strategy state mismatch: expected '" + std::string(S::stateName) +
                                "', got '" + st.name + "'");
  if (st.version != S::stateVersion)
    throw std::invalid_argument("strategy state version mismatch for '" + st.name + "'");
  s.loadState(st.bytes);
}

template <typename P>
concept MetadataSerializable = requires(const P &cp, P &p, MetadataTree &t, const MetadataTree &ct) {
  cp.toMetadata(t);
  p.fromMetadata(ct);
};

template <typename P>
inline constexpr bool storableParameters = MetadataSerializable<P> || std::is_empty_v<P>;

template <typename P> MetadataTree parametersMetadata(const P &p) {
  static_assert(storableParameters<P>,
                "sector parameters must provide toMetadata/fromMetadata or be an empty struct");
  MetadataTree t;
  if constexpr (MetadataSerializable<P>) p.toMetadata(t);
  return t;
}

template <typename P> void parametersFromMetadata(P &p, const MetadataTree &t) {
  static_assert(storableParameters<P>,
                "sector parameters must provide toMetadata/fromMetadata or be an empty struct");
  if constexpr (MetadataSerializable<P>) p.fromMetadata(t);
}

inline MetadataTree clockMetadata(const configuration::Clock &c) {
  MetadataTree t;
  t.set("t", c.t);
  t.set("dt", c.dt);
  t.set("a", c.a);
  t.set("aDot", c.aDot);
  t.set("step", c.step);
  return t;
}

inline configuration::Clock clockFromMetadata(const MetadataTree &t) {
  configuration::Clock c;
  c.t = t.require<double>("t");
  c.dt = t.require<double>("dt");
  c.a = t.require<double>("a");
  c.aDot = t.require<double>("aDot");
  c.step = t.require<std::uint64_t>("step");
  return c;
}

namespace detail {

template <typename Container> std::vector<std::int64_t> toInt64Vector(const Container &c) {
  std::vector<std::int64_t> out;
  out.reserve(c.size());
  for (auto v : c) {
    if (!std::in_range<std::int64_t>(v))
      throw std::overflow_error("decomposition metadata: value does not fit in int64");
    out.push_back(static_cast<std::int64_t>(v));
  }
  return out;
}

template <unsigned D, typename T>
std::array<T, D> toArray(const std::vector<std::int64_t> &v, const char *what) {
  if (v.size() != D)
    throw std::invalid_argument(std::string("decomposition metadata: wrong length of ") + what);
  std::array<T, D> out{};
  for (std::size_t i = 0; i < D; ++i) {
    if (!std::in_range<T>(v[i]))
      throw std::invalid_argument(std::string("decomposition metadata: value out of range in ") + what);
    out[i] = static_cast<T>(v[i]);
  }
  return out;
}

} // namespace detail

template <unsigned D>
MetadataTree decompositionMetadata(const lattice::DecompositionMetadata<D> &m) {
  MetadataTree t;
  t.set("globalExtents", detail::toInt64Vector(m.globalExtents));
  t.set("domainLower", std::vector<double>(m.domainLower.begin(), m.domainLower.end()));
  t.set("domainUpper", std::vector<double>(m.domainUpper.begin(), m.domainUpper.end()));
  std::vector<std::int64_t> periodic;
  for (bool p : m.periodic) periodic.push_back(p ? 1 : 0);
  t.set("periodic", std::move(periodic));
  t.set("processGrid", detail::toInt64Vector(m.processGrid));
  t.set("rankCoordinate", detail::toInt64Vector(m.rankCoordinate));
  t.set("ghostWidth", detail::toInt64Vector(m.ghostWidth));
  return t;
}

template <unsigned D>
lattice::DecompositionMetadata<D> decompositionFromMetadata(const MetadataTree &t) {
  lattice::DecompositionMetadata<D> m;
  m.globalExtents = detail::toArray<D, std::size_t>(
      t.require<std::vector<std::int64_t>>("globalExtents"), "globalExtents");
  const auto lower = t.require<std::vector<double>>("domainLower");
  const auto upper = t.require<std::vector<double>>("domainUpper");
  if (lower.size() != D || upper.size() != D)
    throw std::invalid_argument("decomposition metadata: wrong length of domain bounds");
  for (std::size_t i = 0; i < D; ++i) {
    m.domainLower[i] = lower[i];
    m.domainUpper[i] = upper[i];
  }
  const auto periodic = t.require<std::vector<std::int64_t>>("periodic");
  if (periodic.size() != D)
    throw std::invalid_argument("decomposition metadata: wrong length of periodic");
  for (std::size_t i = 0; i < D; ++i) m.periodic[i] = periodic[i] != 0;
  m.processGrid =
      detail::toArray<D, std::size_t>(t.require<std::vector<std::int64_t>>("processGrid"), "processGrid");
  m.rankCoordinate = detail::toArray<D, std::size_t>(
      t.require<std::vector<std::int64_t>>("rankCoordinate"), "rankCoordinate");
  m.ghostWidth =
      detail::toArray<D, std::size_t>(t.require<std::vector<std::int64_t>>("ghostWidth"), "ghostWidth");
  return m;
}

template <unsigned D>
void verifyDecomposition(const lattice::DecompositionMetadata<D> &expected,
                         const lattice::DecompositionMetadata<D> &found) {
  const auto check = [](bool same, const char *what) {
    if (!same)
      throw std::invalid_argument(std::string("checkpoint incompatible: ") + what + " differ");
  };
  check(expected.globalExtents == found.globalExtents, "global extents");
  check(expected.domainLower == found.domainLower, "domain lower bounds");
  check(expected.domainUpper == found.domainUpper, "domain upper bounds");
  check(expected.periodic == found.periodic, "periodicity");
  check(expected.processGrid == found.processGrid, "process grids");
  check(expected.rankCoordinate == found.rankCoordinate, "rank coordinates");
}

struct CheckpointRecord {
  MetadataTree metadata;
  std::vector<StrategyState> strategyStates;
};

template <typename Config, unsigned D>
CheckpointRecord captureRecord(const Config &config,
                               const lattice::DecompositionMetadata<D> &decomposition,
                               std::size_t stageIndex, std::string_view stageName,
                               std::vector<StrategyState> strategyStates = {}) {
  CheckpointRecord r;
  r.metadata.set("kosmic.core/record_version", recordVersion);
  r.metadata.merge(clockMetadata(config.clock), "kosmic.core/clock");
  r.metadata.set("kosmic.core/stage/index", stageIndex);
  r.metadata.set("kosmic.core/stage/name", stageName);
  r.metadata.merge(decompositionMetadata(decomposition), "kosmic.core/decomposition");
  std::vector<std::string> sectors;
  forEachSector(config, [&]<typename S>(const auto &storage) {
    sectors.emplace_back(S::name);
    r.metadata.merge(parametersMetadata(storage.parameters),
                     std::string("kosmic.core/sectors/") + std::string(S::name) + "/parameters");
  });
  r.metadata.set("kosmic.core/sectors", std::move(sectors));
  r.strategyStates = std::move(strategyStates);
  return r;
}

} // namespace kosmic::core::serialization
