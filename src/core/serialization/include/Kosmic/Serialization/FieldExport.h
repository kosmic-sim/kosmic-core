#pragma once

#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Lattice/Placement.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Serialization/ConfigurationVisit.h>
#include <Kosmic/Serialization/Serializable.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

/// Canonical C-order export and import of owned field blocks.
///
/// Shape:
///   SITE / CELL : (extents[D-1], ..., extents[0])          [axis 0 fastest]
///   LINK        : (extents[D-1], ..., extents[0], D)       [link axis fastest]
///   HOMOGENEOUS : (1,)
/// Invalid padded slots export as zero; ghosts are never exported and remain
/// untouched on import.
namespace kosmic::core::serialization {

struct FieldInfo {
  std::string sector;
  std::string field;
  lattice::LatticePlacement placement = lattice::LatticePlacement::SITE;
  TypeDescriptor type{};
  std::vector<std::size_t> globalExtents;
  std::vector<std::size_t> globalBegin;
  std::vector<std::size_t> extents;
  std::size_t valuesPerSite = 1;

  std::size_t valueCount() const noexcept {
    if (placement == lattice::LatticePlacement::HOMOGENEOUS) return 1;
    std::size_t n = valuesPerSite;
    for (std::size_t e : extents) n *= e;
    return n;
  }

  std::size_t byteCount() const noexcept { return valueCount() * type.byteSize(); }
};

template <typename Storage>
concept ExportableStorage =
    SerializableValue<typename Storage::valueType> &&
    execution::HostCopyableBuffer<typename Storage::Buffer, typename Storage::valueType> &&
    lattice::OwnershipLattice<typename Storage::lattice_type>;

namespace detail {

template <typename L, typename Fn>
void forEachOwnedFlat(const L &l, Fn &&fn) {
  constexpr unsigned D = L::dimension;
  const auto &owned = l.ownedExtents();
  const auto &ghost = l.ghostWidth();
  std::size_t total = 1;
  for (unsigned a = 0; a < D; ++a) total *= owned[a];
  for (std::size_t flat = 0; flat < total; ++flat) {
    lattice::LocalMultiIndex<D> m{};
    std::size_t rem = flat;
    for (unsigned a = 0; a < D; ++a) {
      m[a] = ghost[a] + (rem % owned[a]);
      rem /= owned[a];
    }
    fn(flat, l.linear(m));
  }
}

template <lattice::LatticePlacement P, typename L, typename V>
void gatherOwned(const L &l, const V *host, V *out) {
  constexpr unsigned D = L::dimension;
  forEachOwnedFlat(l, [&](std::size_t flat, lattice::LocalSite s) {
    if constexpr (P == lattice::LatticePlacement::SITE) {
      out[flat] = l.isValid(s) ? host[s.value] : V{};
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      for (std::size_t ax = 0; ax < D; ++ax) {
        const auto k = l.link(s, ax);
        out[flat * D + ax] = l.isValid(k) ? host[k.value] : V{};
      }
    } else {
      const auto c = l.cell(s);
      out[flat] = l.isValid(c) ? host[c.value] : V{};
    }
  });
}

template <lattice::LatticePlacement P, typename L, typename V>
void scatterOwned(const L &l, const V *in, V *host) {
  constexpr unsigned D = L::dimension;
  forEachOwnedFlat(l, [&](std::size_t flat, lattice::LocalSite s) {
    if constexpr (P == lattice::LatticePlacement::SITE) {
      if (l.isValid(s)) host[s.value] = in[flat];
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      for (std::size_t ax = 0; ax < D; ++ax) {
        const auto k = l.link(s, ax);
        if (l.isValid(k)) host[k.value] = in[flat * D + ax];
      }
    } else {
      const auto c = l.cell(s);
      if (l.isValid(c)) host[c.value] = in[flat];
    }
  });
}

} // namespace detail

template <typename Storage>
  requires ExportableStorage<Storage>
FieldInfo describeField(std::string_view sector, const Storage &storage) {
  using F = typename Storage::field;
  using V = typename Storage::valueType;
  FieldInfo info;
  info.sector = std::string(sector);
  info.field = std::string(F::name);
  info.placement = F::placement;
  info.type = Serializable<V>::descriptor;
  if constexpr (F::placement != lattice::LatticePlacement::HOMOGENEOUS) {
    const auto &l = storage.lattice();
    using L = std::remove_cvref_t<decltype(l)>;
    info.valuesPerSite = F::placement == lattice::LatticePlacement::LINK ? L::dimension : 1u;
    info.globalExtents.assign(l.global().extents().begin(), l.global().extents().end());
    info.globalBegin.assign(l.ownedBegin().begin(), l.ownedBegin().end());
    info.extents.assign(l.ownedExtents().begin(), l.ownedExtents().end());
  }
  return info;
}

template <typename Storage, typename Visitor>
  requires ExportableStorage<Storage>
void exportField(std::string_view sector, const Storage &storage, Visitor &&visit) {
  using F = typename Storage::field;
  using V = typename Storage::valueType;
  const FieldInfo info = describeField(sector, storage);
  const std::size_t slots = storage.slots();
  const std::size_t count = info.valueCount();
  auto host = std::make_unique<V[]>(slots);
  storage.buffer().copyToHost(0, slots, host.get());
  auto out = std::make_unique<V[]>(count);
  if constexpr (F::placement == lattice::LatticePlacement::HOMOGENEOUS) {
    out[0] = host[0];
  } else {
    detail::gatherOwned<F::placement>(storage.lattice(), host.get(), out.get());
  }
  visit(info, std::span<const std::byte>(reinterpret_cast<const std::byte *>(out.get()),
                                         count * sizeof(V)));
}

template <typename Storage, typename Provider>
  requires ExportableStorage<Storage>
void importField(std::string_view sector, const Storage &storage, Provider &&provide) {
  using F = typename Storage::field;
  using V = typename Storage::valueType;
  const FieldInfo info = describeField(sector, storage);
  const std::size_t slots = storage.slots();
  const std::size_t count = info.valueCount();
  auto in = std::make_unique<V[]>(count);
  provide(info, std::span<std::byte>(reinterpret_cast<std::byte *>(in.get()), count * sizeof(V)));
  auto host = std::make_unique<V[]>(slots);
  storage.buffer().copyToHost(0, slots, host.get());
  if constexpr (F::placement == lattice::LatticePlacement::HOMOGENEOUS) {
    host[0] = in[0];
  } else {
    detail::scatterOwned<F::placement>(storage.lattice(), in.get(), host.get());
  }
  storage.buffer().copyFromHost(0, slots, host.get());
}

template <typename Config, typename Visitor>
void exportFields(const Config &config, Visitor &&visit) {
  forEachField(config, [&](std::string_view sec, const auto &storage) {
    exportField(sec, storage, visit);
  });
}

template <typename Config, typename Provider>
void importFields(const Config &config, Provider &&provide) {
  forEachField(config, [&](std::string_view sec, const auto &storage) {
    importField(sec, storage, provide);
  });
}

} // namespace kosmic::core::serialization
