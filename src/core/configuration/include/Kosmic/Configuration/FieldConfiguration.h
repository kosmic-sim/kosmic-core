#pragma once

#include <Kosmic/Configuration/Clock.h>
#include <Kosmic/Configuration/SectorStorage.h>
#include <Kosmic/Configuration/WriteTargets.h>
#include <Kosmic/Utils/FixedString.h>

#include <array>
#include <string_view>
#include <tuple>

namespace kosmic::core::configuration {

/// Complete simulation state at one instant on one lattice:
/// lattice descriptor + clock + every sector's fields and parameters.
///
/// Copy semantics (relied upon by strategy composition):
///  - field data: SHARED (storage handles; O(1) copy);
///  - lattice descriptor, clock, parameters: COPIED (small values).
/// A copy is therefore a view onto the same field data with independent
/// metadata. Use clone() for a fully independent configuration.
template <lattice::StorageLattice L, execution::BackendType B, theory::SectorType... Sectors>
  requires(utils::allDistinct(std::array<std::string_view, sizeof...(Sectors)>{Sectors::name...}))
class FieldConfiguration {
public:
  using lattice_type = L;
  using backend_type = B;

  /// Sector types in declaration order; used to validate laws and
  /// per-sector parameter tuples against this configuration.
  using sectors = std::tuple<Sectors...>;

  Clock clock;

  FieldConfiguration(const B& backend, const L& lattice, Clock initialClock = {})
      : clock(initialClock),
        lattice_(lattice),
        sectors_(SectorStorage<Sectors, L, B>(backend, lattice)...) {}

  const L& lattice() const { return lattice_; }

  template <theory::SectorType S>
  SectorStorage<S, L, B>& sector() { return std::get<SectorStorage<S, L, B>>(sectors_); }

  template <theory::SectorType S>
  const SectorStorage<S, L, B>& sector() const { return std::get<SectorStorage<S, L, B>>(sectors_); }

  /// Shorthand: storage of field F of sector S.
  template <theory::SectorType S, theory::FieldType F>
  const FieldStorage<F, L, B>& field() const { return sector<S>().template field<F>(); }

  /// Fully independent copy: field data deep-copied, metadata copied.
  FieldConfiguration clone() const {
    FieldConfiguration copy(*this);
    copy.sectors_ = std::apply(
        [](const auto&... s) { return std::tuple<SectorStorage<Sectors, L, B>...>(s.clone()...); },
        sectors_);
    return copy;
  }

  /// Copy that deep-clones only the targets of Writes (a law::WriteSet);
  /// every other field stays shared with *this. Allocates workspace for
  /// exactly the evolved fields.
  template <typename Writes>
  FieldConfiguration cloneFields() const {
    FieldConfiguration copy(*this);
    forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
      copy.template sector<S>().template replaceField<F>(this->template field<S, F>().clone());
    });
    return copy;
  }

  /// Handle copy of *this whose Writes targets point into `owner`'s storage.
  /// O(number of fields), no allocation. Builds per-step workspace views
  /// that always share the current non-evolved fields.
  template <typename Writes>
  FieldConfiguration withFieldsFrom(const FieldConfiguration& owner) const {
    FieldConfiguration view(*this);
    forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
      view.template sector<S>().template replaceField<F>(owner.template field<S, F>());
    });
    return view;
  }

private:
  L lattice_;
  std::tuple<SectorStorage<Sectors, L, B>...> sectors_;
};

} // namespace kosmic::core::configuration
