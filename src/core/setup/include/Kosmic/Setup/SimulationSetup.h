#pragma once

#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/Discretizer.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Strategy/Strategy.h>

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

/// Builds the starting configuration of a simulation.
///
///   Geometry -> Discretizer -> GlobalLattice -> Decomposition -> LocalLattice(rank)
///            -> FieldConfiguration (allocated, parameters applied)
///            -> Initializers (initialize) | checkpoint loader (restart; later)
///
/// Host-only. Every setup error throws; nothing here runs inside kernels.
/// Serial runs use the same path with process grid (1, ..., 1): every
/// periodic face is PERIODIC_SELF and ghosts are filled by local wrap.
namespace kosmic::core::setup {

// ─── Required ghost width ────────────────────────────────────────────────────

namespace detail {

constexpr unsigned maxOf(std::initializer_list<unsigned> values) {
  unsigned m = 0;
  for (unsigned v : values) m = v > m ? v : m;
  return m;
}

/// Maximum declared footprint radius of one stage: its evolver's law reads
/// and every constraint's reads.
template <typename Stage>
struct StageMaxRadius;

template <typename Config, typename EvolverT, typename LatticeT, typename LimitT,
          typename TimestepT, typename... Constraints>
struct StageMaxRadius<stage::StageSpec<Config, EvolverT, LatticeT, LimitT, TimestepT, Constraints...>> {
  static constexpr unsigned value =
      maxOf({EvolverT::law_type::reads::maxRadius, Constraints::reads::maxRadius...});
};

/// Maximum over every stage of the chain (conservative: one ghost width
/// serves the whole run).
template <typename Spec>
struct SpecMaxRadius;

template <typename... Stages, typename... Transitions>
struct SpecMaxRadius<simulation::SimulationSpec<std::tuple<Stages...>, std::tuple<Transitions...>>> {
  static constexpr unsigned value = maxOf({StageMaxRadius<Stages>::value...});
};

} // namespace detail

/// Ghost width required by a simulation spec: maximum declared footprint
/// radius over all stages' laws and constraints, applied uniformly per axis.
template <typename Spec>
inline constexpr unsigned requiredGhostWidth = detail::SpecMaxRadius<Spec>::value;

// ─── Request and result ──────────────────────────────────────────────────────

/// Everything setup needs, filled from the simulation's JSON spec.
///
/// @tparam D        discretizer strategy (produces the global lattice)
/// @tparam B        backend
/// @tparam Sectors  sectors of the first stage's configuration, in order
template <typename D, execution::BackendType B, theory::SectorType... Sectors>
struct SetupRequest {
  using discretizer_type = D;
  using global_lattice_type = typename D::output;
  static constexpr unsigned dimension = global_lattice_type::dimension;
  using Axes = std::array<std::size_t, dimension>;

  D discretizer;
  typename D::input discretization;          // geometry + discretization parameters
  Axes processGrid{};                        // (1, ..., 1) for serial runs
  std::optional<Axes> ghostWidth;            // empty: use the required width
  B backend;
  configuration::Clock clock{};              // overwritten by initializers if they set it
  std::tuple<typename Sectors::parameters...> parameters{};
};

/// Products of setup. The decomposition provides DecompositionMetadata for
/// output files and restart verification.
template <typename GlobalL, typename Config>
struct SetupResult {
  GlobalL globalLattice;
  lattice::Decomposition<GlobalL> decomposition;
  lattice::LocalLattice<GlobalL> localLattice;
  Config configuration;
  std::size_t rank;
};

/// Configuration type produced by a request.
template <typename D, execution::BackendType B, theory::SectorType... Sectors>
using ConfigurationFor =
    configuration::FieldConfiguration<lattice::LocalLattice<typename D::output>, B, Sectors...>;

// ─── Setup ───────────────────────────────────────────────────────────────────

/// Allocates the first stage's configuration without initializing field
/// values: discretize, derive and validate ghost width, decompose, validate
/// rank layout against the backend, allocate, apply sector parameters.
///
/// Shared by fresh runs (initialize) and restarts (checkpoint loader).
template <typename Spec, typename D, execution::BackendType B, theory::SectorType... Sectors>
  requires lattice::DiscretizerStrategy<D>
auto allocate(SetupRequest<D, B, Sectors...>& request) {
  using GlobalL = typename D::output;
  using Config = ConfigurationFor<D, B, Sectors...>;
  using Axes = typename SetupRequest<D, B, Sectors...>::Axes;
  constexpr unsigned dim = SetupRequest<D, B, Sectors...>::dimension;

  static_assert(std::is_same_v<Config, typename Spec::template config_type<0>>,
                "allocate: request does not produce the first stage's configuration type");

  // 1. Discretize.
  strategy::NullContext nullContext;
  GlobalL global = request.discretizer.apply(nullContext, request.discretization);

  // 2. Ghost width: derived requirement; requests may only widen it.
  constexpr std::size_t required = requiredGhostWidth<Spec>;
  Axes ghost{};
  if (request.ghostWidth) {
    ghost = *request.ghostWidth;
    for (std::size_t a = 0; a < dim; ++a)
      if (ghost[a] < required)
        throw std::invalid_argument("allocate: requested ghost width is narrower than the declared reads require");
  } else {
    ghost.fill(required);
  }

  // 3. Decompose (validates process grid, ghost width vs block size, overflow).
  lattice::Decomposition<GlobalL> decomposition(global, request.processGrid, ghost);

  // 4. Rank layout must match the backend's distribution.
  const auto size = request.backend.dist.size();
  const auto rank = request.backend.dist.rank();
  if (size < 1 || static_cast<std::size_t>(size) != decomposition.rankCount())
    throw std::invalid_argument("allocate: process grid does not match the number of processes");
  if (rank < 0 || static_cast<std::size_t>(rank) >= decomposition.rankCount())
    throw std::invalid_argument("allocate: backend rank out of range");

  // 5. Rank-local lattice and allocation.
  auto local = decomposition.local(static_cast<std::size_t>(rank));
  Config config(request.backend, local, request.clock);

  // 6. Sector parameters, before any initializer runs.
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((config.template sector<std::tuple_element_t<I, std::tuple<Sectors...>>>().parameters =
          std::get<I>(request.parameters)),
     ...);
  }(std::index_sequence_for<Sectors...>{});

  return SetupResult<GlobalL, Config>{std::move(global), std::move(decomposition), local,
                                      std::move(config), static_cast<std::size_t>(rank)};
}

/// Fresh run: allocate, then apply the initializer (typically a Sequence).
template <typename Spec, typename D, execution::BackendType B, theory::SectorType... Sectors,
          typename InitializerT, typename Context>
  requires lattice::DiscretizerStrategy<D> &&
           Initializer<InitializerT, ConfigurationFor<D, B, Sectors...>, Context>
auto initialize(SetupRequest<D, B, Sectors...>& request, InitializerT& initializer, Context& ctx) {
  auto result = allocate<Spec>(request);
  initializer.apply(ctx, result.configuration);
  return result;
}

} // namespace kosmic::core::setup
