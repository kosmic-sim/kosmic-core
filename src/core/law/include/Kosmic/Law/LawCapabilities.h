#pragma once

#include <Kosmic/Law/DynamicalLaw.h>

#include <concepts>
#include <tuple>
#include <type_traits>

/// Optional capabilities of a dynamical law, independent of its evaluation
/// form (rate or separable Hamiltonian).
///
///  - Energy-momentum provider: volume-averaged energy components and pressure,
///    needed by self-consistent backgrounds, energy-balance constraints and
///    measurements. Not every law has a meaningful energy functional
///    (phenomenological or dissipative rate laws), so this is optional.
///  - Constraint provider: constraints implied by the law (e.g. Gauss law for
///    gauge sectors), declared as types and validated by the constraint layer.
namespace kosmic::core::law {

// ─── Energy-momentum ─────────────────────────────────────────────────────────

/// Volume-averaged energy components and pressure of one law term.
///
/// Convention: global volume averages over owned physical elements (reduced
/// across all ranks), in program units, with the sector's own scale-factor
/// convention already applied. Components add across terms.
struct EnergyMomentum {
  double kinetic = 0.0;
  double gradient = 0.0;
  double potential = 0.0;
  double pressure = 0.0;

  constexpr double total() const { return kinetic + gradient + potential; }

  constexpr EnergyMomentum& operator+=(const EnergyMomentum& other) {
    kinetic += other.kinetic;
    gradient += other.gradient;
    potential += other.potential;
    pressure += other.pressure;
    return *this;
  }

  friend constexpr EnergyMomentum operator+(EnergyMomentum lhs, const EnergyMomentum& rhs) {
    return lhs += rhs;
  }
};

/// A single law term providing its energy-momentum on Config in Context:
///
///   EnergyMomentum energyMomentum(Context& ctx, const Config& config) const;
///
/// Contract (semantic): reads only declared fields; ghost data valid on entry;
/// sums over owned physical elements only (each element counted once globally).
template <typename L, typename Config, typename Context>
concept EnergyMomentumTerm =
  DynamicalLaw<L> &&
  requires(const L& law, Context& ctx, const Config& config) {
    { law.energyMomentum(ctx, config) } -> std::same_as<EnergyMomentum>;
  };

namespace detail {

template <typename L>
struct IsLawSumForEnergy : std::false_type {};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct IsLawSumForEnergy<LawSum<Terms...>> : std::true_type {};

/// A term, or a sum (nesting allowed) whose every leaf provides energy.
/// A sum with any leaf lacking energy does NOT provide energy: a partial
/// total would be silently wrong.
template <typename L, typename Config, typename Context>
struct ProvidesEnergy : std::bool_constant<EnergyMomentumTerm<L, Config, Context>> {};

template <DynamicalLaw... Terms, typename Config, typename Context>
  requires(sizeof...(Terms) >= 1)
struct ProvidesEnergy<LawSum<Terms...>, Config, Context>
    : std::bool_constant<(ProvidesEnergy<Terms, Config, Context>::value && ...)> {};

} // namespace detail

/// Law (term or complete sum) with a well-defined total energy-momentum.
template <typename L, typename Config, typename Context>
concept EnergyMomentumProvider =
  DynamicalLaw<L> && detail::ProvidesEnergy<L, Config, Context>::value;

/// Total energy-momentum of a law: sum over its leaf terms in declaration order.
template <typename L, typename Config, typename Context>
  requires EnergyMomentumProvider<L, Config, Context>
EnergyMomentum totalEnergyMomentum(const L& law, Context& ctx, const Config& config) {
  if constexpr (detail::IsLawSumForEnergy<L>::value) {
    return std::apply(
        [&](const auto&... term) {
          EnergyMomentum sum;
          ((sum += totalEnergyMomentum(term, ctx, config)), ...);
          return sum;
        },
        law.terms);
  } else {
    return law.energyMomentum(ctx, config);
  }
}

// ─── Constraints ─────────────────────────────────────────────────────────────

/// Compile-time list of constraint types implied by a law.
/// The constraint types themselves are validated by the constraint layer;
/// this header only collects them.
template <typename... C>
struct ConstraintList {
  static constexpr std::size_t size = sizeof...(C);
};

template <typename T>
struct IsConstraintList : std::false_type {};

template <typename... C>
struct IsConstraintList<ConstraintList<C...>> : std::true_type {};

/// A law term declaring implied constraints:
///   using constraints = ConstraintList<GaussLaw<...>, ...>;
template <typename L>
concept ConstraintProvider =
  DynamicalLaw<L> &&
  requires { typename L::constraints; } &&
  IsConstraintList<typename L::constraints>::value;

namespace detail {

template <typename... Lists>
struct ConcatConstraints;

template <>
struct ConcatConstraints<> {
  using type = ConstraintList<>;
};

template <typename... A>
struct ConcatConstraints<ConstraintList<A...>> {
  using type = ConstraintList<A...>;
};

template <typename... A, typename... B, typename... Rest>
struct ConcatConstraints<ConstraintList<A...>, ConstraintList<B...>, Rest...> {
  using type = typename ConcatConstraints<ConstraintList<A..., B...>, Rest...>::type;
};

/// Constraints declared by a leaf; empty if it declares none.
template <typename L, bool = ConstraintProvider<L>>
struct LeafConstraints {
  using type = ConstraintList<>;
};

template <typename L>
struct LeafConstraints<L, true> {
  using type = typename L::constraints;
};

} // namespace detail

/// All constraints implied by a law: union (concatenation, duplicates kept)
/// over its leaf terms. Unlike energy, a sum need not have every leaf declare
/// constraints; terms without implied constraints contribute none.
template <typename L>
struct ImpliedConstraints {
  using type = typename detail::LeafConstraints<L>::type;
};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct ImpliedConstraints<LawSum<Terms...>> {
  using type = typename detail::ConcatConstraints<typename ImpliedConstraints<Terms>::type...>::type;
};

template <typename L>
using ImpliedConstraintsOf = typename ImpliedConstraints<L>::type;

} // namespace kosmic::core::law
