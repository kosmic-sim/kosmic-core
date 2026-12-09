#pragma once

#include <Kosmic/Law/DynamicalLaw.h>

#include <cstddef>
#include <tuple>
#include <type_traits>

/// Separable Hamiltonian capability: H = T(pi) + V(q).
///
/// The kick/drift split is enforced structurally from declarations:
///  - Kick term : reads only canonical coordinates (any footprint),
///                writes only canonical momenta (AccumulatesMomentum).
///  - Drift term: reads only canonical momenta at Point,
///                writes only canonical coordinates (AccumulatesCoordinate).
/// General rate writes (AccumulatesRate) are rejected by both.
///
/// Momenta must be canonical (e.g. conformally rescaled in FLRW) so that no
/// friction-like term couples pi to dpi/dt; such systems are not separable
/// and belong to RateLaw.
///
/// Kicks and drifts act in place on the configuration: their read and write
/// field sets are disjoint, so no rate buffer is needed.
namespace kosmic::core::law {

// ─── Declaration level ───────────────────────────────────────────────────────

namespace detail {

template <typename Set>
struct ReadsOnlyCoordinates : std::false_type {};

template <typename... R>
struct ReadsOnlyCoordinates<ReadSet<R...>>
    : std::bool_constant<(R::sector::conjugates::template hasCoordinate<typename R::field> && ...)> {};

template <typename Set>
struct ReadsOnlyMomentaAtPoint : std::false_type {};

template <typename... R>
struct ReadsOnlyMomentaAtPoint<ReadSet<R...>>
    : std::bool_constant<((R::sector::conjugates::template hasMomentum<typename R::field> &&
                           std::is_same_v<typename R::stencil, Point>) && ...)> {};

} // namespace detail

/// Declares a kick term: coordinates in, momentum accumulation out.
template <typename L>
concept KickDeclaration =
  DynamicalLaw<L> &&
  (L::writes::size > 0) &&
  L::writes::template onlyKind<WriteKind::MOMENTUM> &&
  detail::ReadsOnlyCoordinates<typename L::reads>::value;

/// Declares a drift term: momenta at Point in, coordinate advance out.
template <typename L>
concept DriftDeclaration =
  DynamicalLaw<L> &&
  (L::writes::size > 0) &&
  L::writes::template onlyKind<WriteKind::COORDINATE> &&
  detail::ReadsOnlyMomentaAtPoint<typename L::reads>::value;

// ─── Evaluation level: single terms ──────────────────────────────────────────

/// Kick term evaluable on Config in Context:
///
///   void kick(Context& ctx, Config& config, double scale) const;
///
/// Semantics: for every declared momentum write (S, P):
///   P += scale * force_term(coordinates)
///
/// Contract (semantic; the concept checks only the signature):
///  - reads only declared coordinates within declared footprints;
///  - writes only declared momenta; never writes coordinates;
///  - ghost data for declared reads is valid on entry (evolver's job);
///  - iterates physical elements only.
template <typename L, typename Config, typename Context>
concept KickTerm =
  KickDeclaration<L> &&
  requires(const L& law, Context& ctx, Config& config, double scale) {
    law.kick(ctx, config, scale);
  };

/// Drift term evaluable on Config in Context:
///
///   void drift(Context& ctx, Config& config, double scale) const;
///
/// Semantics: for every declared coordinate write (S, Q), advance Q by
/// `scale` along the velocity dT/dP:
///  - vector-space coordinates: Q += scale * velocity;
///  - group-valued coordinates (SU(N) links): Q <- exp(scale * velocity) Q.
/// Because the group case is not additive, each coordinate may be written
/// by at most one drift term in a law (enforced below).
///
/// Contract (semantic): reads only declared momenta at Point; writes only
/// declared coordinates; iterates physical elements only.
template <typename L, typename Config, typename Context>
concept DriftTerm =
  DriftDeclaration<L> &&
  requires(const L& law, Context& ctx, Config& config, double scale) {
    law.drift(ctx, config, scale);
  };

// ─── Composition ─────────────────────────────────────────────────────────────

namespace detail {

template <typename L>
struct IsSum : std::false_type {};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct IsSum<LawSum<Terms...>> : std::true_type {};

/// Every leaf term is a kick or a drift term (nesting allowed).
template <typename L, typename Config, typename Context>
struct IsSeparable
    : std::bool_constant<KickTerm<L, Config, Context> || DriftTerm<L, Config, Context>> {};

template <DynamicalLaw... Terms, typename Config, typename Context>
  requires(sizeof...(Terms) >= 1)
struct IsSeparable<LawSum<Terms...>, Config, Context>
    : std::bool_constant<(IsSeparable<Terms, Config, Context>::value && ...)> {};

/// Writes of a leaf if it is a kick; empty otherwise.
/// L::writes is named only in the specialization where the declaration
/// holds, so non-kick types never trigger a hard substitution error.
template <typename L, bool = KickDeclaration<L>>
struct KickLeafWrites {
  using type = WriteSet<>;
};

template <typename L>
struct KickLeafWrites<L, true> {
  using type = typename L::writes;
};

/// Writes of a leaf if it is a drift; empty otherwise.
template <typename L, bool = DriftDeclaration<L>>
struct DriftLeafWrites {
  using type = WriteSet<>;
};

template <typename L>
struct DriftLeafWrites<L, true> {
  using type = typename L::writes;
};

/// Writes of all kick leaves (nesting allowed).
template <typename L>
struct KickWrites {
  using type = typename KickLeafWrites<L>::type;
};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct KickWrites<LawSum<Terms...>> {
  using type = typename ConcatWrites<typename KickWrites<Terms>::type...>::type;
};

/// Writes of all drift leaves (nesting allowed).
template <typename L>
struct DriftWrites {
  using type = typename DriftLeafWrites<L>::type;
};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct DriftWrites<LawSum<Terms...>> {
  using type = typename ConcatWrites<typename DriftWrites<Terms>::type...>::type;
};

/// Number of writes in Ws... targeting the same (sector, field) as W.
template <typename W, typename... Ws>
inline constexpr std::size_t sameTargetCount =
    (std::size_t{std::is_same_v<typename W::sector, typename Ws::sector> &&
                 std::is_same_v<typename W::field, typename Ws::field>} + ... + 0);

/// No (sector, field) target appears more than once.
template <typename Set>
struct UniqueTargets : std::false_type {};

template <typename... W>
struct UniqueTargets<WriteSet<W...>>
    : std::bool_constant<((sameTargetCount<W, W...> == 1) && ...)> {};

} // namespace detail

/// A separable Hamiltonian law on Config in Context.
///
/// Requirements:
///  - every leaf term is a kick or a drift term;
///  - at least one kick and at least one drift (a complete Hamiltonian flow);
///  - each coordinate is advanced by at most one drift term.
/// Several kick terms may accumulate into the same momentum (forces add).
template <typename L, typename Config, typename Context>
concept SeparableHamiltonianLaw =
  DynamicalLaw<L> &&
  detail::IsSeparable<L, Config, Context>::value &&
  (detail::KickWrites<L>::type::size > 0) &&
  (detail::DriftWrites<L>::type::size > 0) &&
  detail::UniqueTargets<typename detail::DriftWrites<L>::type>::value;

// ─── Application ─────────────────────────────────────────────────────────────

/// Applies every kick term of the law, in declaration order:
///   P += scale * sum of forces.
/// Drift terms are skipped. Constrained on IsSeparable (not the full concept)
/// so evolvers may apply partial sums.
template <typename L, typename Config, typename Context>
  requires detail::IsSeparable<L, Config, Context>::value
void applyKicks(const L& law, Context& ctx, Config& config, double scale) {
  if constexpr (detail::IsSum<L>::value) {
    std::apply(
        [&](const auto&... term) { (applyKicks(term, ctx, config, scale), ...); },
        law.terms);
  } else if constexpr (KickTerm<L, Config, Context>) {
    law.kick(ctx, config, scale);
  }
}

/// Applies every drift term of the law, in declaration order.
/// Kick terms are skipped.
template <typename L, typename Config, typename Context>
  requires detail::IsSeparable<L, Config, Context>::value
void applyDrifts(const L& law, Context& ctx, Config& config, double scale) {
  if constexpr (detail::IsSum<L>::value) {
    std::apply(
        [&](const auto&... term) { (applyDrifts(term, ctx, config, scale), ...); },
        law.terms);
  } else if constexpr (DriftTerm<L, Config, Context>) {
    law.drift(ctx, config, scale);
  }
}

} // namespace kosmic::core::law
