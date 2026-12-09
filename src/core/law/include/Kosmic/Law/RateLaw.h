#pragma once

#include <Kosmic/Law/DynamicalLaw.h>

#include <tuple>
#include <type_traits>

/// General first-order rate capability: dX/dt = F(X, t).
///
/// Builds on the declarative DynamicalLaw layer. A rate law evaluates rates
/// and accumulates them; it never advances or writes the configuration.
/// Time and homogeneous background are read from config.clock.
namespace kosmic::core::law {

// ─── Declaration level ───────────────────────────────────────────────────────

/// A law whose every write is a general rate (WriteKind::RATE).
/// Canonical momentum/coordinate accumulators belong to the separable
/// Hamiltonian capability and are rejected here.
template <typename L>
concept RateDeclaration =
  DynamicalLaw<L> && L::writes::template onlyKind<WriteKind::RATE>;

// ─── Evaluation level: single term ───────────────────────────────────────────

/// A rate term evaluable on configuration type Config in context Context.
///
///   void accumulate(Context& ctx, const Config& config,
///                   Config& rates, double scale) const;
///
/// Semantics: for every declared write (S, F):
///   rates.field<S, F>() += scale * F_term(config)
///
/// Contract (semantic; not enforceable by the concept):
///  - reads only declared fields, within declared footprints;
///  - accumulates only into declared write fields of `rates`;
///  - never modifies `config` (field data is shared through handles, so this
///    is a promise, not a const guarantee);
///  - ghost data required by the declared reads is valid on entry
///    (synchronization is the evolver's responsibility);
///  - iterates physical elements only (Traversal::forEachElement or owned
///    variants), never padded slots.
///
/// `scale` lets evolvers accumulate weighted stage contributions (e.g. RK
/// coefficients times dt) without extra buffers.
template <typename L, typename Config, typename Context>
concept RateTerm =
  RateDeclaration<L> &&
  requires(const L& law, Context& ctx, const Config& config, Config& rates, double scale) {
    law.accumulate(ctx, config, rates, scale);
  };

// ─── Evaluation level: terms and sums ────────────────────────────────────────

namespace detail {

template <typename L>
struct IsLawSum : std::false_type {};

template <DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct IsLawSum<LawSum<Terms...>> : std::true_type {};

/// A single rate term, or a LawSum (possibly nested) whose terms all are.
template <typename L, typename Config, typename Context>
struct IsRateLaw : std::bool_constant<RateTerm<L, Config, Context>> {};

template <DynamicalLaw... Terms, typename Config, typename Context>
  requires(sizeof...(Terms) >= 1)
struct IsRateLaw<LawSum<Terms...>, Config, Context>
    : std::bool_constant<(IsRateLaw<Terms, Config, Context>::value && ...)> {};

} // namespace detail

/// A rate law on Config in Context: a rate term, or an additive composition
/// (LawSum, nesting allowed) of rate terms.
template <typename L, typename Config, typename Context>
concept RateLaw =
  RateDeclaration<L> && detail::IsRateLaw<L, Config, Context>::value;

/// Accumulates scale * F(config) into `rates` for a rate law.
///
/// For a LawSum, terms are evaluated in declaration order. The result is
/// mathematically order-independent (accumulate-only writes); the fixed
/// order makes floating-point results reproducible.
template <typename L, typename Config, typename Context>
  requires RateLaw<L, Config, Context>
void accumulateRates(const L& law, Context& ctx, const Config& config,
                     Config& rates, double scale) {
  if constexpr (detail::IsLawSum<L>::value) {
    std::apply(
        [&](const auto&... term) {
          (accumulateRates(term, ctx, config, rates, scale), ...);
        },
        law.terms);
  } else {
    law.accumulate(ctx, config, rates, scale);
  }
}

} // namespace kosmic::core::law
