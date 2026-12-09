#pragma once

#include <Kosmic/Evolution/Evolver.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/SeparableHamiltonianLaw.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <utility>

/// Symplectic splitting evolvers for separable Hamiltonian laws.
///
/// A scheme is a coefficient table applied as
///   D(c_0 dt) K(d_0 dt) D(c_1 dt) K(d_1 dt) ... K(d_{n-1} dt) D(c_n dt)
/// with sum(c) = sum(d) = 1.
namespace kosmic::core::evolution {

// ─── Schemes ─────────────────────────────────────────────────────────────────

namespace detail {

template <std::size_t N>
constexpr double sum(const std::array<double, N>& values) {
  double s = 0.0;
  for (double v : values) s += v;
  return s;
}

constexpr double absolute(double x) { return x < 0.0 ? -x : x; }

} // namespace detail

/// Coefficient table of a drift-kick-...-drift splitting scheme.
///
/// Constrains every operation the evolver uses: compile-time sizes, indexed
/// access to both tables, the size relation (one more drift than kicks) and
/// consistency (each table sums to 1). The final drift is accessed as
/// drift[kick.size()], which the size relation makes valid.
template <typename S>
concept SplittingScheme =
  requires(std::size_t i) {
    { S::order } -> std::convertible_to<unsigned>;
    { S::drift.size() } -> std::convertible_to<std::size_t>;
    { S::kick.size() } -> std::convertible_to<std::size_t>;
    { S::drift[i] } -> std::convertible_to<double>;
    { S::kick[i] } -> std::convertible_to<double>;
  } &&
  (S::drift.size() == S::kick.size() + 1) &&
  (detail::absolute(detail::sum(S::drift) - 1.0) < 1e-14) &&
  (detail::absolute(detail::sum(S::kick) - 1.0) < 1e-14);

/// Leapfrog / velocity Verlet, drift-kick-drift. Second order.
struct Leapfrog {
  static constexpr unsigned order = 2;
  static constexpr std::array<double, 2> drift{0.5, 0.5};
  static constexpr std::array<double, 1> kick{1.0};
};

/// Fourth-order Forest-Ruth / Yoshida composition of leapfrog.
///   w1 = 1 / (2 - 2^(1/3)),  w0 = -2^(1/3) * w1
/// Contains a backward sub-step (w0 < 0).
struct Yoshida4 {
  static constexpr unsigned order = 4;

 private:
  static constexpr double cbrt2 = 1.2599210498948731648;
  static constexpr double w1 = 1.0 / (2.0 - cbrt2);
  static constexpr double w0 = -cbrt2 * w1;

 public:
  static constexpr std::array<double, 4> drift{0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1};
  static constexpr std::array<double, 3> kick{w1, w0, w1};
};

// ─── Synchronization analysis ────────────────────────────────────────────────

namespace detail {

/// Reads of a leaf if it is a kick term; empty otherwise.
template <typename L, bool = law::KickDeclaration<L>>
struct KickLeafReads {
  using type = law::ReadSet<>;
};

template <typename L>
struct KickLeafReads<L, true> {
  using type = typename L::reads;
};

/// Reads of all kick leaves of a law (nesting allowed).
template <typename L>
struct KickReads {
  using type = typename KickLeafReads<L>::type;
};

template <law::DynamicalLaw... Terms>
  requires(sizeof...(Terms) >= 1)
struct KickReads<law::LawSum<Terms...>> {
  using type = typename law::detail::ConcatReads<typename KickReads<Terms>::type...>::type;
};

} // namespace detail

// ─── Evolver ─────────────────────────────────────────────────────────────────

/// Splitting evolver for a separable Hamiltonian law L on configuration type
/// Config, with background law BG and coefficient table Scheme.
///
/// Per step (t0 = clock.t, dt = clock.dt), with s_i = c_0 + ... + c_i:
///  - background.beginStep;
///  - drift i of length c_i dt: background evaluated at the drift's midpoint
///    t0 + (s_{i-1} + c_i / 2) dt, drift applied, then background evaluated at
///    the drift's end t0 + s_i dt (exactly t0 + dt after the last drift);
///  - kick i: synchronize the kick terms' reads (only if their footprint
///    radius is non-zero), then apply all kicks at the current clock.
/// Background evaluation is order-independent, so backward sub-steps
/// (Yoshida) require no reversibility.
///
/// Ghost contract: law terms evaluate owned elements; after a sub-step only
/// owned values are current. Drifts read momenta at Point and never require
/// synchronization. At the end of a step, coordinate ghosts are stale.
///
/// The evolver does not increment clock.step (stage executor's job) and does
/// not choose dt (timestep controller's job).
template <typename Config, law::DynamicalLaw L, typename BG, SplittingScheme Scheme>
class SplittingEvolver {
  /// Union of the reads of all kick terms; declared first so the
  /// requires-clause of apply() can name it.
  using kickReads = typename detail::KickReads<L>::type;

public:
  using input = Config;
  using output = Config;
  using law_type = L;
  using background_type = BG;
  using scheme = Scheme;
  static constexpr unsigned order = Scheme::order;

  SplittingEvolver(L law, BG background)
      : law_(std::move(law)), background_(std::move(background)) {}

  /// Synchronization is required of the context only when the kick reads
  /// have a non-zero footprint.
  template <typename Context>
    requires law::SeparableHamiltonianLaw<L, Config, Context> &&
             law::BackgroundLaw<BG, Config, Context> &&
             (kickReads::maxRadius == 0 ||
              requires(Context& ctx, Config& config) {
                ctx.template synchronize<kickReads>(config);
              })
  void apply(Context& ctx, Config& config) {
    const double dt = config.clock.dt;
    const double t0 = config.clock.t;
    background_.beginStep(ctx, config);

    double elapsed = 0.0;  // sum of completed drift coefficients
    for (std::size_t i = 0; i < Scheme::kick.size(); ++i) {
      drift(ctx, config, t0, dt, elapsed, Scheme::drift[i], false);
      kick(ctx, config, Scheme::kick[i] * dt);
    }
    drift(ctx, config, t0, dt, elapsed, Scheme::drift[Scheme::kick.size()], true);
  }

  const L& law() const { return law_; }
  const BG& background() const { return background_; }

private:
  template <typename Context>
  void drift(Context& ctx, Config& config, double t0, double dt, double& elapsed,
             double coefficient, bool last) {
    background_.evaluateAt(ctx, config, t0 + (elapsed + 0.5 * coefficient) * dt);
    law::applyDrifts(law_, ctx, config, coefficient * dt);
    elapsed += coefficient;
    background_.evaluateAt(ctx, config, last ? t0 + dt : t0 + elapsed * dt);
  }

  template <typename Context>
  void kick(Context& ctx, Config& config, double h) {
    if constexpr (kickReads::maxRadius > 0) {
      ctx.template synchronize<kickReads>(config);
    }
    law::applyKicks(law_, ctx, config, h);
  }

  L law_;
  BG background_;
};

/// Second-order leapfrog evolver.
template <typename Config, law::DynamicalLaw L, typename BG>
using LeapfrogEvolver = SplittingEvolver<Config, L, BG, Leapfrog>;

/// Fourth-order Yoshida evolver.
template <typename Config, law::DynamicalLaw L, typename BG>
using Yoshida4Evolver = SplittingEvolver<Config, L, BG, Yoshida4>;

} // namespace kosmic::core::evolution
