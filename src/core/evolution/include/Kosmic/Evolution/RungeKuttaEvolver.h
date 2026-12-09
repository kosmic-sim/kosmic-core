#pragma once

#include <Kosmic/Configuration/ConfigurationAlgebra.h>
#include <Kosmic/Evolution/Evolver.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/RateLaw.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

/// Explicit Runge-Kutta evolvers for rate laws.
///
/// Two families:
///  - Butcher tableaux (classic RK4, SSPRK3, Heun): s stage-rate registers
///    plus one stage-state register.
///  - Williamson 2N low-storage schemes (default: Carpenter-Kennedy RK4(5)):
///    one register.
///
/// Shared contract:
///  - only the law's write targets are evolved; all other fields are constant
///    during the step and shared (never copied) by workspace views;
///  - background.beginStep at step start; before each rate evaluation the
///    background is evaluated ON THE STAGE STATE at t0 + c_i dt. For a
///    self-consistent background (HOMOGENEOUS a, da/dt integrated as write
///    targets) every field rate therefore sees that stage's a and da/dt;
///    after the step the background is evaluated on the result at t0 + dt;
///  - background evaluation is order-independent, so non-monotonic stage
///    times are valid;
///  - before each rate evaluation the law's declared reads are synchronized on
///    the stage state if their footprint radius is non-zero; the read set
///    carries the footprints the context must honour (Point / Star / Box /
///    Global). Laws with Global reads are collective: every rank evaluates
///    every stage, which these evolvers always do;
///  - workspace is allocated once (cloneFields of the write targets), reused,
///    checked for structural compatibility on every step, and never
///    checkpointed (scratch, overwritten each step);
///  - laws remain accumulate-only; overwrite semantics of a rate evaluation
///    come from zero (or scale) followed by accumulation.
namespace kosmic::core::evolution {

/// Contexts give access to the backend used for traversals.
template <typename Context>
concept BackendContext = requires(Context& ctx) { ctx.backend(); };

// ─── Butcher tableaux ────────────────────────────────────────────────────────

namespace detail {

constexpr double rkAbs(double x) { return x < 0.0 ? -x : x; }

/// Strictly lower-triangular a (explicit), c_i = sum_j a_ij, sum_i b_i = 1.
template <typename S>
consteval bool explicitAndConsistent() {
  double bSum = 0.0;
  for (std::size_t i = 0; i < S::stages; ++i) {
    double row = 0.0;
    for (std::size_t j = 0; j < S::stages; ++j) {
      if (j >= i && S::a[i][j] != 0.0) return false;
      row += S::a[i][j];
    }
    if (rkAbs(row - S::c[i]) > 1e-14) return false;
    bSum += S::b[i];
  }
  return rkAbs(bSum - 1.0) < 1e-14;
}

} // namespace detail

/// Explicit Butcher tableau with compile-time coefficients.
template <typename S>
concept ButcherTableau =
  requires(std::size_t i) {
    { S::order } -> std::convertible_to<unsigned>;
    { S::stages } -> std::convertible_to<std::size_t>;
    { S::a[i][i] } -> std::convertible_to<double>;
    { S::b[i] } -> std::convertible_to<double>;
    { S::c[i] } -> std::convertible_to<double>;
  } &&
  (S::stages >= 1) &&
  (S::a.size() == S::stages) && (S::b.size() == S::stages) && (S::c.size() == S::stages) &&
  detail::explicitAndConsistent<S>();

/// Classic fourth-order Runge-Kutta.
struct ClassicRK4 {
  static constexpr unsigned order = 4;
  static constexpr std::size_t stages = 4;
  static constexpr std::array<std::array<double, 4>, 4> a{{
      {0.0, 0.0, 0.0, 0.0},
      {0.5, 0.0, 0.0, 0.0},
      {0.0, 0.5, 0.0, 0.0},
      {0.0, 0.0, 1.0, 0.0},
  }};
  static constexpr std::array<double, 4> b{1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0};
  static constexpr std::array<double, 4> c{0.0, 0.5, 0.5, 1.0};
};

/// Third-order strong-stability-preserving RK (Shu-Osher).
/// Non-monotonic stage times c = (0, 1, 1/2).
struct SSPRK3 {
  static constexpr unsigned order = 3;
  static constexpr std::size_t stages = 3;
  static constexpr std::array<std::array<double, 3>, 3> a{{
      {0.0, 0.0, 0.0},
      {1.0, 0.0, 0.0},
      {0.25, 0.25, 0.0},
  }};
  static constexpr std::array<double, 3> b{1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
  static constexpr std::array<double, 3> c{0.0, 1.0, 0.5};
};

/// Second-order Heun method.
struct Heun2 {
  static constexpr unsigned order = 2;
  static constexpr std::size_t stages = 2;
  static constexpr std::array<std::array<double, 2>, 2> a{{
      {0.0, 0.0},
      {1.0, 0.0},
  }};
  static constexpr std::array<double, 2> b{0.5, 0.5};
  static constexpr std::array<double, 2> c{0.0, 1.0};
};

// ─── Low-storage 2N schemes ──────────────────────────────────────────────────

/// Williamson 2N low-storage scheme with compile-time coefficients:
///   dU <- A_i dU + dt F(U, t0 + C_i dt);  U <- U + B_i dU
/// Requires A_0 == 0 (first register state is fully overwritten) and C_0 == 0.
template <typename S>
concept LowStorage2NScheme =
  requires(std::size_t i) {
    { S::order } -> std::convertible_to<unsigned>;
    { S::A.size() } -> std::convertible_to<std::size_t>;
    { S::A[i] } -> std::convertible_to<double>;
    { S::B[i] } -> std::convertible_to<double>;
    { S::C[i] } -> std::convertible_to<double>;
  } &&
  (S::A.size() >= 1) &&
  (S::A.size() == S::B.size()) && (S::A.size() == S::C.size()) &&
  (S::A[0] == 0.0) && (S::C[0] == 0.0);

/// Carpenter & Kennedy (1994), five-stage fourth-order 2N-storage RK4(5)
/// (NASA TM-109112, solution 3). A specific scheme, not a generic 2N method.
struct CarpenterKennedyRK45 {
  static constexpr unsigned order = 4;
  static constexpr std::array<double, 5> A{
      0.0,
      -567301805773.0 / 1357537059087.0,
      -2404267990393.0 / 2016746695238.0,
      -3550918686646.0 / 2091501179385.0,
      -1275806237668.0 / 842570457699.0,
  };
  static constexpr std::array<double, 5> B{
      1432997174477.0 / 9575080441755.0,
      5161836677717.0 / 13612068292357.0,
      1720146321549.0 / 2090206949498.0,
      3134564353537.0 / 4481467310338.0,
      2277821191437.0 / 14882151754819.0,
  };
  static constexpr std::array<double, 5> C{
      0.0,
      1432997174477.0 / 9575080441755.0,
      2526269341429.0 / 6820363183101.0,
      2006345519317.0 / 3224310063776.0,
      2802321613138.0 / 2924317926251.0,
  };
};

// ─── Butcher evolver ─────────────────────────────────────────────────────────

/// Explicit RK evolver driven by a Butcher tableau.
///
/// Per step (t0 = clock.t, dt = clock.dt):
///   background.beginStep
///   for i in stages:
///     Y_i = y0 + dt * sum_{j<i} a_ij k_j          (written fields only)
///     background evaluated on Y_i at t0 + c_i dt
///     synchronize law reads on Y_i (if footprint radius > 0)
///     k_i = 0; k_i += F(Y_i)                       (overwrite semantics)
///   y = y0 + dt * sum_i b_i k_i
///   background evaluated on y at t0 + dt
template <typename Config, law::DynamicalLaw L, typename BG, ButcherTableau Tableau>
class ButcherEvolver {
  using reads = typename L::reads;
  using writes = typename L::writes;

public:
  using input = Config;
  using output = Config;
  using law_type = L;
  using background_type = BG;
  using tableau = Tableau;
  static constexpr unsigned order = Tableau::order;

  ButcherEvolver(L law, BG background)
      : law_(std::move(law)), background_(std::move(background)) {}

  template <typename Context>
    requires law::RateLaw<L, Config, Context> &&
             law::BackgroundLaw<BG, Config, Context> &&
             BackendContext<Context> &&
             configuration::VectorSpaceTargets<writes>::value &&
             (reads::maxRadius == 0 ||
              requires(Context& ctx, Config& config) {
                ctx.template synchronize<reads>(config);
              })
  void apply(Context& ctx, Config& config) {
    ensureWorkspace(config);
    const auto& backend = ctx.backend();
    const double dt = config.clock.dt;
    const double t0 = config.clock.t;
    background_.beginStep(ctx, config);

    Config stage = config.template withFieldsFrom<writes>(*stageOwned_);
    for (std::size_t i = 0; i < Tableau::stages; ++i)
      kView_[i] = config.template withFieldsFrom<writes>(kOwned_[i]);

    for (std::size_t i = 0; i < Tableau::stages; ++i) {
      configuration::copy<writes>(backend, stage, config);
      for (std::size_t j = 0; j < i; ++j)
        if (Tableau::a[i][j] != 0.0)
          configuration::axpy<writes>(backend, stage, dt * Tableau::a[i][j], kView_[j]);

      background_.evaluateAt(ctx, stage, t0 + Tableau::c[i] * dt);

      if constexpr (reads::maxRadius > 0) {
        ctx.template synchronize<reads>(stage);
      }

      configuration::zero<writes>(backend, kView_[i]);
      law::accumulateRates(law_, ctx, stage, kView_[i], 1.0);
    }

    for (std::size_t i = 0; i < Tableau::stages; ++i)
      if (Tableau::b[i] != 0.0)
        configuration::axpy<writes>(backend, config, dt * Tableau::b[i], kView_[i]);

    background_.evaluateAt(ctx, config, t0 + dt);
  }

  const L& law() const { return law_; }
  const BG& background() const { return background_; }

private:
  /// First call allocates and fixes the reference structure; later calls
  /// validate the configuration against it before any view is built.
  void ensureWorkspace(const Config& config) {
    if (!stageOwned_) {
      stageOwned_.emplace(config.template cloneFields<writes>());
      kOwned_.reserve(Tableau::stages);
      kView_.reserve(Tableau::stages);
      for (std::size_t i = 0; i < Tableau::stages; ++i) {
        kOwned_.push_back(config.template cloneFields<writes>());
        kView_.push_back(kOwned_.back());
      }
      return;
    }
    if (!configuration::sameStructure<writes>(*stageOwned_, config))
      throw std::logic_error("ButcherEvolver: workspace is incompatible with the configuration");
  }

  L law_;
  BG background_;
  std::optional<Config> stageOwned_;
  std::vector<Config> kOwned_;  // own the stage-rate buffers
  std::vector<Config> kView_;   // persistent view slots, reassigned each step
};

// ─── Low-storage evolver ─────────────────────────────────────────────────────

/// Williamson 2N low-storage RK evolver.
///
/// Per step (t0 = clock.t, dt = clock.dt):
///   background.beginStep
///   for i in stages:
///     background evaluated on U at t0 + C_i dt
///     synchronize law reads on U (if footprint radius > 0)
///     dU = 0 if A_i == 0 else dU *= A_i
///     dU += dt * F(U)
///     U  += B_i dU
///   background evaluated on U at t0 + dt
template <typename Config, law::DynamicalLaw L, typename BG, LowStorage2NScheme Scheme>
class LowStorageEvolver {
  using reads = typename L::reads;
  using writes = typename L::writes;

public:
  using input = Config;
  using output = Config;
  using law_type = L;
  using background_type = BG;
  using scheme = Scheme;
  static constexpr unsigned order = Scheme::order;

  LowStorageEvolver(L law, BG background)
      : law_(std::move(law)), background_(std::move(background)) {}

  template <typename Context>
    requires law::RateLaw<L, Config, Context> &&
             law::BackgroundLaw<BG, Config, Context> &&
             BackendContext<Context> &&
             configuration::VectorSpaceTargets<writes>::value &&
             (reads::maxRadius == 0 ||
              requires(Context& ctx, Config& config) {
                ctx.template synchronize<reads>(config);
              })
  void apply(Context& ctx, Config& config) {
    ensureWorkspace(config);
    const auto& backend = ctx.backend();
    const double dt = config.clock.dt;
    const double t0 = config.clock.t;
    background_.beginStep(ctx, config);

    Config dU = config.template withFieldsFrom<writes>(*registerOwned_);

    for (std::size_t i = 0; i < Scheme::A.size(); ++i) {
      background_.evaluateAt(ctx, config, t0 + Scheme::C[i] * dt);

      if constexpr (reads::maxRadius > 0) {
        ctx.template synchronize<reads>(config);
      }

      if (Scheme::A[i] == 0.0) {
        configuration::zero<writes>(backend, dU);
      } else {
        configuration::scale<writes>(backend, dU, Scheme::A[i]);
      }
      law::accumulateRates(law_, ctx, config, dU, dt);
      configuration::axpy<writes>(backend, config, Scheme::B[i], dU);
    }

    background_.evaluateAt(ctx, config, t0 + dt);
  }

  const L& law() const { return law_; }
  const BG& background() const { return background_; }

private:
  void ensureWorkspace(const Config& config) {
    if (!registerOwned_) {
      registerOwned_.emplace(config.template cloneFields<writes>());
      return;
    }
    if (!configuration::sameStructure<writes>(*registerOwned_, config))
      throw std::logic_error("LowStorageEvolver: workspace is incompatible with the configuration");
  }

  L law_;
  BG background_;
  std::optional<Config> registerOwned_;
};

// ─── Aliases ─────────────────────────────────────────────────────────────────

template <typename Config, law::DynamicalLaw L, typename BG>
using ClassicRK4Evolver = ButcherEvolver<Config, L, BG, ClassicRK4>;

template <typename Config, law::DynamicalLaw L, typename BG>
using SSPRK3Evolver = ButcherEvolver<Config, L, BG, SSPRK3>;

template <typename Config, law::DynamicalLaw L, typename BG>
using Heun2Evolver = ButcherEvolver<Config, L, BG, Heun2>;

/// Default rate-law evolver: Carpenter-Kennedy RK4(5), one register.
template <typename Config, law::DynamicalLaw L, typename BG>
using LowStorageRK4Evolver = LowStorageEvolver<Config, L, BG, CarpenterKennedyRK45>;

} // namespace kosmic::core::evolution
