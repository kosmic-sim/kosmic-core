#pragma once

#include <concepts>
#include <type_traits>

namespace kosmic::core::strategy {

/// Context for strategies that need no execution resources.
struct NullContext {};

/// A Strategy is a (possibly stateful) realization of a map S : X -> Y.
///
/// Required: associated types `input` and `output`.
/// Not required: purity. A strategy instance may hold configuration and
/// mutable runtime state (e.g. timestep history, refinement bookkeeping,
/// solver workspace). Hence `apply` is a non-const member.
template <typename S>
concept Strategy = requires {
  typename S::input;
  typename S::output;
};

/// Out-of-place realization: produces a new object.
///   output apply(Context&, const input&)
/// Used when X != Y (discretizers, initializers, transitions, AMR changing
/// the lattice representation) or when a new object is genuinely wanted.
template <typename S, typename Context>
concept Mapping =
    Strategy<S> && requires(S &s, Context &ctx, const typename S::input &x) {
      { s.apply(ctx, x) } -> std::same_as<typename S::output>;
    };

/// In-place realization of an endomorphism X -> X: mutates its argument.
///   void apply(Context&, input&)
/// Used to avoid copying lattice data (numerical evolution operators).
template <typename S, typename Context>
concept InPlace =
    Strategy<S> && std::same_as<typename S::input, typename S::output> &&
    requires(S &s, Context &ctx, typename S::input &x) { s.apply(ctx, x); };

/// Usable in a given context, in either form.
template <typename S, typename Context>
concept Applicable = Mapping<S, Context> || InPlace<S, Context>;

/// Optional: strategy built from a runtime configuration (e.g. from JSON).
template <typename S>
concept Configurable = Strategy<S> && requires {
  typename S::configuration;
} && std::constructible_from<S, const typename S::configuration &>;

/// Optional: strategy with runtime state that must survive a checkpoint
/// (e.g. adaptive timestep controller). Without this, restarts are not
/// bit-exact for stateful strategies.
template <typename S, typename Archive>
concept PersistentStrategy =
    Strategy<S> && requires(const S &cs, S &s, Archive &out, Archive &in) {
      cs.save(out);
      s.load(in);
    };

namespace detail {

/// Applies one strategy to a value and returns the result by value,
/// whichever form the strategy implements. Values are moved, never copied:
/// field storage types are handles, so moving them is O(1).
template <typename S, typename Context>
  requires Applicable<S, Context>
typename S::output applyByValue(S &s, Context &ctx, typename S::input x) {
  if constexpr (InPlace<S, Context>) {
    s.apply(ctx, x);
    return x;
  } else {
    return s.apply(ctx, x);
  }
}

} // namespace detail

} // namespace kosmic::core::strategy
