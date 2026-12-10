#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace kosmic::core::strategy {

/// Context for strategies that need no execution resources.
struct NullContext {};

/// A Strategy is a (possibly stateful) realization of a map S : X -> Y.
template <typename S>
concept Strategy = requires {
  typename S::input;
  typename S::output;
};

/// Out-of-place realization: produces a new object.
template <typename S, typename Context>
concept Mapping =
    Strategy<S> && requires(S &s, Context &ctx, const typename S::input &x) {
      { s.apply(ctx, x) } -> std::same_as<typename S::output>;
    };

/// In-place realization of an endomorphism X -> X: mutates its argument.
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

/// Optional: strategy with runtime state that must survive a checkpoint.
/// Persisted as an opaque named, versioned byte blob.
template <typename S>
concept PersistentStrategy =
    Strategy<S> &&
    requires(const S &cs, S &s, std::vector<std::byte> &out, std::span<const std::byte> in) {
      { S::stateName } -> std::convertible_to<std::string_view>;
      { S::stateVersion } -> std::convertible_to<std::uint32_t>;
      cs.saveState(out);
      s.loadState(in);
    };

namespace detail {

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
