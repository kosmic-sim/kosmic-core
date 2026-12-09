#pragma once

#include <Kosmic/Strategy/Strategy.h>
#include <tuple>
#include <utility>

namespace kosmic::core::strategy {

/// Identity on X: I_X(x) = x.
/// Placeholder for conditionally constructed schemes:
///   using EmptyScheme = Sequence<Identity<ConfigT>>;
template <typename X> struct Identity {
  using input = X;
  using output = X;

  template <typename Context> void apply(Context &, X &) noexcept {}
};

/// Ordered in-place composition of endomorphisms on one type X.
///
/// The specialized, zero-overhead case of Pipeline used inside numerical
/// evolution operators. Order is significant (operator splitting):
///   Sequence<Drift, Kick, Drift>  -> leapfrog (drift-kick-drift)
///   Sequence<Kick, Drift, Kick>   -> a different scheme
template <Strategy First, Strategy... Rest>
  requires(std::same_as<typename First::input, typename First::output> &&
           (std::same_as<typename Rest::input, typename First::input> && ...) &&
           (std::same_as<typename Rest::output, typename First::input> && ...))
class Sequence {
public:
  using input = typename First::input;
  using output = input;

  Sequence() = default;
  explicit Sequence(First first, Rest... rest)
      : steps_(std::move(first), std::move(rest)...) {}

  template <typename Context>
    requires(InPlace<First, Context> && (InPlace<Rest, Context> && ...))
  void apply(Context &ctx, input &x) {
    // Comma fold: strictly left to right.
    std::apply([&](auto &...step) { (step.apply(ctx, x), ...); }, steps_);
  }

  template <std::size_t I> auto &step() { return std::get<I>(steps_); }

private:
  std::tuple<First, Rest...> steps_;
};

} // namespace kosmic::core::strategy
