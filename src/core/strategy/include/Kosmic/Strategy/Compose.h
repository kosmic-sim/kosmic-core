#pragma once

#include <Kosmic/Strategy/Strategy.h>

#include <concepts>
#include <cstddef>
#include <tuple>
#include <utility>

namespace kosmic::core::strategy {

namespace detail {

/// True if each step's output type is the next step's input type.
template <typename... S> struct Chainable : std::true_type {};

template <typename A, typename B, typename... Rest>
struct Chainable<A, B, Rest...>
    : std::bool_constant<std::same_as<typename A::output, typename B::input> &&
                         Chainable<B, Rest...>::value> {};

template <typename... S>
using Last = std::tuple_element_t<sizeof...(S) - 1, std::tuple<S...>>;

} // namespace detail

/// Heterogeneous composition: S_n ∘ ... ∘ S_2 ∘ S_1.
///
/// Steps may differ in input/output types and in form (in-place or mapping);
/// the chain X -> Y -> Z -> ... is checked at compile time. Steps keep their
/// own state across calls.
///
/// Aliasing-safe signature selection (types tell the truth):
///  - If every step is a Mapping (or First is a Mapping producing a fresh
///    intermediate type different from input), exposes
///      output apply(Context&, const input&)
///    without copying or mutating the caller's input.
///  - If any step is InPlace and input == output, exposes
///      void apply(Context&, input&)
///    acting directly on the caller's object (no half-aliased handle copy).
///  - If First is InPlace and input != output, exposes
///      output apply(Context&, input&)
///    so mutation of the caller's input is explicit in the signature.
template <Strategy First, Strategy... Rest>
  requires detail::Chainable<First, Rest...>::value
class Pipeline {
public:
  using input = typename First::input;
  using output = typename detail::Last<First, Rest...>::output;

  Pipeline() = default;
  explicit Pipeline(First first, Rest... rest)
      : steps_(std::move(first), std::move(rest)...) {}

  /// Pure mapping form: every step is a Mapping.
  template <typename Context>
    requires(Mapping<First, Context> && (Mapping<Rest, Context> && ...))
  output apply(Context &ctx, const input &x) {
    return std::apply(
        [&](auto &...step) { return chainMapping(ctx, x, step...); }, steps_);
  }

  /// Heterogeneous mapping form where First produces a fresh intermediate value
  /// (input != output) and subsequent steps may act in place on that new value.
  template <typename Context>
    requires(!(Mapping<First, Context> && (Mapping<Rest, Context> && ...)) &&
             !std::same_as<input, output> &&
             Mapping<First, Context> &&
             (Applicable<Rest, Context> && ...))
  output apply(Context &ctx, const input &x) {
    return std::apply(
        [&](auto &first, auto &...rest) {
          return chainByValue(ctx, first.apply(ctx, x), rest...);
        },
        steps_);
  }

  /// In-place endomorphism form: at least one step is InPlace and input == output.
  /// Mutates caller's object directly; never takes const input&.
  template <typename Context>
    requires(!(Mapping<First, Context> && (Mapping<Rest, Context> && ...)) &&
             std::same_as<input, output> &&
             Applicable<First, Context> &&
             (Applicable<Rest, Context> && ...))
  void apply(Context &ctx, input &x) {
    std::apply([&](auto &...step) { (applyStepInPlace(ctx, x, step), ...); },
               steps_);
  }

  /// Mutating heterogeneous form: First is InPlace and input != output.
  template <typename Context>
    requires(!Mapping<First, Context> &&
             !std::same_as<input, output> &&
             InPlace<First, Context> &&
             (Applicable<Rest, Context> && ...))
  output apply(Context &ctx, input &x) {
    return std::apply(
        [&](auto &first, auto &...rest) {
          first.apply(ctx, x);
          return chainRest(ctx, x, rest...);
        },
        steps_);
  }

  /// Access to an individual step (e.g. to inspect or configure its state).
  template <std::size_t I> auto &step() { return std::get<I>(steps_); }
  template <std::size_t I> const auto &step() const { return std::get<I>(steps_); }

private:
  std::tuple<First, Rest...> steps_;

  template <typename Context, typename T>
  static T chainMapping(Context &, T x) {
    return x;
  }

  template <typename Context, typename T, typename S, typename... More>
  static auto chainMapping(Context &ctx, const T &x, S &s, More &...more) {
    return chainMapping(ctx, s.apply(ctx, x), more...);
  }

  template <typename Context, typename T>
  static T chainByValue(Context &, T x) {
    return x;
  }

  template <typename Context, typename T, typename S, typename... More>
  static auto chainByValue(Context &ctx, T x, S &s, More &...more) {
    return chainByValue(ctx, detail::applyByValue(s, ctx, std::move(x)), more...);
  }

  template <typename Context, typename T, typename S>
  static void applyStepInPlace(Context &ctx, T &x, S &s) {
    if constexpr (Mapping<S, Context>) {
      x = s.apply(ctx, x);
    } else {
      s.apply(ctx, x);
    }
  }

  template <typename Context, typename T, typename S, typename... More>
  static auto chainRest(Context &ctx, T &x, S &s, More &...more) {
    if constexpr (!Mapping<S, Context> && InPlace<S, Context> &&
                  std::same_as<typename S::output, T>) {
      s.apply(ctx, x);
      return chainRest(ctx, x, more...);
    } else {
      return chainByValue(ctx, s.apply(ctx, x), more...);
    }
  }
};

/// Binary composition B ∘ A, kept as a readable alias.
template <Strategy A, Strategy B> using Compose = Pipeline<A, B>;

} // namespace kosmic::core::strategy
