#pragma once

#include <Kosmic/Theory/Field.h>
#include <Kosmic/Utils/FixedString.h>

#include <array>
#include <cstddef>
#include <string_view>
#include <type_traits>

namespace kosmic::core::theory {

/// Declares P as the canonical momentum conjugate to Q.
///
/// Requirement (checked at compile time): Q and P share a lattice placement,
/// so drift and kick act pointwise.
///
/// Value types may differ: for group-valued links U_i in SU(N) the momentum
/// E_i lives in the Lie algebra su(N), and the drift is U <- exp(i dt E) U.
/// How Q is updated from P is defined by the dynamics, not here.
template <FieldType Q, FieldType P>
  requires(Q::placement == P::placement)
struct Conjugate {
  using coordinate = Q;
  using momentum = P;
};

template <typename T>
struct IsConjugate : std::false_type {};

template <FieldType Q, FieldType P>
  requires(Q::placement == P::placement)
struct IsConjugate<Conjugate<Q, P>> : std::true_type {};

template <typename T>
concept ConjugateType = IsConjugate<T>::value;

/// Ordered set of canonical pairs belonging to one sector.
template <ConjugateType... Pairs>
struct ConjugateSet {
  static constexpr std::size_t size = sizeof...(Pairs);

  /// True if F is the coordinate of some pair.
  template <typename F>
  static constexpr bool hasCoordinate = (std::is_same_v<F, typename Pairs::coordinate> || ...);

  /// True if F is the momentum of some pair.
  template <typename F>
  static constexpr bool hasMomentum = (std::is_same_v<F, typename Pairs::momentum> || ...);
};

template <typename T>
struct IsConjugateSet : std::false_type {};

template <ConjugateType... Pairs>
struct IsConjugateSet<ConjugateSet<Pairs...>> : std::true_type {};

template <typename T>
concept ConjugateSetType = IsConjugateSet<T>::value;

namespace detail {

/// Every pair references fields of the given FieldSet (exact types).
template <FieldSetType Fields, ConjugateType... Pairs>
consteval bool pairsInFieldSet(ConjugateSet<Pairs...>) {
  return ((Fields::template has<typename Pairs::coordinate> &&
           Fields::template has<typename Pairs::momentum>) && ...);
}

/// No field appears in more than one pair, nor twice in one pair.
template <ConjugateType... Pairs>
consteval bool pairsDisjoint(ConjugateSet<Pairs...>) {
  return utils::allDistinct(std::array<std::string_view, 2 * sizeof...(Pairs)>{
      Pairs::coordinate::name..., Pairs::momentum::name...});
}

} // namespace detail

} // namespace kosmic::core::theory
