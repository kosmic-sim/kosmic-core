#pragma once

#include <Kosmic/Law/DynamicalLaw.h>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

/// Iteration over the distinct (sector, field) targets of a law's WriteSet.
///
/// A WriteSet may contain the same target several times (several terms
/// accumulating into one field). Configuration-level operations must visit
/// each target exactly once; otherwise e.g. an axpy would be applied twice.
namespace kosmic::core::configuration {

namespace detail {

/// True if the I-th write is the first occurrence of its (sector, field).
template <std::size_t I, typename... W>
consteval bool isFirstTarget() {
  using T = std::tuple_element_t<I, std::tuple<W...>>;
  constexpr bool same[] = {(std::is_same_v<typename W::sector, typename T::sector> &&
                            std::is_same_v<typename W::field, typename T::field>)...};
  for (std::size_t j = 0; j < I; ++j)
    if (same[j]) return false;
  return true;
}

} // namespace detail

/// Calls fn.template operator()<Sector, Field>() once per distinct target,
/// in first-occurrence order. Use with a templated lambda:
///   forEachWriteTarget(Writes{}, [&]<typename S, typename F>() { ... });
template <typename... W, typename Fn>
void forEachWriteTarget(law::WriteSet<W...>, Fn&& fn) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    ((detail::isFirstTarget<I, W...>()
          ? fn.template operator()<typename W::sector, typename W::field>()
          : void()),
     ...);
  }(std::index_sequence_for<W...>{});
}

} // namespace kosmic::core::configuration
