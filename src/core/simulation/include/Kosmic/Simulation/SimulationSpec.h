#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

/// Description of a complete simulation: an ordered chain
///   Stage_0 -T_0-> Stage_1 -T_1-> ... -T_{n-1}-> Stage_n
/// type-checked at compile time. Owns stage specifications and transitions;
/// holds no execution state.
namespace kosmic::core::simulation {

namespace detail {

/// T_i maps Stage_i's configuration type to Stage_{i+1}'s, for every i.
template <typename StagesT, typename TransitionsT, std::size_t... I>
consteval bool chainValid(std::index_sequence<I...>) {
  return ((std::is_same_v<typename std::tuple_element_t<I, TransitionsT>::input,
                          typename std::tuple_element_t<I, StagesT>::config_type> &&
           std::is_same_v<typename std::tuple_element_t<I, TransitionsT>::output,
                          typename std::tuple_element_t<I + 1, StagesT>::config_type>) &&
          ...);
}

} // namespace detail

template <typename StageTuple, typename TransitionTuple>
struct SimulationSpec;

/// @tparam Stages       StageSpec types, in execution order (at least one)
/// @tparam Transitions  exactly one fewer than stages; Transitions[i] maps
///                      Stages[i]::config_type to Stages[i+1]::config_type
template <typename... Stages, typename... Transitions>
struct SimulationSpec<std::tuple<Stages...>, std::tuple<Transitions...>> {
  static_assert(sizeof...(Stages) >= 1, "SimulationSpec: at least one stage is required");
  static_assert(sizeof...(Transitions) + 1 == sizeof...(Stages),
                "SimulationSpec: exactly one transition between consecutive stages");
  static_assert(detail::chainValid<std::tuple<Stages...>, std::tuple<Transitions...>>(
                    std::make_index_sequence<sizeof...(Transitions)>{}),
                "SimulationSpec: transition types do not chain the stage configuration types");

  static constexpr std::size_t stageCount = sizeof...(Stages);

  template <std::size_t I>
  using stage_type = std::tuple_element_t<I, std::tuple<Stages...>>;

  template <std::size_t I>
  using config_type = typename stage_type<I>::config_type;

  std::tuple<Stages...> stages;
  std::tuple<Transitions...> transitions;
};

} // namespace kosmic::core::simulation
