#pragma once

#include <Kosmic/Strategy/Strategy.h>

#include <concepts>

namespace kosmic::core::stage {

/// Initializer : Lattice -> FieldConfiguration.
template <typename S, typename Context = strategy::NullContext>
concept Initializer = strategy::Mapping<S, Context> &&
  std::same_as<typename S::input, typename S::output::lattice_type>;

/// Transition : Configuration_A -> Configuration_B, links consecutive stages.
/// A and B may hold different sectors (e.g. inflaton -> radiation).
template <typename S, typename Context = strategy::NullContext>
concept Transition = strategy::Mapping<S, Context>;

} // namespace kosmic::core::stage
