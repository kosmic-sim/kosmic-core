#pragma once

#include <Kosmic/Lattice/Placement.h>
#include <Kosmic/Utils/FixedString.h>
#include <Kosmic/Utils/FixedString.h>

#include <array>
#include <cstddef>
#include <string_view>
#include <type_traits>

namespace kosmic::core::theory {

using lattice::LatticePlacement;

/// Compile-time descriptor of a physical field. Holds no data.
///
/// @tparam Name       Unique identifier: type-level lookup, JSON spec key,
///                    checkpoint dataset name.
/// @tparam Placement  Lattice location of the degrees of freedom.
/// @tparam ValueType  Per-location value (double, complex, SU(N) matrix, ...).
template <utils::FixedString Name, LatticePlacement Placement, typename ValueType>
struct Field {
  using valueType = ValueType;
  static constexpr LatticePlacement placement = Placement;
  static constexpr std::string_view name = Name.view();
};

/// Trait: true only for specializations of Field<...>.
template <typename T>
struct IsField : std::false_type {};

template <utils::FixedString Name, LatticePlacement Placement, typename ValueType>
struct IsField<Field<Name, Placement, ValueType>> : std::true_type {};

template <typename T>
concept FieldType = IsField<T>::value;

/// Ordered, compile-time collection of Field descriptors with unique names.
template <FieldType... Fields>
struct FieldSet {
  static_assert(utils::allDistinct(std::array<std::string_view, sizeof...(Fields)>{Fields::name...}),
                "FieldSet: field names must be unique");

  static constexpr std::size_t size = sizeof...(Fields);

  /// True if a field with this name is in the set.
  static constexpr bool contains(std::string_view name) {
    return ((Fields::name == name) || ...);
  }

  /// True if exactly this Field type is in the set (name, placement and
  /// value type all match). Prefer this over contains() for validation.
  template <typename F>
  static constexpr bool has = (std::is_same_v<F, Fields> || ...);
};

template <typename T>
struct IsFieldSet : std::false_type {};

template <FieldType... Fields>
struct IsFieldSet<FieldSet<Fields...>> : std::true_type {};

template <typename T>
concept FieldSetType = IsFieldSet<T>::value;

} // namespace kosmic::core::theory
