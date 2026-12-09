#pragma once

#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Utils/FixedString.h>
#include <string_view>
#include <type_traits>

namespace kosmic::core::theory {


/// struct for sectors with no configurable parameter
struct NoParameters {};

/// Compile-time description of physical subsystem.
///
/// @tparam Name    Unique sector identifier; JSON spec and checkpoint key.
/// @tparam Fields  FieldSet of the sector's degrees of freedom.
/// @tparam Parameters  Aggregate holding the sector's couplings and constants
///                     (e.g. lambda, v, gauge coupling e).
///                     Default-constructible so it can be filled from the JSON
///                     spec at runtime
///
/// Holds no data and no dynamics; evolution is attached separately.
template <utils::FixedString Name,
          FieldSetType Fields,
          ConjugateSetType Conjugates = ConjugateSet<>,
          typename Parameters = NoParameters>
  requires std::is_default_constructible_v<Parameters>
struct Sector {
  static_assert(detail::pairsInFieldSet<Fields>(Conjugates{}),
                "Sector: every conjugate pair must reference fields of this sector");
  static_assert(detail::pairsDisjoint(Conjugates{}),
                "Sector: a field may appear in at most one conjugate pair");

  using fields = Fields;
  using conjugates = Conjugates;
  using parameters = Parameters;
  static constexpr std::string_view name = Name.view();
};


template <typename T> struct IsSector : std::false_type {};

template <utils::FixedString Name, FieldSetType Fields,
          ConjugateSetType Conjugates, typename Parameters>
struct IsSector<Sector<Name, Fields, Conjugates, Parameters>> : std::true_type {};

template <typename T>
concept SectorType = IsSector<T>::value;


} // namespace kosmic::core::theory
