#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Utils/Math.h>

#include <array>
#include <cstddef>
#include <stdexcept>

/// Boundary conditions for ghost layers beyond PHYSICAL_BOUNDARY faces.
///
/// Runtime policies (selected from the JSON spec), one per face
/// [axis][side]. Node-centred: bounded axes have nodes on both endpoints
/// (UniformLattice), and reflections mirror about the boundary node.
///
/// For a ghost at depth k (1 = adjacent to the boundary node):
///   ZERO_GRADIENT : ghost = boundary node value
///   REFLECT_EVEN  : ghost = value at depth k inside (mirror about the node)
///   REFLECT_ODD   : ghost = -(value at depth k inside)
///   DIRICHLET     : ghost = constant `value`
/// UNSPECIFIED on a physical face is a setup error.
namespace kosmic::core::context {

enum class BoundaryKind { UNSPECIFIED, ZERO_GRADIENT, REFLECT_EVEN, REFLECT_ODD, DIRICHLET };

struct BoundaryPolicy {
  BoundaryKind kind = BoundaryKind::UNSPECIFIED;
  double value = 0.0;  // DIRICHLET only

  /// Host-side validation.
  void validate() const {
    if (kind == BoundaryKind::DIRICHLET && !utils::math::isFinite(value))
      throw std::invalid_argument("BoundaryPolicy: Dirichlet value must be finite");
  }

  constexpr bool needsArithmetic() const {
    return kind == BoundaryKind::REFLECT_ODD || kind == BoundaryKind::DIRICHLET;
  }
  constexpr bool isReflection() const {
    return kind == BoundaryKind::REFLECT_EVEN || kind == BoundaryKind::REFLECT_ODD;
  }
};

/// Policies for every face: policies[axis][0] = LOWER, [axis][1] = UPPER.
/// Entries for non-physical faces are ignored.
template <std::size_t D>
using BoundaryPolicies = std::array<std::array<BoundaryPolicy, 2>, D>;

/// Same policy on every face.
template <std::size_t D>
BoundaryPolicies<D> uniformBoundary(BoundaryPolicy policy) {
  BoundaryPolicies<D> p;
  for (auto& axis : p) axis = {policy, policy};
  return p;
}

} // namespace kosmic::core::context
