#pragma once

#include <Kosmic/Utils/Portability.h>

#include <array>
#include <cstddef>
#include <stdexcept>

/// Host-precomputed geometric factors for finite-difference stencils.
///
/// Kernels capture a StencilGeometry by value instead of querying the lattice
/// (no per-site division; no host-only lattice members inside kernels).
/// Uniform spacing per axis only; non-uniform rectilinear stencils need
/// per-node factors and are not provided here.
namespace kosmic::core::operators {

template <unsigned D>
struct StencilGeometry {
  std::array<double, D> inverseSpacing{};         // 1 / dx_a
  std::array<double, D> inverseSpacingSquared{};  // 1 / dx_a^2
};

/// Builds the stencil geometry of a global uniform lattice (spacing(axis))
/// or of a local lattice over one (global().spacing(axis)). Host-only.
template <typename L>
  requires requires(const L& l) { l.spacing(std::size_t{0}); } ||
           requires(const L& l) { l.global().spacing(std::size_t{0}); }
StencilGeometry<L::dimension> stencilGeometry(const L& lattice) {
  StencilGeometry<L::dimension> g;
  for (std::size_t a = 0; a < L::dimension; ++a) {
    double h = 0.0;
    if constexpr (requires { lattice.spacing(a); }) {
      h = lattice.spacing(a);
    } else {
      h = lattice.global().spacing(a);
    }
    if (!(h > 0.0)) throw std::invalid_argument("stencilGeometry: spacing must be positive");
    g.inverseSpacing[a] = 1.0 / h;
    g.inverseSpacingSquared[a] = 1.0 / (h * h);
  }
  return g;
}

/// |v|^2 for real values and for complex types exposing real()/imag().
template <typename V>
KOSMIC_FUNCTION double normSquared(const V& v) {
  if constexpr (requires { v.real(); v.imag(); }) {
    return static_cast<double>(v.real() * v.real() + v.imag() * v.imag());
  } else {
    return static_cast<double>(v * v);
  }
}

} // namespace kosmic::core::operators
