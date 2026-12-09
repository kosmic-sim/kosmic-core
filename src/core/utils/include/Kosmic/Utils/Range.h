#pragma once

#include <cstddef>

namespace kosmic::core::utils {

/// Half-open flat index range [begin, end).
/// Untyped by design: the currency of execution policies.
/// Typed index spaces (lattice) convert to it explicitly.
struct Range {
  std::size_t begin = 0;
  std::size_t end = 0;
  constexpr std::size_t size() const { return end - begin; }
};

} // namespace kosmic::core::utils
