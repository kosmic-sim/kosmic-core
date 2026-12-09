#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace kosmic::core::utils {

inline std::size_t checkedAdd(std::size_t a, std::size_t b, const char* what) {
  if (a > std::numeric_limits<std::size_t>::max() - b) throw std::overflow_error(what);
  return a + b;
}

inline std::size_t checkedMul(std::size_t a, std::size_t b, const char* what) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) throw std::overflow_error(what);
  return a * b;
}

} // namespace kosmic::core::utils
