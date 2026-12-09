#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace kosmic::core::utils {

/// Compile-time string usable as a non-type template parameter (C++20).
///
/// Being a structural type (public members, no user-provided copy semantics),
/// it can appear in a template argument list, so a string literal becomes part
/// of a type's identity: Field<"phi", ...> and Field<"chi", ...> are distinct.
template <std::size_t N> struct FixedString {
  char value[N]{}; // includes the trailing '\0'

  constexpr FixedString(const char (&str)[N]) { std::copy_n(str, N, value); }

  constexpr std::string_view view() const { return {value, N - 1}; }
};

template <std::size_t N, std::size_t M>
constexpr bool operator==(const FixedString<N> &lhs,
                          const FixedString<M> &rhs) {
  return lhs.view() == rhs.view();
}

template <std::size_t N>
constexpr bool allDistinct(const std::array<std::string_view, N> &names) {
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = i + 1; j < N; ++j)
      if (names[i] == names[j]) return false;
  return true;
}

} // namespace kosmic::core::utils
