#include <Kosmic/Utils/FixedString.h>
#include <Kosmic/Utils/FixedString.h>

#include <array>
#include <string_view>

using namespace kosmic::core::utils;

// 1. allDistinct returns true for an empty array and for distinct names;
//    false when any two names coincide.
static_assert(allDistinct(std::array<std::string_view, 0>{}));
static_assert(allDistinct(std::array<std::string_view, 1>{"phi"}));
static_assert(allDistinct(std::array<std::string_view, 3>{"phi", "pi", "chi"}));
static_assert(!allDistinct(std::array<std::string_view, 2>{"phi", "phi"}));
static_assert(!allDistinct(std::array<std::string_view, 3>{"phi", "pi", "phi"}));
static_assert(!allDistinct(std::array<std::string_view, 3>{"phi", "chi", "chi"}));

// FixedString structural equality sanity checks.
static_assert(FixedString{"phi"} == FixedString{"phi"});
static_assert(!(FixedString{"phi"} == FixedString{"chi"}));
static_assert(FixedString{"phi"}.view() == "phi");

int main() { return 0; }
