#include <Kosmic/Law/DynamicalLaw.h>

using namespace kosmic::core::law;

// Expected compile-fail: nested Global<Global<...>> is forbidden.
using BadNested = Global<Global<Star<1>>>;

int main() {
  (void)sizeof(BadNested);
  return 0;
}
