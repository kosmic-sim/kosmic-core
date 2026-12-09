#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>

using namespace kosmic::core::execution;

int main() {
  auto a = HostMemory::allocate<double>("a", 4);
  auto b = a; // shares allocation
  b[0] = 1.0;
  if (a[0] != 1.0) return 1;

  auto c = a.clone(); // independent copy
  c[0] = 2.0;
  if (a[0] != 1.0) return 2;

  return 0;
}
