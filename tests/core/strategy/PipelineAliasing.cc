#include <Kosmic/Strategy/Compose.h>
#include <Kosmic/Strategy/Sequence.h>

#include <cassert>

using namespace kosmic::core::strategy;

struct ScaleMap {
  using input = int;
  using output = int;
  int factor = 2;
  int apply(NullContext&, const int& x) const { return x * factor; }
};

struct AddOneInPlace {
  using input = int;
  using output = int;
  void apply(NullContext&, int& x) const { x += 1; }
};

struct IntToDoubleMap {
  using input = int;
  using output = double;
  double apply(NullContext&, const int& x) const { return static_cast<double>(x) + 0.5; }
};

struct DoubleHalveInPlace {
  using input = double;
  using output = double;
  void apply(NullContext&, double& x) const { x *= 0.5; }
};

// Pure mapping pipeline -> Mapping (not InPlace)
using PureMapPipe = Pipeline<ScaleMap, ScaleMap>;
static_assert(Mapping<PureMapPipe, NullContext>);
// PureMapPipe is a Mapping (can be called with const input&).

// Mixed or in-place endomorphism pipeline -> InPlace (never exposes const Mapping)
using MixedEndoPipe = Pipeline<ScaleMap, AddOneInPlace>;
static_assert(InPlace<MixedEndoPipe, NullContext>);
static_assert(!Mapping<MixedEndoPipe, NullContext>);

// Heterogeneous pipeline starting with Mapping -> Mapping (const-safe on input)
using RegridLikePipe = Pipeline<IntToDoubleMap, DoubleHalveInPlace>;
static_assert(Mapping<RegridLikePipe, NullContext>);

int main() {
  NullContext ctx;

  PureMapPipe p1(ScaleMap{2}, ScaleMap{3});
  const int v = 5;
  assert(p1.apply(ctx, v) == 30);
  assert(v == 5);

  MixedEndoPipe p2(ScaleMap{2}, AddOneInPlace{});
  int m = 5;
  p2.apply(ctx, m);
  assert(m == 11);

  RegridLikePipe p3(IntToDoubleMap{}, DoubleHalveInPlace{});
  assert(p3.apply(ctx, v) == 2.75);
  assert(v == 5);

  return 0;
}
