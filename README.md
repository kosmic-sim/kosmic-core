# Kosmic Core (`kosmic-sim/kosmic-core`)

Header-only C++20 core runtime for the **Kosmic** cosmological field-theory simulator. Contains all **14 core modules** (`src/core/`) and their full **CTest unit & compile-fail test suite** (`tests/core/`).

## 14 Core Modules (`src/core/`)

1. `utils/` (`Kosmic::Utils`): `FixedString`, `CheckedArithmetic`, `CounterRNG`, `Gaussian`, `Math`, `Portability`, `Range`.
2. `strategy/` (`Kosmic::Strategy`): `Strategy`, `Compose`, `Sequence`.
3. `spacetime/` (`Kosmic::Spacetime`): `Geometry`, `Spacetime` (metric signatures & domains).
4. `lattice/` (`Kosmic::Lattice`): `UniformLattice`, `LocalLattice`, `Decomposition`, `Discretizer`, `UniformDiscretizer`, `Index`, `Lattice`, `Placement`, `StorageLattice`.
5. `theory/` (`Kosmic::Theory`): `Field`, `Sector`, `Conjugate` (compile-time theory & conjugate-pair descriptors).
6. `law/` (`Kosmic::Law`): `DynamicalLaw`, `BackgroundLaw`, `RateLaw`, `SeparableHamiltonianLaw`, `LawCapabilities`.
7. `execution/` (`Kosmic::Execution`): `Backend`, `Serial` (execution/memory-space tags).
8. `configuration/` (`Kosmic::Configuration`): `FieldConfiguration`, `FieldStorage`, `SectorStorage`, `ConfigurationAlgebra`, `Clock`, `Traversal`, `WriteTargets`.
9. `operators/` (`Kosmic::Operators`): `FiniteDifference`, `StencilGeometry`.
10. `context/` (`Kosmic::Context`): `BoundaryCondition`, `GhostFill`, `SingleProcessContext`.
11. `evolution/` (`Kosmic::Evolution`): `Evolver`, `RungeKuttaEvolver`, `SplittingEvolver`.
12. `stage/` (`Kosmic::Stage`): `Stage`, `StageLimit`, `TimeStepController`, `Constraint`, `Recorder`, `Logger`, `Initializer`, `LatticeHistory`, `LatticeStrategy`.
13. `simulation/` (`Kosmic::Simulation`): `Simulator`, `SimulationSpec`, `Transition`.
14. `setup/` (`Kosmic::Setup`): `SimulationSetup`, `Initializer`, `X`.

## Key Updates Included

- **GCC 12+ / C++20 `constexpr` Fix** (`DynamicalLaw.h`): Marked `radii[]` inside `ReadSet::maxRadius` as `constexpr` so `ReadSet::maxRadius` evaluates as a true constant expression across GCC 12+, Clang, and MSVC.
- **Periodic Boundary Semantics Fix** (`UniformLattice.h`): `UniformLattice::isBoundary(GlobalSite, axis, side)` now returns `false` on periodic axes (`geometry_.domain().periodic[axis] == true`), resolving the `UniformLattice` slab-geometry boundary check.
- **Umbrella `Kosmic::Core` CMake Target** (`src/core/CMakeLists.txt` + root `CMakeLists.txt`): Exposes `Kosmic::Core` linking all 14 `Kosmic::*` modules for single-line `target_link_libraries(... PRIVATE Kosmic::Core)` consumption in `kosmic-stdlib` and `kosmic-plugins`.

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

All 20 runtime unit tests in `tests/core/` have been compile- and execution-verified with zero warnings under `g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic`.
