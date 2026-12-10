# Registers one test executable per source file.
function(kosmic_add_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

# Registers a negative compile-fail test: target is excluded from the default
# build and CTest verifies that compiling it fails.
function(kosmic_add_compile_fail_test name source)
  add_library(${name} STATIC EXCLUDE_FROM_ALL ${source})
  target_link_libraries(${name} PRIVATE ${ARGN})
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${name} --config $<CONFIG>)
  set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
endfunction()

# ─── Utils ───────────────────────────────────────────────────────────────────

kosmic_add_test(FixedStringAndNames
  core/utils/FixedStringAndNames.cc
  Kosmic::Utils)

kosmic_add_test(CounterRNG
  core/utils/CounterRNG.cc
  Kosmic::Utils Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Execution ───────────────────────────────────────────────────────────────

kosmic_add_test(HandleSemantics
  core/execution/HandleSemantics.cc
  Kosmic::Execution)

# ─── Strategy ────────────────────────────────────────────────────────────────

kosmic_add_test(PipelineAliasing
  core/strategy/PipelineAliasing.cc
  Kosmic::Strategy)

# ─── Spacetime ───────────────────────────────────────────────────────────────

kosmic_add_test(Geometry
  core/spacetime/Geometry.cc
  Kosmic::Spacetime)

# ─── Lattice ─────────────────────────────────────────────────────────────────

kosmic_add_test(UniformLattice
  core/lattice/UniformLattice.cc
  Kosmic::Lattice)

kosmic_add_test(UniformDiscretizer
  core/lattice/UniformDiscretizer.cc
  Kosmic::Lattice)

kosmic_add_test(DecompositionAndLocalLattice
  core/lattice/DecompositionAndLocalLattice.cc
  Kosmic::Lattice)

# ─── Theory ──────────────────────────────────────────────────────────────────

kosmic_add_test(FieldCompilation
  core/theory/FieldCompilation.cc
  Kosmic::Theory)

kosmic_add_compile_fail_test(DuplicateFieldNames
  core/theory/compile_fail/DuplicateFieldNames.cc
  Kosmic::Theory)

# ─── Law ─────────────────────────────────────────────────────────────────────

kosmic_add_test(GlobalFootprint
  core/law/GlobalFootprint.cc
  Kosmic::Law)

kosmic_add_compile_fail_test(NestedGlobalFootprint
  core/law/compile_fail/NestedGlobalFootprint.cc
  Kosmic::Law)

# ─── Configuration ───────────────────────────────────────────────────────────

kosmic_add_test(FieldStorage
  core/configuration/FieldStorage.cc
  Kosmic::Configuration)

kosmic_add_test(FieldConfiguration
  core/configuration/FieldConfiguration.cc
  Kosmic::Configuration)

kosmic_add_test(HomogeneousStorage
  core/configuration/HomogeneousStorage.cc
  Kosmic::Configuration)

kosmic_add_compile_fail_test(DuplicateSectorNames
  core/configuration/compile_fail/DuplicateSectorNames.cc
  Kosmic::Configuration)

kosmic_add_compile_fail_test(FieldNotInSector
  core/configuration/compile_fail/FieldNotInSector.cc
  Kosmic::Configuration)

# ─── Context ─────────────────────────────────────────────────────────────────

kosmic_add_test(SingleProcessContext
  core/context/SingleProcessContext.cc
  Kosmic::Context Kosmic::Evolution Kosmic::Operators Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Evolution ───────────────────────────────────────────────────────────────

kosmic_add_test(SplittingEvolver
  core/evolution/SplittingEvolver.cc
  Kosmic::Evolution Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_test(RungeKuttaEvolver
  core/evolution/RungeKuttaEvolver.cc
  Kosmic::Evolution Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_test(SelfConsistentBackground
  core/evolution/SelfConsistentBackground.cc
  Kosmic::Evolution Kosmic::Context Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_compile_fail_test(SelfConsistentWithoutHostRead
  core/evolution/compile_fail/SelfConsistentWithoutHostRead.cc
  Kosmic::Evolution Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Stage ───────────────────────────────────────────────────────────────────

kosmic_add_test(StageExecutor
  core/stage/StageExecutor.cc
  Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Simulation ──────────────────────────────────────────────────────────────

kosmic_add_test(Simulator
  core/simulation/Simulator.cc
  Kosmic::Simulation Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_compile_fail_test(MismatchedTransitionTypes
  core/simulation/compile_fail/MismatchedTransitionTypes.cc
  Kosmic::Simulation Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_compile_fail_test(RecorderTupleSizeMismatch
  core/simulation/compile_fail/RecorderTupleSizeMismatch.cc
  Kosmic::Simulation Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Setup ───────────────────────────────────────────────────────────────────

kosmic_add_test(SimulationSetup
  core/setup/SimulationSetup.cc
  Kosmic::Setup Kosmic::Simulation Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

kosmic_add_compile_fail_test(MismatchedStage0Config
  core/setup/compile_fail/MismatchedStage0Config.cc
  Kosmic::Setup Kosmic::Simulation Kosmic::Stage Kosmic::Configuration Kosmic::Execution Kosmic::Lattice Kosmic::Spacetime Kosmic::Theory)

# ─── Serialization ───────────────────────────────────────────────────────────

kosmic_add_test(Serialization
  core/serialization/Serialization.cc
  Kosmic::Core)
