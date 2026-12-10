# Declares a header-only core module.
#   target : CMake target name (e.g. KosmicLattice)
#   alias  : namespaced alias suffix (e.g. Lattice -> Kosmic::Lattice)
#   ARGN   : Kosmic:: targets this module depends on
function(kosmic_add_header_module target alias)
  add_library(${target} INTERFACE)
  add_library(Kosmic::${alias} ALIAS ${target})
  target_include_directories(${target}
    INTERFACE
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
  )
  target_compile_features(${target} INTERFACE cxx_std_20)
  if(ARGN)
    target_link_libraries(${target} INTERFACE ${ARGN})
  endif()
endfunction()

# Order follows dependencies.
add_subdirectory(utils)
add_subdirectory(strategy)
add_subdirectory(spacetime)
add_subdirectory(lattice)
add_subdirectory(theory)
add_subdirectory(law)
add_subdirectory(execution)
add_subdirectory(configuration)
add_subdirectory(serialization)
add_subdirectory(operators)
add_subdirectory(context)
add_subdirectory(evolution)
add_subdirectory(stage)
add_subdirectory(simulation)
add_subdirectory(setup)

# Umbrella target linking all 14 core modules.
add_library(kosmic_core INTERFACE)
add_library(Kosmic::Core ALIAS kosmic_core)
target_link_libraries(kosmic_core INTERFACE
  Kosmic::Utils
  Kosmic::Strategy
  Kosmic::Spacetime
  Kosmic::Lattice
  Kosmic::Theory
  Kosmic::Law
  Kosmic::Execution
  Kosmic::Configuration
  Kosmic::Serialization
  Kosmic::Operators
  Kosmic::Context
  Kosmic::Evolution
  Kosmic::Stage
  Kosmic::Simulation
  Kosmic::Setup
)
