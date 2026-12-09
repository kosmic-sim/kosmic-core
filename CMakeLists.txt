cmake_minimum_required(VERSION 3.24)
project(kosmic_core VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KOSMIC_BUILD_TESTS "Build kosmic-core tests" ON)

add_subdirectory(src/core)

if(KOSMIC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
