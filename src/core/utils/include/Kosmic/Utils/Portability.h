#pragma once

/// Portability macros for code that runs inside kernels.
///
/// Standard C++ builds: all macros have host-only defaults. A device backend
/// sets them build-wide through interface compile definitions (see
/// backends/kokkos/portability), so every translation unit agrees:
///   KOSMIC_PORTABILITY_HEADER  header defining the backend's macros
///   KOSMIC_FUNCTION            host/device function annotation
///   KOSMIC_LAMBDA              host/device capture-by-value lambda
///
/// Rules for kernel code (core and physics plugins alike):
///  - functions called inside kernels are marked KOSMIC_FUNCTION;
///  - kernel lambdas are written KOSMIC_LAMBDA(Type arg) { ... } with
///    concrete parameter types (no `auto` parameters);
///  - kernel lambdas are defined in named, non-private functions, never
///    inside another lambda (device-lambda restrictions of CUDA/HIP);
///  - captured objects are trivially copyable handles/descriptors.
///
/// KOSMIC_FUNCTION is not `inline`: in-class member definitions are
/// implicitly inline, and header-defined free functions add `inline`
/// explicitly.
#ifdef KOSMIC_PORTABILITY_HEADER
#include KOSMIC_PORTABILITY_HEADER
#endif

#ifndef KOSMIC_FUNCTION
#define KOSMIC_FUNCTION
#endif

#ifndef KOSMIC_LAMBDA
#define KOSMIC_LAMBDA [=]
#endif
