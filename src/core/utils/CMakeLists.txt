kosmic_add_header_module(KosmicUtils Utils)

# With Kokkos, portability macros and the device math header apply build-wide:
# every core target links KosmicUtils, so every translation unit agrees.
if(KOSMIC_WITH_KOKKOS)
  target_link_libraries(KosmicUtils INTERFACE Kosmic::KokkosPortability)
endif()
