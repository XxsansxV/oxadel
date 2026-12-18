cmake_minimum_required(VERSION 3.16)
project(oxadel VERSION 1.0.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXCompilerFlag)
find_package(Threads REQUIRED)

add_library(oxadel
    src/oxadel_core.cpp
    src/oxadel_crc.cpp
    src/oxadel_color.cpp
    src/oxadel_wavelet.cpp
    src/oxadel_entropy.cpp
    src/oxadel_anti_rot.cpp
    src/oxadel_palette.cpp
    src/oxadel_predictive.cpp
    src/oxadel_simd_avx2.cpp
    src/oxadel_c.cpp)
add_library(OXADEL::oxadel ALIAS oxadel)
target_compile_features(oxadel PUBLIC cxx_std_17)
target_include_directories(oxadel
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(oxadel PRIVATE Threads::Threads)
set_target_properties(oxadel PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(oxadel PRIVATE OXADEL_BUILDING_DLL PUBLIC OXADEL_SHARED)
endif()

# ARM64 hardware CRC-32C instructions (runtime-dispatched via getauxval / Apple Silicon / Win64)
if(NOT EMSCRIPTEN AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
    if(NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        check_cxx_compiler_flag("-march=armv8-a+crc" OXADEL_COMPILER_HAS_ARM_CRC)
        if(OXADEL_COMPILER_HAS_ARM_CRC)
            set_property(SOURCE src/oxadel_crc.cpp APPEND PROPERTY COMPILE_OPTIONS "-march=armv8-a+crc")
        endif()
    endif()
endif()

# Ensure cross-architecture IEEE-754 float determinism in CDF 9/7 wavelet lifting
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    check_cxx_compiler_flag("-ffp-contract=off" OXADEL_COMPILER_HAS_FP_CONTRACT_OFF)
    if(OXADEL_COMPILER_HAS_FP_CONTRACT_OFF)
        set_property(SOURCE src/oxadel_color.cpp APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
        set_property(SOURCE src/oxadel_wavelet.cpp APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endif()

# Runtime-dispatched x86-64 AVX2 SIMD kernels (baseline binary stays portable SSE2)
if(NOT EMSCRIPTEN AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(MSVC)
        target_compile_definitions(oxadel PRIVATE OXADEL_ENABLE_AVX2=1)
        set_property(SOURCE src/oxadel_simd_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "/arch:AVX2")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        check_cxx_compiler_flag("-mavx2" OXADEL_COMPILER_HAS_AVX2)
        if(OXADEL_COMPILER_HAS_AVX2)
            target_compile_definitions(oxadel PRIVATE OXADEL_ENABLE_AVX2=1)
            set_property(SOURCE src/oxadel_simd_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "-mavx2")
            if(OXADEL_COMPILER_HAS_FP_CONTRACT_OFF)
                set_property(SOURCE src/oxadel_simd_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
            endif()
        endif()
    endif()
endif()

option(OXADEL_BUILD_CLI "Build standalone zero-dependency native oxadel-cli binary" ON)
if(OXADEL_BUILD_CLI)
    add_executable(oxadel_cli tools/oxadel_cli.c)
    set_target_properties(oxadel_cli PROPERTIES OUTPUT_NAME oxadel-cli)
    target_link_libraries(oxadel_cli PRIVATE OXADEL::oxadel)
    install(TARGETS oxadel_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

option(OXADEL_BUILD_TESTS "Build standalone Oxadel C++ tests" ON)
if(OXADEL_BUILD_TESTS)
    enable_testing()

    add_executable(oxadel_abi_matrix_test tests/test_abi_matrix.cpp)
    target_compile_features(oxadel_abi_matrix_test PRIVATE cxx_std_17)
    target_link_libraries(oxadel_abi_matrix_test PRIVATE OXADEL::oxadel)
    add_test(NAME oxadel_abi_matrix COMMAND oxadel_abi_matrix_test)

    add_executable(oxadel_palette_test tests/test_oxadel_palette.cpp src/oxadel_palette.cpp)
    target_compile_features(oxadel_palette_test PRIVATE cxx_std_17)
    target_include_directories(oxadel_palette_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME oxadel_palette COMMAND oxadel_palette_test)

    add_executable(oxadel_fuzz_parser_test tests/cpp/fuzz_oxadel_parser.cpp)
    target_compile_features(oxadel_fuzz_parser_test PRIVATE cxx_std_17)
    target_link_libraries(oxadel_fuzz_parser_test PRIVATE OXADEL::oxadel)
    add_test(NAME oxadel_fuzz_parser COMMAND oxadel_fuzz_parser_test)

    add_executable(oxadel_conformance_test tests/cpp/test_oxadel_conformance.cpp)
    target_compile_features(oxadel_conformance_test PRIVATE cxx_std_17)
    target_link_libraries(oxadel_conformance_test PRIVATE OXADEL::oxadel)
    add_test(NAME oxadel_conformance COMMAND oxadel_conformance_test)

    add_executable(oxadel_simd_parity_test
        tests/cpp/test_oxadel_simd_parity.cpp
        src/oxadel_core.cpp
        src/oxadel_crc.cpp
        src/oxadel_color.cpp
        src/oxadel_wavelet.cpp
        src/oxadel_anti_rot.cpp
        src/oxadel_simd_avx2.cpp)
    target_compile_features(oxadel_simd_parity_test PRIVATE cxx_std_17)
    target_include_directories(oxadel_simd_parity_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(oxadel_simd_parity_test PRIVATE Threads::Threads)
    if(OXADEL_COMPILER_HAS_AVX2)
        target_compile_definitions(oxadel_simd_parity_test PRIVATE OXADEL_ENABLE_AVX2=1)
    elseif(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_compile_definitions(oxadel_simd_parity_test PRIVATE OXADEL_ENABLE_AVX2=1)
    endif()
    add_test(NAME oxadel_simd_parity COMMAND oxadel_simd_parity_test)

    if(OXADEL_BUILD_CLI)
        add_test(
            NAME oxadel_cli_roundtrip
            COMMAND ${CMAKE_COMMAND}
                -DOXADEL_CLI=$<TARGET_FILE:oxadel_cli>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/cli_roundtrip.cmake)
    endif()
endif()

install(TARGETS oxadel EXPORT OxadelTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/oxadel.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/oxadel)
install(EXPORT OxadelTargets NAMESPACE OXADEL:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Oxadel)

write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/OxadelConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
configure_package_config_file(cmake/OxadelConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/OxadelConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Oxadel)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/OxadelConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/OxadelConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Oxadel)

set(CPACK_PACKAGE_NAME "Oxadel-SDK")
set(CPACK_PACKAGE_VENDOR "Oxadel contributors")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_FILE_NAME "Oxadel-SDK-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
if(WIN32)
    set(CPACK_GENERATOR ZIP)
else()
    set(CPACK_GENERATOR TGZ)
endif()
include(CPack)
