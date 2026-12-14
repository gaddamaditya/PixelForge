cmake_minimum_required(VERSION 3.20)
project(PixelForge_CPU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release build if not specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose build configuration" FORCE)
endif()

# ── Feature Detection: OpenMP ────────────────────────────────────────────────
option(ENABLE_OPENMP "Enable OpenMP multi-threading support" OFF)
if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        message(STATUS "[PixelForge CPU] OpenMP found: enabling multi-threading support")
    else()
        message(WARNING "[PixelForge CPU] OpenMP NOT found: parallel loops will fall back to scalar")
    endif()
else()
    message(STATUS "[PixelForge CPU] OpenMP disabled by default: parallel loops use scalar fallback")
    set(OpenMP_CXX_FOUND FALSE)
endif()

# ── Feature Detection: AVX2 / SIMD ───────────────────────────────────────────
include(CheckCXXCompilerFlag)
if(MSVC)
    check_cxx_compiler_flag("/arch:AVX2" COMPILER_SUPPORTS_AVX2)
    if(COMPILER_SUPPORTS_AVX2)
        set(AVX2_FLAGS "/arch:AVX2")
    endif()
else()
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
    check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)
    if(COMPILER_SUPPORTS_AVX2 AND COMPILER_SUPPORTS_FMA)
        set(AVX2_FLAGS "-mavx2" "-mfma")
    elseif(COMPILER_SUPPORTS_AVX2)
        set(AVX2_FLAGS "-mavx2")
    endif()
endif()

if(AVX2_FLAGS)
    message(STATUS "[PixelForge CPU] Compiler supports AVX2 flags: ${AVX2_FLAGS}")
else()
    message(WARNING "[PixelForge CPU] Compiler does NOT support AVX2 flags: AVX2 kernel will compile with runtime check")
endif()

# ── Core Sources & Includes ──────────────────────────────────────────────────
set(CPU_HEADERS
    include/image_types.h
    include/cpu_engine.h
    include/kernels/color_conversion.h
    include/kernels/gamma_correction.h
    include/kernels/convolution.h
    include/kernels/bilateral_filter.h
    include/kernels/ciede2000.h
    include/kernels/gamut_mapping.h
)

set(CPU_SOURCES
    src/cpu_engine.cpp
    src/kernels/color_conversion.cpp
    src/kernels/gamma_correction.cpp
    src/kernels/convolution.cpp
    src/kernels/bilateral_filter.cpp
    src/kernels/ciede2000.cpp
    src/kernels/gamut_mapping.cpp
)

# Static Library Target
add_library(pixelforge_cpu_static STATIC ${CPU_SOURCES} ${CPU_HEADERS})
target_include_directories(pixelforge_cpu_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pixelforge_cpu_static PUBLIC OpenMP::OpenMP_CXX)
endif()
if(AVX2_FLAGS)
    target_compile_options(pixelforge_cpu_static PRIVATE ${AVX2_FLAGS})
endif()

# Shared Library Target (for Python ctypes / dynamic linkage)
add_library(pixelforge_cpu SHARED ${CPU_SOURCES} ${CPU_HEADERS})
target_include_directories(pixelforge_cpu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_definitions(pixelforge_cpu PRIVATE PIXELFORGE_CPU_EXPORTS)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pixelforge_cpu PUBLIC OpenMP::OpenMP_CXX)
endif()
if(AVX2_FLAGS)
    target_compile_options(pixelforge_cpu PRIVATE ${AVX2_FLAGS})
endif()

# ── Test Executables ─────────────────────────────────────────────────────────
enable_testing()

add_executable(test_color_conversion tests/test_color_conversion.cpp)
target_link_libraries(test_color_conversion PRIVATE pixelforge_cpu_static)
add_test(NAME TestColorConversion COMMAND test_color_conversion)

add_executable(test_gamma_correction tests/test_gamma_correction.cpp)
target_link_libraries(test_gamma_correction PRIVATE pixelforge_cpu_static)
add_test(NAME TestGammaCorrection COMMAND test_gamma_correction)

add_executable(test_convolution tests/test_convolution.cpp)
target_link_libraries(test_convolution PRIVATE pixelforge_cpu_static)
add_test(NAME TestConvolution COMMAND test_convolution)

add_executable(test_bilateral_filter tests/test_bilateral_filter.cpp)
target_link_libraries(test_bilateral_filter PRIVATE pixelforge_cpu_static)
add_test(NAME TestBilateralFilter COMMAND test_bilateral_filter)

add_executable(test_ciede2000 tests/test_ciede2000.cpp)
target_link_libraries(test_ciede2000 PRIVATE pixelforge_cpu_static)
target_compile_definitions(test_ciede2000 PRIVATE
    PIXELFORGE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
)
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/tests/data" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME TestCIEDE2000 COMMAND test_ciede2000)

add_executable(test_gamut_mapping tests/test_gamut_mapping.cpp)
target_link_libraries(test_gamut_mapping PRIVATE pixelforge_cpu_static)
add_test(NAME TestGamutMapping COMMAND test_gamut_mapping)

# ── Benchmark Executables ────────────────────────────────────────────────────
add_executable(benchmark_color_conversion tests/benchmark_color_conversion.cpp)
target_link_libraries(benchmark_color_conversion PRIVATE pixelforge_cpu_static)

add_executable(benchmark_gamma_correction tests/benchmark_gamma_correction.cpp)
target_link_libraries(benchmark_gamma_correction PRIVATE pixelforge_cpu_static)

add_executable(benchmark_convolution tests/benchmark_convolution.cpp)
target_link_libraries(benchmark_convolution PRIVATE pixelforge_cpu_static)

add_executable(benchmark_bilateral_filter tests/benchmark_bilateral_filter.cpp)
target_link_libraries(benchmark_bilateral_filter PRIVATE pixelforge_cpu_static)

add_executable(benchmark_ciede2000 tests/benchmark_ciede2000.cpp)
target_link_libraries(benchmark_ciede2000 PRIVATE pixelforge_cpu_static)

add_executable(benchmark_gamut_mapping tests/benchmark_gamut_mapping.cpp)
target_link_libraries(benchmark_gamut_mapping PRIVATE pixelforge_cpu_static)
