#pragma once

#include "image_types.h"

namespace pixelforge {

enum class ExecutionMode {
    AUTO,
    SCALAR,
    OPENMP,
    AVX2
};

/**
 * @brief Checks if AVX2 instructions are supported by both the compiler and host CPU runtime.
 */
bool isAVX2Supported();

/**
 * @brief Checks if the environment variable PIXELFORGE_FORCE_SCALAR=1 is set to override AUTO mode.
 */
bool isForceScalarRequested();

/**
 * @brief Checks if OpenMP multithreading was enabled during compilation and available at runtime.
 */
bool isOpenMPSupported();

/**
 * @brief Configure the number of threads for OpenMP operations.
 * @param num_threads Number of threads (1..max_threads). If <= 0, resets to system default.
 */
void setNumThreads(int num_threads);

/**
 * @brief Returns the currently configured number of OpenMP threads.
 */
int getNumThreads();

/**
 * @brief Returns the maximum number of hardware threads available for OpenMP.
 */
int getMaxThreads();

// ── Raw Buffer Kernels (allocation separated from execution) ────────────────

/**
 * @brief Scalar reference RGB-to-grayscale conversion on pre-allocated buffers.
 * @param src Pointer to input RGB buffer (total_pixels * 3 bytes).
 * @param dst Pointer to pre-allocated output Grayscale buffer (total_pixels bytes).
 * @param total_pixels Number of pixels (width * height).
 */
void rgbToGrayscaleScalarKernel(const uint8_t* src, uint8_t* dst, size_t total_pixels);

/**
 * @brief OpenMP multi-threaded RGB-to-grayscale conversion on pre-allocated buffers.
 */
void rgbToGrayscaleOpenMPKernel(const uint8_t* src, uint8_t* dst, size_t total_pixels, int num_threads = 0);

/**
 * @brief AVX2 SIMD RGB-to-grayscale conversion on pre-allocated buffers with scalar tail.
 */
void rgbToGrayscaleAVX2Kernel(const uint8_t* src, uint8_t* dst, size_t total_pixels);

// ── Image Object APIs ───────────────────────────────────────────────────────

/**
 * @brief Convert an 8-bit 3-channel RGB image to an 8-bit 1-channel Grayscale image.
 * Formula: Y = round(0.299 * R + 0.587 * G + 0.114 * B)
 * 
 * @param input Input RGB image (width > 0, height > 0, channels == 3).
 * @param mode Target execution implementation variant.
 * @return Grayscale output image (same width and height, channels == 1).
 */
Image rgbToGrayscale(const Image& input, ExecutionMode mode = ExecutionMode::AUTO);

/**
 * @brief Scalar C++ reference implementation of RGB-to-Grayscale.
 */
Image rgbToGrayscaleScalar(const Image& input);

/**
 * @brief OpenMP multi-threaded parallel implementation of RGB-to-Grayscale.
 * Falls back to scalar if OpenMP was not enabled at compile-time.
 */
Image rgbToGrayscaleOpenMP(const Image& input, int num_threads = 0);

/**
 * @brief AVX2 SIMD vectorized implementation of RGB-to-Grayscale with a scalar tail.
 * Falls back to scalar if AVX2 is not supported by hardware/compiler.
 */
Image rgbToGrayscaleAVX2(const Image& input);

} // namespace pixelforge
