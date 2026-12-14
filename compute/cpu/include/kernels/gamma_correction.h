#pragma once

#include "image_types.h"
#include "kernels/color_conversion.h"

namespace pixelforge {

// ── Raw Buffer Kernels (allocation separated from execution) ────────────────

/**
 * @brief Scalar reference gamma correction on pre-allocated buffers.
 * Formula: output = round(255.0 * (input / 255.0) ^ gamma)
 *
 * @param src Pointer to input buffer (total_elements bytes).
 * @param dst Pointer to pre-allocated output buffer (total_elements bytes).
 * @param total_elements Total number of bytes across all pixels and channels (width * height * channels).
 * @param gamma Exponent factor (must be > 0.0f).
 */
void gammaCorrectionScalarKernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma);

/**
 * @brief OpenMP multi-threaded gamma correction on pre-allocated buffers.
 * Falls back to scalar if OpenMP is not available.
 *
 * @param src Pointer to input buffer (total_elements bytes).
 * @param dst Pointer to pre-allocated output buffer (total_elements bytes).
 * @param total_elements Total number of bytes across all pixels and channels.
 * @param gamma Exponent factor (must be > 0.0f).
 * @param num_threads Number of threads (0 = default).
 */
void gammaCorrectionOpenMPKernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma, int num_threads = 0);

/**
 * @brief AVX2 SIMD vectorized gamma correction using vector log/exp polynomial approximation.
 * Processes 8 elements per iteration in YMM registers with an exact scalar remainder tail.
 * Falls back to scalar if AVX2 is not supported by host CPU runtime or compiler.
 *
 * @param src Pointer to input buffer (total_elements bytes).
 * @param dst Pointer to pre-allocated output buffer (total_elements bytes).
 * @param total_elements Total number of bytes across all pixels and channels.
 * @param gamma Exponent factor (must be > 0.0f).
 */
void gammaCorrectionAVX2Kernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma);

// ── Image Object APIs ───────────────────────────────────────────────────────

/**
 * @brief Apply gamma correction to an image with dispatching based on ExecutionMode.
 *
 * @param input Input image (RGB or Grayscale, uint8).
 * @param gamma Exponent factor (> 0.0f).
 * @param mode Target execution backend.
 * @return Output image of identical dimensions and channel count.
 */
Image gammaCorrection(const Image& input, float gamma, ExecutionMode mode = ExecutionMode::AUTO);

/**
 * @brief Scalar C++ reference implementation of gamma correction.
 */
Image gammaCorrectionScalar(const Image& input, float gamma);

/**
 * @brief OpenMP multi-threaded implementation of gamma correction.
 */
Image gammaCorrectionOpenMP(const Image& input, float gamma, int num_threads = 0);

/**
 * @brief AVX2 SIMD vectorized implementation of gamma correction.
 */
Image gammaCorrectionAVX2(const Image& input, float gamma);

} // namespace pixelforge

