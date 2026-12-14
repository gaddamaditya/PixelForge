#pragma once

#include "image_types.h"
#include "kernels/color_conversion.h"

#include <vector>

namespace pixelforge {

// ── Kernel Parameter & Spatial Weights ──────────────────────────────────────

/**
 * @brief Precomputes the 2D spatial Gaussian weights matrix of size (2r+1) x (2r+1).
 * Formula: w_s(dx, dy) = exp(-(dx^2 + dy^2) / (2 * sigma_s^2))
 *
 * @param kernel_size Odd integer >= 1 (e.g. 3, 5, 7, 9, 11).
 * @param sigma_spatial Spatial standard deviation (> 0.0f).
 * @return Flat vector of (kernel_size * kernel_size) spatial weights.
 */
std::vector<float> computeSpatialWeights(int kernel_size, float sigma_spatial);

// ── Raw Buffer APIs ─────────────────────────────────────────────────────────

/**
 * @brief Reference scalar implementation of non-linear bilateral filtering.
 * Border policy: Clamp-to-edge.
 * Supports RGB (3 channels) and Grayscale (1 channel) uint8 image buffers.
 *
 * @param src Pointer to input uint8 buffer (width * height * channels).
 * @param dst Pointer to pre-allocated output uint8 buffer (width * height * channels).
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param channels Channel count (1 or 3).
 * @param kernel_size Odd integer >= 1.
 * @param sigma_spatial Spatial standard deviation (> 0.0f).
 * @param sigma_range Radiometric / color standard deviation (> 0.0f).
 */
void bilateralFilterScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
);

/**
 * @brief Multi-threaded OpenMP implementation of bilateral filtering.
 * Falls back to scalar if OpenMP is not available.
 */
void bilateralFilterOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    int num_threads = 0
);

/**
 * @brief AVX2 SIMD implementation of bilateral filtering.
 * Vectorizes across 8 horizontal pixels simultaneously using Cody-Waite range reduction
 * and degree-6 Taylor vector exp approximation.
 * Falls back to scalar if AVX2 is unsupported or forced scalar.
 */
void bilateralFilterAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
);

// ── High-Level Image Object APIs ────────────────────────────────────────────

/**
 * @brief Apply edge-preserving bilateral filter to an Image.
 *
 * @param input Input Image (RGB or Grayscale).
 * @param kernel_size Odd integer >= 1.
 * @param sigma_spatial Spatial standard deviation (> 0.0f).
 * @param sigma_range Range / color standard deviation (> 0.0f).
 * @param mode Execution variant (AUTO, SCALAR, OPENMP, AVX2).
 * @return Filtered Image of identical dimensions and channel count.
 */
Image bilateralFilter(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    ExecutionMode mode = ExecutionMode::AUTO
);

Image bilateralFilterScalar(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
);

Image bilateralFilterOpenMP(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    int num_threads = 0
);

Image bilateralFilterAVX2(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
);

} // namespace pixelforge

