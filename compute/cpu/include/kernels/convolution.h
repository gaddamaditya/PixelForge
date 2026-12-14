#pragma once

#include "image_types.h"
#include "kernels/color_conversion.h"

#include <vector>

namespace pixelforge {

// ── Kernel Generation & Parameters ──────────────────────────────────────────

/**
 * @brief Generates a 1D normalized Gaussian kernel of size K.
 * Formula: G(x) = exp(-x^2 / (2 * sigma^2)), normalized so sum(G) == 1.0.
 *
 * @param kernel_size Odd integer >= 3 (e.g. 3, 5, 7, 11).
 * @param sigma Standard deviation (> 0.0f).
 * @return Vector of K normalized floating-point kernel weights.
 */
std::vector<float> generateGaussianKernel1D(int kernel_size, float sigma);

// ── Raw Buffer APIs (Allocation separated from compute) ─────────────────────

/**
 * @brief Separable 2D Gaussian blur on RGB uint8 buffer using a float intermediate buffer.
 * Border policy: Clamp-to-edge (replicate).
 *
 * @param src Pointer to input RGB buffer (width * height * 3 bytes).
 * @param dst Pointer to pre-allocated output RGB buffer (width * height * 3 bytes).
 * @param intermediate_buffer Pre-allocated floating-point intermediate buffer (width * height * 3 floats).
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param kernel 1D Gaussian kernel weights (must be odd length >= 3).
 */
void gaussianBlurScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
);

/**
 * @brief OpenMP multi-threaded separable Gaussian blur on pre-allocated buffers.
 * Falls back to scalar if OpenMP is not available.
 */
void gaussianBlurOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel,
    int num_threads = 0
);

/**
 * @brief AVX2 SIMD separable Gaussian blur using FMA vector accumulation and float intermediate buffer.
 * Falls back to scalar if AVX2 is unsupported.
 */
void gaussianBlurAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
);

// ── Sharpening Raw Buffer APIs ──────────────────────────────────────────────

/**
 * @brief 3x3 Image Sharpening convolution on pre-allocated RGB buffers.
 * Kernel:
 *   [ 0, -1,  0]
 *   [-1,  5, -1]
 *   [ 0, -1,  0]
 * Border policy: Clamp-to-edge (replicate).
 */
void sharpenScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height
);

/**
 * @brief OpenMP multi-threaded 3x3 sharpening convolution.
 */
void sharpenOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int num_threads = 0
);

/**
 * @brief AVX2 SIMD 3x3 sharpening convolution.
 */
void sharpenAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height
);

// ── Pass-Distinguished Timed Routines (for COA Benchmarking) ────────────────

struct GaussianPassTimings {
    double horizontal_ms = 0.0;
    double vertical_ms = 0.0;
    double total_ms = 0.0;
};

GaussianPassTimings benchmarkGaussianBlurScalar(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
);

GaussianPassTimings benchmarkGaussianBlurAVX2(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
);

// ── Image Object High-Level APIs ───────────────────────────────────────────

/**
 * @brief Apply Gaussian blur to an RGB image.
 *
 * @param input Input RGB image.
 * @param kernel_size Odd integer >= 3 (e.g. 3, 5, 7, 11).
 * @param sigma Standard deviation (> 0.0f).
 * @param mode Execution variant (AUTO, SCALAR, OPENMP, AVX2).
 * @return Blurred RGB image.
 */
Image gaussianBlur(
    const Image& input,
    int kernel_size,
    float sigma,
    ExecutionMode mode = ExecutionMode::AUTO
);

Image gaussianBlurScalar(const Image& input, int kernel_size, float sigma);
Image gaussianBlurOpenMP(const Image& input, int kernel_size, float sigma, int num_threads = 0);
Image gaussianBlurAVX2(const Image& input, int kernel_size, float sigma);

/**
 * @brief Apply 3x3 sharpening filter to an RGB image.
 *
 * @param input Input RGB image.
 * @param mode Execution variant (AUTO, SCALAR, OPENMP, AVX2).
 * @return Sharpened RGB image.
 */
Image sharpen(const Image& input, ExecutionMode mode = ExecutionMode::AUTO);
Image sharpenScalar(const Image& input);
Image sharpenOpenMP(const Image& input, int num_threads = 0);
Image sharpenAVX2(const Image& input);

} // namespace pixelforge

