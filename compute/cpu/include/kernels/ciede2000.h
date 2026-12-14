#pragma once

#include "image_types.h"
#include "kernels/color_conversion.h"

#include <vector>
#include <cstdint>

namespace pixelforge {

/**
 * @brief Representation of a color in the CIE L*a*b* (1976) color space.
 * L*: Lightness [0.0, 100.0]
 * a*: Green-Red chromaticity coordinate
 * b*: Blue-Yellow chromaticity coordinate
 */
struct LabColor {
    double L = 0.0;
    double a = 0.0;
    double b = 0.0;
};

// ── Color Space Conversion ──────────────────────────────────────────────────

/**
 * @brief Converts an 8-bit sRGB color (D65 standard observer 2°) to CIELAB.
 *
 * Steps:
 * 1. Normalize sRGB to [0.0, 1.0].
 * 2. Apply inverse sRGB gamma transfer function (IEC 61966-2-1).
 * 3. Multiply by sRGB-to-XYZ D65 transformation matrix.
 * 4. Normalize XYZ by D65 reference white (Xn=0.95047, Yn=1.00000, Zn=1.08883).
 * 5. Apply standard piecewise cube-root function to obtain L*, a*, b*.
 *
 * @param r Red channel [0, 255].
 * @param g Green channel [0, 255].
 * @param b Blue channel [0, 255].
 * @return LabColor corresponding to input sRGB color.
 */
LabColor rgbToLab(uint8_t r, uint8_t g, uint8_t b);

/**
 * @brief Converts an array of interleaved RGB uint8 pixels to planar Lab float arrays (Scalar).
 *
 * @param rgb Pointer to input RGB buffer (num_pixels * 3 bytes).
 * @param L Output array for L* channel (num_pixels floats).
 * @param a Output array for a* channel (num_pixels floats).
 * @param b Output array for b* channel (num_pixels floats).
 * @param num_pixels Number of pixels to convert.
 */
void rgbToLabBatchScalar(
    const uint8_t* rgb,
    float* L,
    float* a,
    float* b,
    size_t num_pixels
);

/**
 * @brief AVX2 SIMD-accelerated batch sRGB to CIELAB conversion.
 * Vectorizes inverse gamma, XYZ matrix multiplication with FMA, and piecewise cube root.
 * Falls back to scalar for remainder pixels.
 */
void rgbToLabBatchAVX2(
    const uint8_t* rgb,
    float* L,
    float* a,
    float* b,
    size_t num_pixels
);

// ── Single-Color CIEDE2000 Color Difference ─────────────────────────────────

/**
 * @brief Calculates the standard CIEDE2000 total color difference ΔE00 between two CIELAB colors.
 * Implementation follows the definitive formulation by Sharma, Wu, and Dalal (2005).
 *
 * Evaluates:
 * - Mean chroma C_bar and G compensation factor
 * - Adjusted a' and C' coordinates
 * - Hue angles h1', h2' with quadrant and zero-chroma handling
 * - ΔL', ΔC', and angular Δh' with 180° wraparound logic
 * - Metric hue difference ΔH'
 * - Mean hue h_bar' with 180° / 360° boundary handling
 * - Four-term T hue structure factor
 * - Lightness SL, Chroma SC, and Hue SH weighting functions
 * - RT cross-term rotation factor
 * - Combined Euclidean metric with parametric factors (kL, kC, kH)
 *
 * @param c1 First color in CIELAB coordinates.
 * @param c2 Second color in CIELAB coordinates.
 * @param kL Parametric lightness weighting factor (default 1.0).
 * @param kC Parametric chroma weighting factor (default 1.0).
 * @param kH Parametric hue weighting factor (default 1.0).
 * @return Perceptual color difference ΔE00.
 */
double ciede2000Color(
    const LabColor& c1,
    const LabColor& c2,
    double kL = 1.0,
    double kC = 1.0,
    double kH = 1.0
);

/**
 * @brief Convenience function calculating CIEDE2000 between two sRGB colors.
 * Converts both colors to CIELAB under D65 and evaluates ciede2000Color.
 */
double ciede2000RGB(
    uint8_t r1, uint8_t g1, uint8_t b1,
    uint8_t r2, uint8_t g2, uint8_t b2,
    double kL = 1.0,
    double kC = 1.0,
    double kH = 1.0
);

// ── Raw Buffer Image APIs ───────────────────────────────────────────────────

/**
 * @brief Reference scalar implementation computing a per-pixel CIEDE2000 difference map
 * between two equally sized RGB images.
 *
 * @param img1_rgb Pointer to first input RGB buffer (width * height * 3 bytes).
 * @param img2_rgb Pointer to second input RGB buffer (width * height * 3 bytes).
 * @param out_diff_map Pointer to output buffer for per-pixel ΔE00 values (width * height floats).
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param out_mean_delta_e Optional pointer to store mean ΔE00 across the entire image.
 */
void ciede2000ImageScalarKernel(
    const uint8_t* img1_rgb,
    const uint8_t* img2_rgb,
    float* out_diff_map,
    int width,
    int height,
    double* out_mean_delta_e = nullptr
);

/**
 * @brief AVX2 SIMD-accelerated CIEDE2000 difference map computation.
 * Vectorizes sRGB->CIELAB color space transformation and arithmetic stages.
 */
void ciede2000ImageAVX2Kernel(
    const uint8_t* img1_rgb,
    const uint8_t* img2_rgb,
    float* out_diff_map,
    int width,
    int height,
    double* out_mean_delta_e = nullptr
);

// ── High-Level Image Object APIs ────────────────────────────────────────────

/**
 * @brief Compute per-pixel CIEDE2000 color difference between two RGB images,
 * returning a 1-channel Image diff map (dtype UINT8, representing clamped integer ΔE00).
 *
 * @param img1 First input RGB image.
 * @param img2 Second input RGB image.
 * @param mode Execution variant (AUTO, SCALAR, AVX2).
 * @return 1-channel Grayscale Image containing perceptual color difference values.
 */
Image ciede2000(
    const Image& img1,
    const Image& img2,
    ExecutionMode mode = ExecutionMode::AUTO
);

Image ciede2000Scalar(const Image& img1, const Image& img2);
Image ciede2000AVX2(const Image& img1, const Image& img2);

/**
 * @brief Calculate the average CIEDE2000 color difference across all pixels of two RGB images.
 *
 * @param img1 First input RGB image.
 * @param img2 Second input RGB image.
 * @param mode Execution variant (AUTO, SCALAR, AVX2).
 * @return Mean ΔE00 value (double).
 */
double ciede2000Mean(
    const Image& img1,
    const Image& img2,
    ExecutionMode mode = ExecutionMode::AUTO
);

} // namespace pixelforge

