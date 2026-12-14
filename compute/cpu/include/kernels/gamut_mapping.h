#pragma once

#include "image_types.h"
#include "kernels/ciede2000.h"

#include <cstdint>
#include <vector>

namespace pixelforge {

/**
 * @brief Gamut mapping algorithmic approach.
 */
enum class GamutMappingMethod {
    CLIP = 0,               ///< Direct RGB channel clipping to [0, 255]
    CHROMA_COMPRESSION = 1  ///< Perceptual CIELCh chroma compression (constant Lightness & Hue)
};

/**
 * @brief Cylindrical representation of CIELAB color space (CIE L*C*h).
 * L: Lightness [0.0, 100.0]
 * C: Chroma [0.0, ~180.0]
 * h: Hue angle in degrees [0.0, 360.0)
 */
struct LChColor {
    double L = 0.0;
    double C = 0.0;
    double h = 0.0;
};

/**
 * @brief 8-bit unsigned RGB color triple.
 */
struct RGBColor {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
};

// ── Color Space Transformations ─────────────────────────────────────────────

/**
 * @brief Converts CIELAB (L*, a*, b*) to CIELCh (L*, C*, h°).
 *
 * @param lab Input CIELAB color coordinates.
 * @return LChColor cylindrical coordinates with hue in degrees [0.0, 360.0).
 */
LChColor labToLch(const LabColor& lab);

/**
 * @brief Converts CIELCh (L*, C*, h°) to CIELAB (L*, a*, b*).
 *
 * @param lch Input CIELCh cylindrical coordinates.
 * @return LabColor Cartesian coordinates.
 */
LabColor lchToLab(const LChColor& lch);

/**
 * @brief Converts CIELAB to Linear sRGB coordinates (D65 standard observer 2°).
 * Output coordinates are unclipped (may fall outside [0.0, 1.0] if out-of-gamut).
 *
 * @param lab Input CIELAB color.
 * @param r_lin Output linear Red component.
 * @param g_lin Output linear Green component.
 * @param b_lin Output linear Blue component.
 */
void labToLinearRGB(const LabColor& lab, double& r_lin, double& g_lin, double& b_lin);

/**
 * @brief Converts unclipped linear RGB coordinates to 8-bit non-linear sRGB with clamping.
 * Applies the standard IEC 61966-2-1 transfer function and clamps to [0, 255].
 */
RGBColor linearRgbToSrgb(double r_lin, double g_lin, double b_lin);

/**
 * @brief Determines whether a CIELCh color falls strictly within the sRGB gamut.
 * Evaluates whether linear RGB coordinates satisfy -tolerance <= c_lin <= 1.0 + tolerance.
 */
bool isInSrgbGamut(const LChColor& lch, double tolerance = 1e-6);

/**
 * @brief Determines whether a CIELAB color falls strictly within the sRGB gamut.
 */
bool isInSrgbGamut(const LabColor& lab, double tolerance = 1e-6);

// ── Single-Color Gamut Mapping ──────────────────────────────────────────────

/**
 * @brief Maps an arbitrary CIELCh color into the sRGB gamut using perceptual chroma compression.
 * Preserves Lightness L and Hue h, and performs binary search along Chroma C in [0, C]
 * until the color falls within the sRGB gamut boundary.
 *
 * @param lch Input color in CIELCh space.
 * @param binary_search_iterations Number of binary search iterations (default: 20).
 * @return Mapped 8-bit sRGB color.
 */
RGBColor mapColorChromaCompression(const LChColor& lch, int binary_search_iterations = 20);

/**
 * @brief Maps an arbitrary CIELAB color into the sRGB gamut using perceptual chroma compression.
 */
RGBColor mapColorChromaCompression(const LabColor& lab, int binary_search_iterations = 20);

/**
 * @brief Maps an arbitrary CIELAB color into sRGB using direct RGB channel clipping.
 * Transforms to linear RGB and clamps each channel independently to [0.0, 1.0].
 */
RGBColor mapColorClip(const LabColor& lab);

/**
 * @brief Maps an arbitrary linear RGB color directly to 8-bit sRGB with channel clipping.
 */
RGBColor mapColorClip(double r_lin, double g_lin, double b_lin);

/**
 * @brief Maps an arbitrary CIELAB color into sRGB according to the specified method.
 */
RGBColor mapColor(const LabColor& lab, GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION);

/**
 * @brief Statistics collected during gamut mapping of wide-gamut CIELAB buffers.
 */
struct GamutMappingStats {
    size_t total_pixels = 0;
    size_t in_gamut_pixels = 0;
    size_t out_of_gamut_pixels = 0;
    double out_of_gamut_percentage = 0.0;
    int binary_search_iterations = 0;
};

// ── CIELAB Source Buffer Gamut Mapping ──────────────────────────────────────

/**
 * @brief Maps an array of input CIELAB colors (which may fall outside the target sRGB gamut)
 * into standard 8-bit sRGB using scalar execution.
 *
 * @param in_lab Pointer to array of input LabColor (num_pixels elements).
 * @param out_rgb Pointer to output 8-bit RGB buffer (num_pixels * 3 bytes).
 * @param num_pixels Number of color samples.
 * @param method CLIP or CHROMA_COMPRESSION.
 * @param out_stats Optional pointer to capture runtime gamut mapping statistics.
 */
void mapLabBufferToSrgbScalar(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    GamutMappingStats* out_stats = nullptr
);

/**
 * @brief AVX2-accelerated gamut mapping of input CIELAB colors to 8-bit sRGB.
 */
void mapLabBufferToSrgbAVX2(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    GamutMappingStats* out_stats = nullptr
);

/**
 * @brief Maps an array of input CIELAB colors to 8-bit sRGB with runtime dispatch.
 */
void mapLabBufferToSrgb(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION,
    ExecutionMode mode = ExecutionMode::AUTO,
    GamutMappingStats* out_stats = nullptr
);

// ── Raw Buffer Image Kernels ────────────────────────────────────────────────

/**
 * @brief Scalar gamut mapping kernel operating on raw RGB byte buffers.
 */
void gamutMappingScalarKernel(
    const uint8_t* in_rgb,
    uint8_t* out_rgb,
    int width,
    int height,
    GamutMappingMethod method
);

/**
 * @brief AVX2-accelerated gamut mapping kernel operating on raw RGB byte buffers.
 * Uses 256-bit SIMD registers with automatic fallback to scalar.
 */
void gamutMappingAVX2Kernel(
    const uint8_t* in_rgb,
    uint8_t* out_rgb,
    int width,
    int height,
    GamutMappingMethod method
);

// ── High-Level Image Processing APIs ────────────────────────────────────────

/**
 * @brief Applies Gamut Mapping to an 8-bit RGB image buffer with runtime execution dispatch.
 *
 * @param input Input 3-channel RGB Image.
 * @param method Gamut mapping algorithm (CLIP or CHROMA_COMPRESSION).
 * @param mode AUTO, SCALAR, or AVX2.
 * @return New 3-channel RGB Image containing gamut-mapped pixels.
 */
Image gamutMapping(
    const Image& input,
    GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION,
    ExecutionMode mode = ExecutionMode::AUTO
);

Image gamutMappingScalar(
    const Image& input,
    GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION
);

Image gamutMappingAVX2(
    const Image& input,
    GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION
);

} // namespace pixelforge

