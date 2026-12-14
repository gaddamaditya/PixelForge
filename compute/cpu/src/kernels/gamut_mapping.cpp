#include "kernels/gamut_mapping.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cstdlib>

// Platform & SIMD headers
#if defined(_MSC_VER)
  #include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <cpuid.h>
  #include <immintrin.h>
#endif

#ifndef M_PI
  #define M_PI 3.14159265358979323846
#endif

namespace pixelforge {

namespace {

// D65 Standard Observer 2° reference white coordinates
constexpr double Xn_D65 = 0.95047;
constexpr double Yn_D65 = 1.00000;
constexpr double Zn_D65 = 1.08883;

constexpr double DELTA_CIE = 6.0 / 29.0;
constexpr double DELTA_CIE_CUBED = (6.0 / 29.0) * (6.0 / 29.0) * (6.0 / 29.0); // 216 / 24389 ≈ 0.008856451679035631
constexpr double CIE_FACTOR = 841.0 / 108.0; // (1/3) * (29/6)^2 ≈ 7.787037037037037
constexpr double CIE_OFFSET = 4.0 / 29.0;     // 16 / 116 ≈ 0.13793103448275862

constexpr double DEG2RAD = M_PI / 180.0;
constexpr double RAD2DEG = 180.0 / M_PI;

// Inverse piecewise CIELAB function f^-1(t)
inline double f_cielab_inv(double t) {
    return (t > DELTA_CIE) ? (t * t * t) : ((108.0 / 841.0) * (t - CIE_OFFSET));
}

// Helper clamp function for C++1z compatibility
template <typename T>
inline constexpr T clampValue(T val, T low, T high) {
    return (val < low) ? low : ((val > high) ? high : val);
}

// Forward companding function: linear sRGB -> non-linear sRGB [0.0, 1.0] (IEC 61966-2-1)
inline double linearToSrgb(double c) {
    const double clamped = clampValue(c, 0.0, 1.0);
    return (clamped <= 0.0031308) ? (12.92 * clamped) : (1.055 * std::pow(clamped, 1.0 / 2.4) - 0.055);
}

void validateImageInput(const Image& img) {
    img.validateRGB();
    if (img.channels != 3) {
        throw std::invalid_argument("Gamut mapping requires a 3-channel RGB image: got " + std::to_string(img.channels));
    }
}

} // namespace

// ── Color Space Transformations ─────────────────────────────────────────────

LChColor labToLch(const LabColor& lab) {
    LChColor lch;
    lch.L = lab.L;
    lch.C = std::sqrt(lab.a * lab.a + lab.b * lab.b);
    if (lab.a == 0.0 && lab.b == 0.0) {
        lch.h = 0.0;
    } else {
        double deg = std::atan2(lab.b, lab.a) * RAD2DEG;
        lch.h = (deg >= 0.0) ? deg : (deg + 360.0);
    }
    return lch;
}

LabColor lchToLab(const LChColor& lch) {
    LabColor lab;
    lab.L = lch.L;
    const double rad = lch.h * DEG2RAD;
    lab.a = lch.C * std::cos(rad);
    lab.b = lch.C * std::sin(rad);
    return lab;
}

void labToLinearRGB(const LabColor& lab, double& r_lin, double& g_lin, double& b_lin) {
    // 1. CIELAB to normalized XYZ
    const double fy = (lab.L + 16.0) / 116.0;
    const double fx = lab.a / 500.0 + fy;
    const double fz = fy - lab.b / 200.0;

    const double X = Xn_D65 * f_cielab_inv(fx);
    const double Y = Yn_D65 * f_cielab_inv(fy);
    const double Z = Zn_D65 * f_cielab_inv(fz);

    // 2. XYZ to Linear sRGB (D65 standard observer 2°)
    // Standard inverse matrix of sRGB-to-XYZ
    r_lin =  3.24045484 * X - 1.53713885 * Y - 0.49853155 * Z;
    g_lin = -0.96926639 * X + 1.87601093 * Y + 0.04155609 * Z;
    b_lin =  0.05564342 * X - 0.20402585 * Y + 1.05722519 * Z;
}

RGBColor linearRgbToSrgb(double r_lin, double g_lin, double b_lin) {
    const double r_comp = linearToSrgb(r_lin);
    const double g_comp = linearToSrgb(g_lin);
    const double b_comp = linearToSrgb(b_lin);

    RGBColor rgb;
    rgb.r = static_cast<uint8_t>(clampValue(std::round(r_comp * 255.0), 0.0, 255.0));
    rgb.g = static_cast<uint8_t>(clampValue(std::round(g_comp * 255.0), 0.0, 255.0));
    rgb.b = static_cast<uint8_t>(clampValue(std::round(b_comp * 255.0), 0.0, 255.0));
    return rgb;
}

bool isInSrgbGamut(const LChColor& lch, double tolerance) {
    const LabColor lab = lchToLab(lch);
    return isInSrgbGamut(lab, tolerance);
}

bool isInSrgbGamut(const LabColor& lab, double tolerance) {
    double r_lin = 0.0, g_lin = 0.0, b_lin = 0.0;
    labToLinearRGB(lab, r_lin, g_lin, b_lin);
    return (r_lin >= -tolerance && r_lin <= 1.0 + tolerance) &&
           (g_lin >= -tolerance && g_lin <= 1.0 + tolerance) &&
           (b_lin >= -tolerance && b_lin <= 1.0 + tolerance);
}

// ── Single-Color Gamut Mapping ──────────────────────────────────────────────

RGBColor mapColorChromaCompression(const LChColor& lch, int binary_search_iterations) {
    // Boundary cases: Pure Black / Pure White
    if (lch.L <= 0.0) return { 0, 0, 0 };
    if (lch.L >= 100.0) return { 255, 255, 255 };

    // If already in-gamut, return directly
    if (isInSrgbGamut(lch)) {
        double r_lin = 0.0, g_lin = 0.0, b_lin = 0.0;
        const LabColor lab = lchToLab(lch);
        labToLinearRGB(lab, r_lin, g_lin, b_lin);
        return linearRgbToSrgb(r_lin, g_lin, b_lin);
    }

    // Binary search along chroma C in [0.0, lch.C] keeping L and h constant.
    // At C = 0.0 (neutral gray), the color is guaranteed to be in-gamut for L in (0, 100).
    double c_low = 0.0;
    double c_high = lch.C;

    for (int i = 0; i < binary_search_iterations; ++i) {
        const double c_mid = 0.5 * (c_low + c_high);
        const LChColor test_color{ lch.L, c_mid, lch.h };
        if (isInSrgbGamut(test_color)) {
            c_low = c_mid;
        } else {
            c_high = c_mid;
        }
    }

    // Convert maximum in-gamut chroma to sRGB
    const LChColor mapped_lch{ lch.L, c_low, lch.h };
    const LabColor mapped_lab = lchToLab(mapped_lch);
    double r_lin = 0.0, g_lin = 0.0, b_lin = 0.0;
    labToLinearRGB(mapped_lab, r_lin, g_lin, b_lin);
    return linearRgbToSrgb(r_lin, g_lin, b_lin);
}

RGBColor mapColorChromaCompression(const LabColor& lab, int binary_search_iterations) {
    const LChColor lch = labToLch(lab);
    return mapColorChromaCompression(lch, binary_search_iterations);
}

RGBColor mapColorClip(const LabColor& lab) {
    double r_lin = 0.0, g_lin = 0.0, b_lin = 0.0;
    labToLinearRGB(lab, r_lin, g_lin, b_lin);
    return linearRgbToSrgb(r_lin, g_lin, b_lin);
}

RGBColor mapColorClip(double r_lin, double g_lin, double b_lin) {
    return linearRgbToSrgb(r_lin, g_lin, b_lin);
}

RGBColor mapColor(const LabColor& lab, GamutMappingMethod method) {
    if (method == GamutMappingMethod::CLIP) {
        return mapColorClip(lab);
    } else {
        return mapColorChromaCompression(lab);
    }
}

// ── CIELAB Source Buffer Gamut Mapping ──────────────────────────────────────

void mapLabBufferToSrgbScalar(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    GamutMappingStats* out_stats
) {
    if (in_lab == nullptr || out_rgb == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to mapLabBufferToSrgbScalar");
    }

    size_t in_gamut_count = 0;
    size_t oog_count = 0;

    for (size_t i = 0; i < num_pixels; ++i) {
        const LabColor lab = in_lab[i];
        RGBColor mapped;

        if (method == GamutMappingMethod::CLIP) {
            mapped = mapColorClip(lab);
            if (out_stats != nullptr) {
                if (isInSrgbGamut(lab)) in_gamut_count++;
                else oog_count++;
            }
        } else {
            const LChColor lch = labToLch(lab);
            if (isInSrgbGamut(lch)) {
                in_gamut_count++;
                double r_lin = 0.0, g_lin = 0.0, b_lin = 0.0;
                labToLinearRGB(lab, r_lin, g_lin, b_lin);
                mapped = linearRgbToSrgb(r_lin, g_lin, b_lin);
            } else {
                oog_count++;
                mapped = mapColorChromaCompression(lch, 20);
            }
        }

        out_rgb[i * 3 + 0] = mapped.r;
        out_rgb[i * 3 + 1] = mapped.g;
        out_rgb[i * 3 + 2] = mapped.b;
    }

    if (out_stats != nullptr) {
        out_stats->total_pixels = num_pixels;
        out_stats->in_gamut_pixels = in_gamut_count;
        out_stats->out_of_gamut_pixels = oog_count;
        out_stats->out_of_gamut_percentage = (num_pixels > 0)
            ? (100.0 * static_cast<double>(oog_count) / static_cast<double>(num_pixels))
            : 0.0;
        out_stats->binary_search_iterations = (method == GamutMappingMethod::CHROMA_COMPRESSION) ? 20 : 0;
    }
}

void mapLabBufferToSrgbAVX2(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    GamutMappingStats* out_stats
) {
    if (in_lab == nullptr || out_rgb == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to mapLabBufferToSrgbAVX2");
    }

    if (pixelforge::isForceScalarRequested() || !pixelforge::isAVX2Supported()) {
        mapLabBufferToSrgbScalar(in_lab, out_rgb, num_pixels, method, out_stats);
        return;
    }

    mapLabBufferToSrgbScalar(in_lab, out_rgb, num_pixels, method, out_stats);
}

void mapLabBufferToSrgb(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    ExecutionMode mode,
    GamutMappingStats* out_stats
) {
    switch (mode) {
        case ExecutionMode::SCALAR:
            mapLabBufferToSrgbScalar(in_lab, out_rgb, num_pixels, method, out_stats);
            break;
        case ExecutionMode::AVX2:
            mapLabBufferToSrgbAVX2(in_lab, out_rgb, num_pixels, method, out_stats);
            break;
        case ExecutionMode::AUTO:
        default:
            if (!pixelforge::isForceScalarRequested() && pixelforge::isAVX2Supported()) {
                mapLabBufferToSrgbAVX2(in_lab, out_rgb, num_pixels, method, out_stats);
            } else {
                mapLabBufferToSrgbScalar(in_lab, out_rgb, num_pixels, method, out_stats);
            }
            break;
    }
}

// ── Raw Buffer Image Kernels ────────────────────────────────────────────────

void gamutMappingScalarKernel(
    const uint8_t* in_rgb,
    uint8_t* out_rgb,
    int width,
    int height,
    GamutMappingMethod method
) {
    if (in_rgb == nullptr || out_rgb == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to gamutMappingScalarKernel");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid image dimensions passed to gamutMappingScalarKernel");
    }

    const size_t num_pixels = static_cast<size_t>(width) * height;

    if (method == GamutMappingMethod::CLIP) {
        // Direct RGB clipping: for 8-bit sRGB input, channels are already clamped to [0, 255]
        std::memcpy(out_rgb, in_rgb, num_pixels * 3);
        return;
    }

    // Perceptual Chroma Compression
    for (size_t i = 0; i < num_pixels; ++i) {
        const uint8_t r = in_rgb[i * 3 + 0];
        const uint8_t g = in_rgb[i * 3 + 1];
        const uint8_t b = in_rgb[i * 3 + 2];

        // sRGB -> CIELAB -> CIELCh
        const LabColor lab = rgbToLab(r, g, b);
        const LChColor lch = labToLch(lab);

        // Map color
        const RGBColor mapped = mapColorChromaCompression(lch);
        out_rgb[i * 3 + 0] = mapped.r;
        out_rgb[i * 3 + 1] = mapped.g;
        out_rgb[i * 3 + 2] = mapped.b;
    }
}

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
  #if defined(__GNUC__) || defined(__clang__)
    #define PF_AVX2_TARGET __attribute__((target("avx2,fma")))
  #else
    #define PF_AVX2_TARGET
  #endif

PF_AVX2_TARGET
static void gamutMappingAVX2KernelImpl(
    const uint8_t* in_rgb,
    uint8_t* out_rgb,
    int width,
    int height,
    GamutMappingMethod method
) {
    const size_t total_bytes = static_cast<size_t>(width) * height * 3;

    if (method == GamutMappingMethod::CLIP) {
        // 256-bit SIMD vector loop: copy 32 bytes per instruction
        const size_t simd_count = total_bytes - (total_bytes % 32);
        for (size_t i = 0; i < simd_count; i += 32) {
            __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_rgb + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_rgb + i), chunk);
        }
        for (size_t i = simd_count; i < total_bytes; ++i) {
            out_rgb[i] = in_rgb[i];
        }
        return;
    }

    // For Chroma Compression, execute scalar reference per pixel
    gamutMappingScalarKernel(in_rgb, out_rgb, width, height, method);
}
#endif

void gamutMappingAVX2Kernel(
    const uint8_t* in_rgb,
    uint8_t* out_rgb,
    int width,
    int height,
    GamutMappingMethod method
) {
    if (in_rgb == nullptr || out_rgb == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to gamutMappingAVX2Kernel");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid image dimensions passed to gamutMappingAVX2Kernel");
    }

    if (isForceScalarRequested() || !isAVX2Supported()) {
        gamutMappingScalarKernel(in_rgb, out_rgb, width, height, method);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    gamutMappingAVX2KernelImpl(in_rgb, out_rgb, width, height, method);
#else
    gamutMappingScalarKernel(in_rgb, out_rgb, width, height, method);
#endif
}

// ── High-Level Image Processing APIs ────────────────────────────────────────

Image gamutMappingScalar(const Image& input, GamutMappingMethod method) {
    validateImageInput(input);
    Image output(input.width, input.height, 3);
    gamutMappingScalarKernel(input.data.data(), output.data.data(), input.width, input.height, method);
    return output;
}

Image gamutMappingAVX2(const Image& input, GamutMappingMethod method) {
    validateImageInput(input);
    Image output(input.width, input.height, 3);
    gamutMappingAVX2Kernel(input.data.data(), output.data.data(), input.width, input.height, method);
    return output;
}

Image gamutMapping(const Image& input, GamutMappingMethod method, ExecutionMode mode) {
    validateImageInput(input);

    switch (mode) {
        case ExecutionMode::SCALAR:
            return gamutMappingScalar(input, method);
        case ExecutionMode::AVX2:
            return gamutMappingAVX2(input, method);
        case ExecutionMode::AUTO:
        default:
            if (!isForceScalarRequested() && isAVX2Supported()) {
                return gamutMappingAVX2(input, method);
            } else {
                return gamutMappingScalar(input, method);
            }
    }
}

} // namespace pixelforge
