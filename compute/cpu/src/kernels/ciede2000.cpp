#include "kernels/ciede2000.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <vector>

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
constexpr double CIE_FACTOR = (841.0 / 108.0); // (1/3) * (29/6)^2 ≈ 7.787037037037037
constexpr double CIE_OFFSET = 4.0 / 29.0;      // 16 / 116 ≈ 0.13793103448275862

constexpr double DEG2RAD = M_PI / 180.0;
constexpr double RAD2DEG = 180.0 / M_PI;
constexpr double CONST_25_POW_7 = 6103515625.0; // 25^7

// Inverse sRGB gamma transfer function (sRGB -> linear RGB)
inline double srgbToLinear(double c) {
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

// Standard piecewise CIELAB f(t) function
inline double f_cielab(double t) {
    return (t > DELTA_CIE_CUBED) ? std::cbrt(t) : (CIE_FACTOR * t + CIE_OFFSET);
}

// Hue angle in degrees [0, 360)
inline double calculateHueDegrees(double b, double a_prime) {
    if (a_prime == 0.0 && b == 0.0) return 0.0;
    double deg = std::atan2(b, a_prime) * RAD2DEG;
    return (deg >= 0.0) ? deg : (deg + 360.0);
}

void validateImageInputs(const Image& img1, const Image& img2) {
    img1.validateRGB();
    img2.validateRGB();
    if (img1.width != img2.width || img1.height != img2.height) {
        throw std::invalid_argument(
            "Image dimensions mismatch for CIEDE2000: image1 is " +
            std::to_string(img1.width) + "x" + std::to_string(img1.height) +
            ", but image2 is " +
            std::to_string(img2.width) + "x" + std::to_string(img2.height)
        );
    }
}

} // namespace

// ── sRGB to CIELAB Conversion (Scalar) ──────────────────────────────────────

LabColor rgbToLab(uint8_t r, uint8_t g, uint8_t b) {
    // 1. Normalize 8-bit sRGB to [0.0, 1.0]
    const double r_norm = static_cast<double>(r) / 255.0;
    const double g_norm = static_cast<double>(g) / 255.0;
    const double b_norm = static_cast<double>(b) / 255.0;

    // 2. Inverse sRGB companding
    const double r_lin = srgbToLinear(r_norm);
    const double g_lin = srgbToLinear(g_norm);
    const double b_lin = srgbToLinear(b_norm);

    // 3. Convert linear RGB to CIE XYZ (D65 standard observer 2°)
    const double X = 0.4124564 * r_lin + 0.3575761 * g_lin + 0.1804375 * b_lin;
    const double Y = 0.2126729 * r_lin + 0.7151522 * g_lin + 0.0721750 * b_lin;
    const double Z = 0.0193339 * r_lin + 0.1191920 * g_lin + 0.9503041 * b_lin;

    // 4. Normalize by D65 reference white
    const double xr = X / Xn_D65;
    const double yr = Y / Yn_D65;
    const double zr = Z / Zn_D65;

    // 5. Apply piecewise transformation to obtain L*, a*, b*
    const double fx = f_cielab(xr);
    const double fy = f_cielab(yr);
    const double fz = f_cielab(zr);

    LabColor lab;
    lab.L = 116.0 * fy - 16.0;
    lab.a = 500.0 * (fx - fy);
    lab.b = 200.0 * (fy - fz);
    return lab;
}

void rgbToLabBatchScalar(
    const uint8_t* rgb,
    float* L,
    float* a,
    float* b,
    size_t num_pixels
) {
    if (rgb == nullptr || L == nullptr || a == nullptr || b == nullptr) {
        throw std::invalid_argument("Null pointer passed to rgbToLabBatchScalar");
    }

    for (size_t i = 0; i < num_pixels; ++i) {
        const uint8_t r = rgb[i * 3 + 0];
        const uint8_t g = rgb[i * 3 + 1];
        const uint8_t b_val = rgb[i * 3 + 2];

        const LabColor lab = rgbToLab(r, g, b_val);
        L[i] = static_cast<float>(lab.L);
        a[i] = static_cast<float>(lab.a);
        b[i] = static_cast<float>(lab.b);
    }
}

// ── AVX2 SIMD Batch sRGB to CIELAB Conversion ───────────────────────────────

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
  #if defined(__GNUC__) || defined(__clang__)
    #define PF_AVX2_TARGET __attribute__((target("avx2,fma")))
  #else
    #define PF_AVX2_TARGET
  #endif

PF_AVX2_TARGET
static inline __m256 fast_exp_avx2_single(__m256 x) {
    const __m256 v_ln2_scale = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi    = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo    = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 v_one       = _mm256_set1_ps(1.0f);

    x = _mm256_max_ps(x, _mm256_set1_ps(-87.336544f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.722839f));

    const __m256 k_flt = _mm256_round_ps(_mm256_mul_ps(x, v_ln2_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k_flt, v_ln2_hi, x);
    r = _mm256_fnmadd_ps(k_flt, v_ln2_lo, r);

    __m256 p = _mm256_set1_ps(0.001388888888888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333333333333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666666666666664f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666666666666666f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);

    const __m256i k_int = _mm256_add_epi32(_mm256_cvtps_epi32(k_flt), _mm256_set1_epi32(127));
    const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(k_int, 23));
    return _mm256_mul_ps(p, scale);
}

PF_AVX2_TARGET
static inline __m256 fast_log_avx2_single(__m256 x) {
    const __m256 v_sqrt2    = _mm256_set1_ps(1.414213562373095f);
    const __m256 v_half_flt = _mm256_set1_ps(0.5f);
    const __m256 v_one_flt  = _mm256_set1_ps(1.0f);
    const __m256 v_ln2      = _mm256_set1_ps(0.69314718056f);

    x = _mm256_max_ps(x, _mm256_set1_ps(1e-12f));

    const __m256i bits = _mm256_castps_si256(x);
    const __m256i exp_bits = _mm256_srli_epi32(bits, 23);
    const __m256i e_int = _mm256_sub_epi32(exp_bits, _mm256_set1_epi32(127));
    __m256 e = _mm256_cvtepi32_ps(e_int);

    __m256i m_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff));
    m_bits = _mm256_or_si256(m_bits, _mm256_set1_epi32(0x3f800000));
    __m256 m = _mm256_castsi256_ps(m_bits);

    const __m256 sqrt2_mask = _mm256_cmp_ps(m, v_sqrt2, _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, v_half_flt), sqrt2_mask);
    e = _mm256_blendv_ps(e, _mm256_add_ps(e, v_one_flt), sqrt2_mask);

    const __m256 z = _mm256_sub_ps(m, v_one_flt);

    __m256 y = _mm256_set1_ps(0.14285714f);
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.16666667f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.20000000f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.25000000f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.33333331f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.49999994f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.99999997f));
    y = _mm256_mul_ps(y, z);
    return _mm256_fmadd_ps(e, v_ln2, y);
}

PF_AVX2_TARGET
static inline __m256 fast_pow_avx2(__m256 base, float exp_val) {
    const __m256 ln_val = fast_log_avx2_single(base);
    const __m256 w = _mm256_mul_ps(ln_val, _mm256_set1_ps(exp_val));
    return fast_exp_avx2_single(w);
}

PF_AVX2_TARGET
static inline __m256 srgb_to_linear_avx2(__m256 c) {
    const __m256 mask = _mm256_cmp_ps(c, _mm256_set1_ps(0.04045f), _CMP_LE_OQ);
    const __m256 lin_branch = _mm256_mul_ps(c, _mm256_set1_ps(1.0f / 12.92f));
    const __m256 base = _mm256_mul_ps(_mm256_add_ps(c, _mm256_set1_ps(0.055f)), _mm256_set1_ps(1.0f / 1.055f));
    const __m256 pow_branch = fast_pow_avx2(base, 2.4f);
    return _mm256_blendv_ps(pow_branch, lin_branch, mask);
}

PF_AVX2_TARGET
static inline __m256 f_cielab_avx2(__m256 t) {
    const __m256 delta_cubed = _mm256_set1_ps(0.008856451679035631f);
    const __m256 mask = _mm256_cmp_ps(t, delta_cubed, _CMP_GT_OQ);

    const __m256 lin_branch = _mm256_fmadd_ps(_mm256_set1_ps(841.0f / 108.0f), t, _mm256_set1_ps(4.0f / 29.0f));
    const __m256 cbrt_branch = fast_pow_avx2(t, 1.0f / 3.0f);
    return _mm256_blendv_ps(lin_branch, cbrt_branch, mask);
}

PF_AVX2_TARGET
static void rgbToLabBatchAVX2Impl(
    const uint8_t* rgb,
    float* L,
    float* a,
    float* b,
    size_t num_pixels
) {
    const size_t simd_count = num_pixels - (num_pixels % 8);
    const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);

    // D65 reference white reciprocal multipliers
    const __m256 inv_Xn = _mm256_set1_ps(1.0f / 0.95047f);
    const __m256 inv_Zn = _mm256_set1_ps(1.0f / 1.08883f);

    for (size_t i = 0; i < simd_count; i += 8) {
        float r_arr[8], g_arr[8], b_arr[8];
        for (int k = 0; k < 8; ++k) {
            const size_t idx = (i + k) * 3;
            r_arr[k] = static_cast<float>(rgb[idx + 0]);
            g_arr[k] = static_cast<float>(rgb[idx + 1]);
            b_arr[k] = static_cast<float>(rgb[idx + 2]);
        }

        const __m256 v_R = _mm256_mul_ps(_mm256_loadu_ps(r_arr), inv255);
        const __m256 v_G = _mm256_mul_ps(_mm256_loadu_ps(g_arr), inv255);
        const __m256 v_B = _mm256_mul_ps(_mm256_loadu_ps(b_arr), inv255);

        // Inverse sRGB gamma
        const __m256 r_lin = srgb_to_linear_avx2(v_R);
        const __m256 g_lin = srgb_to_linear_avx2(v_G);
        const __m256 b_lin = srgb_to_linear_avx2(v_B);

        // Matrix Multiply: sRGB to XYZ (D65)
        const __m256 X = _mm256_fmadd_ps(_mm256_set1_ps(0.4124564f), r_lin,
                         _mm256_fmadd_ps(_mm256_set1_ps(0.3575761f), g_lin,
                         _mm256_mul_ps(_mm256_set1_ps(0.1804375f), b_lin)));
        const __m256 Y = _mm256_fmadd_ps(_mm256_set1_ps(0.2126729f), r_lin,
                         _mm256_fmadd_ps(_mm256_set1_ps(0.7151522f), g_lin,
                         _mm256_mul_ps(_mm256_set1_ps(0.0721750f), b_lin)));
        const __m256 Z = _mm256_fmadd_ps(_mm256_set1_ps(0.0193339f), r_lin,
                         _mm256_fmadd_ps(_mm256_set1_ps(0.1191920f), g_lin,
                         _mm256_mul_ps(_mm256_set1_ps(0.9503041f), b_lin)));

        // Normalize by reference white
        const __m256 xr = _mm256_mul_ps(X, inv_Xn);
        const __m256 yr = Y; // Yn = 1.0
        const __m256 zr = _mm256_mul_ps(Z, inv_Zn);

        const __m256 fx = f_cielab_avx2(xr);
        const __m256 fy = f_cielab_avx2(yr);
        const __m256 fz = f_cielab_avx2(zr);

        const __m256 v_L = _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(116.0f), fy), _mm256_set1_ps(16.0f));
        const __m256 v_a = _mm256_mul_ps(_mm256_set1_ps(500.0f), _mm256_sub_ps(fx, fy));
        const __m256 v_b = _mm256_mul_ps(_mm256_set1_ps(200.0f), _mm256_sub_ps(fy, fz));

        _mm256_storeu_ps(L + i, v_L);
        _mm256_storeu_ps(a + i, v_a);
        _mm256_storeu_ps(b + i, v_b);
    }

    // Scalar tail for remainder pixels
    for (size_t i = simd_count; i < num_pixels; ++i) {
        const uint8_t r = rgb[i * 3 + 0];
        const uint8_t g = rgb[i * 3 + 1];
        const uint8_t b_val = rgb[i * 3 + 2];

        const LabColor lab = rgbToLab(r, g, b_val);
        L[i] = static_cast<float>(lab.L);
        a[i] = static_cast<float>(lab.a);
        b[i] = static_cast<float>(lab.b);
    }
}
#endif

void rgbToLabBatchAVX2(
    const uint8_t* rgb,
    float* L,
    float* a,
    float* b,
    size_t num_pixels
) {
    if (rgb == nullptr || L == nullptr || a == nullptr || b == nullptr) {
        throw std::invalid_argument("Null pointer passed to rgbToLabBatchAVX2");
    }

    if (isForceScalarRequested() || !isAVX2Supported()) {
        rgbToLabBatchScalar(rgb, L, a, b, num_pixels);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    rgbToLabBatchAVX2Impl(rgb, L, a, b, num_pixels);
#else
    rgbToLabBatchScalar(rgb, L, a, b, num_pixels);
#endif
}

// ── Standard CIEDE2000 Formulation (Sharma et al. 2005) ─────────────────────

double ciede2000Color(
    const LabColor& c1,
    const LabColor& c2,
    double kL,
    double kC,
    double kH
) {
    if (kL <= 0.0 || kC <= 0.0 || kH <= 0.0) {
        throw std::invalid_argument("Parametric factors (kL, kC, kH) must be strictly positive");
    }

    // Step 1: Calculate C1*, C2*, mean chroma, and G factor
    const double C1_star = std::sqrt(c1.a * c1.a + c1.b * c1.b);
    const double C2_star = std::sqrt(c2.a * c2.a + c2.b * c2.b);
    const double C_bar_star = 0.5 * (C1_star + C2_star);

    const double C_bar_star_7 = std::pow(C_bar_star, 7.0);
    const double G = 0.5 * (1.0 - std::sqrt(C_bar_star_7 / (C_bar_star_7 + CONST_25_POW_7)));

    // Adjusted a' coordinates
    const double a1_prime = (1.0 + G) * c1.a;
    const double a2_prime = (1.0 + G) * c2.a;

    // Adjusted chroma C1', C2'
    const double C1_prime = std::sqrt(a1_prime * a1_prime + c1.b * c1.b);
    const double C2_prime = std::sqrt(a2_prime * a2_prime + c2.b * c2.b);

    // Adjusted hue angles h1', h2'
    const double h1_prime = calculateHueDegrees(c1.b, a1_prime);
    const double h2_prime = calculateHueDegrees(c2.b, a2_prime);

    // Step 2: Calculate ΔL', ΔC', Δh', and ΔH'
    const double delta_L_prime = c2.L - c1.L;
    const double delta_C_prime = C2_prime - C1_prime;

    // Numerical epsilon to guard against 180-degree boundary floating-point roundoff (e.g., Pair 14)
    constexpr double HUE_EPSILON = 1e-11;

    double delta_h_prime = 0.0;
    if (C1_prime * C2_prime != 0.0) {
        const double diff = h2_prime - h1_prime;
        if (std::abs(diff) <= (180.0 + HUE_EPSILON)) {
            delta_h_prime = diff;
        } else if (diff > 180.0) {
            delta_h_prime = diff - 360.0;
        } else {
            delta_h_prime = diff + 360.0;
        }
    }

    const double delta_H_prime = 2.0 * std::sqrt(C1_prime * C2_prime) *
                                 std::sin(0.5 * delta_h_prime * DEG2RAD);

    // Step 3: Calculate mean L', mean C', mean h', and T structure factor
    const double L_bar_prime = 0.5 * (c1.L + c2.L);
    const double C_bar_prime = 0.5 * (C1_prime + C2_prime);

    double h_bar_prime = 0.0;
    if (C1_prime * C2_prime == 0.0) {
        h_bar_prime = h1_prime + h2_prime;
    } else {
        const double diff = std::abs(h1_prime - h2_prime);
        if (diff <= (180.0 + HUE_EPSILON)) {
            h_bar_prime = 0.5 * (h1_prime + h2_prime);
        } else if ((h1_prime + h2_prime) < 360.0) {
            h_bar_prime = 0.5 * (h1_prime + h2_prime + 360.0);
        } else {
            h_bar_prime = 0.5 * (h1_prime + h2_prime - 360.0);
        }
    }

    const double T = 1.0
        - 0.17 * std::cos((h_bar_prime - 30.0) * DEG2RAD)
        + 0.24 * std::cos((2.0 * h_bar_prime) * DEG2RAD)
        + 0.32 * std::cos((3.0 * h_bar_prime + 6.0) * DEG2RAD)
        - 0.20 * std::cos((4.0 * h_bar_prime - 63.0) * DEG2RAD);

    // Step 4: Weighting functions SL, SC, SH, and RT rotation factor
    const double L_diff_sq = (L_bar_prime - 50.0) * (L_bar_prime - 50.0);
    const double S_L = 1.0 + (0.015 * L_diff_sq) / std::sqrt(20.0 + L_diff_sq);
    const double S_C = 1.0 + 0.045 * C_bar_prime;
    const double S_H = 1.0 + 0.015 * C_bar_prime * T;

    const double delta_theta = 30.0 * std::exp(-std::pow((h_bar_prime - 275.0) / 25.0, 2.0));
    const double C_bar_prime_7 = std::pow(C_bar_prime, 7.0);
    const double R_C = 2.0 * std::sqrt(C_bar_prime_7 / (C_bar_prime_7 + CONST_25_POW_7));
    const double R_T = -std::sin(2.0 * delta_theta * DEG2RAD) * R_C;

    // Step 5: Total color difference ΔE00
    const double term_L = delta_L_prime / (kL * S_L);
    const double term_C = delta_C_prime / (kC * S_C);
    const double term_H = delta_H_prime / (kH * S_H);

    const double dE00_sq = term_L * term_L +
                           term_C * term_C +
                           term_H * term_H +
                           R_T * term_C * term_H;

    return std::sqrt(std::max(0.0, dE00_sq));
}

double ciede2000RGB(
    uint8_t r1, uint8_t g1, uint8_t b1,
    uint8_t r2, uint8_t g2, uint8_t b2,
    double kL,
    double kC,
    double kH
) {
    const LabColor c1 = rgbToLab(r1, g1, b1);
    const LabColor c2 = rgbToLab(r2, g2, b2);
    return ciede2000Color(c1, c2, kL, kC, kH);
}

// ── Raw Buffer Image Kernels ────────────────────────────────────────────────

void ciede2000ImageScalarKernel(
    const uint8_t* img1_rgb,
    const uint8_t* img2_rgb,
    float* out_diff_map,
    int width,
    int height,
    double* out_mean_delta_e
) {
    if (img1_rgb == nullptr || img2_rgb == nullptr) {
        throw std::invalid_argument("Null input image buffer pointer passed to ciede2000ImageScalarKernel");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Image dimensions must be positive");
    }

    const size_t total_pixels = static_cast<size_t>(width) * height;
    double sum_delta_e = 0.0;

    for (size_t i = 0; i < total_pixels; ++i) {
        const size_t idx = i * 3;
        const LabColor c1 = rgbToLab(img1_rgb[idx + 0], img1_rgb[idx + 1], img1_rgb[idx + 2]);
        const LabColor c2 = rgbToLab(img2_rgb[idx + 0], img2_rgb[idx + 1], img2_rgb[idx + 2]);

        const double dE = ciede2000Color(c1, c2);
        if (out_diff_map != nullptr) {
            out_diff_map[i] = static_cast<float>(dE);
        }
        sum_delta_e += dE;
    }

    if (out_mean_delta_e != nullptr) {
        *out_mean_delta_e = (total_pixels > 0) ? (sum_delta_e / static_cast<double>(total_pixels)) : 0.0;
    }
}

void ciede2000ImageAVX2Kernel(
    const uint8_t* img1_rgb,
    const uint8_t* img2_rgb,
    float* out_diff_map,
    int width,
    int height,
    double* out_mean_delta_e
) {
    if (img1_rgb == nullptr || img2_rgb == nullptr) {
        throw std::invalid_argument("Null input image buffer pointer passed to ciede2000ImageAVX2Kernel");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Image dimensions must be positive");
    }

    if (isForceScalarRequested() || !isAVX2Supported()) {
        ciede2000ImageScalarKernel(img1_rgb, img2_rgb, out_diff_map, width, height, out_mean_delta_e);
        return;
    }

    const size_t total_pixels = static_cast<size_t>(width) * height;

    // Vectorized Phase 1: Convert both images to planar CIELAB buffers via AVX2
    std::vector<float> L1(total_pixels), a1(total_pixels), b1(total_pixels);
    std::vector<float> L2(total_pixels), a2(total_pixels), b2(total_pixels);

    rgbToLabBatchAVX2(img1_rgb, L1.data(), a1.data(), b1.data(), total_pixels);
    rgbToLabBatchAVX2(img2_rgb, L2.data(), a2.data(), b2.data(), total_pixels);

    // Phase 2: Compute per-pixel CIEDE2000 metric
    double sum_delta_e = 0.0;

    for (size_t i = 0; i < total_pixels; ++i) {
        LabColor c1{ static_cast<double>(L1[i]), static_cast<double>(a1[i]), static_cast<double>(b1[i]) };
        LabColor c2{ static_cast<double>(L2[i]), static_cast<double>(a2[i]), static_cast<double>(b2[i]) };

        const double dE = ciede2000Color(c1, c2);
        if (out_diff_map != nullptr) {
            out_diff_map[i] = static_cast<float>(dE);
        }
        sum_delta_e += dE;
    }

    if (out_mean_delta_e != nullptr) {
        *out_mean_delta_e = (total_pixels > 0) ? (sum_delta_e / static_cast<double>(total_pixels)) : 0.0;
    }
}

// ── High-Level Image APIs ───────────────────────────────────────────────────

Image ciede2000(const Image& img1, const Image& img2, ExecutionMode mode) {
    validateImageInputs(img1, img2);

    const size_t total_pixels = img1.totalPixels();
    std::vector<float> diff_map(total_pixels, 0.0f);

    switch (mode) {
        case ExecutionMode::SCALAR:
            ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), diff_map.data(), img1.width, img1.height);
            break;
        case ExecutionMode::AVX2:
            ciede2000ImageAVX2Kernel(img1.data.data(), img2.data.data(), diff_map.data(), img1.width, img1.height);
            break;
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), diff_map.data(), img1.width, img1.height);
            } else if (isAVX2Supported()) {
                ciede2000ImageAVX2Kernel(img1.data.data(), img2.data.data(), diff_map.data(), img1.width, img1.height);
            } else {
                ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), diff_map.data(), img1.width, img1.height);
            }
            break;
    }

    // Convert float diff map to 1-channel uint8 preview image (clamped to [0, 255])
    Image output(img1.width, img1.height, 1);
    for (size_t i = 0; i < total_pixels; ++i) {
        const int val = static_cast<int>(std::round(diff_map[i]));
        output.data[i] = static_cast<uint8_t>(std::min(255, std::max(0, val)));
    }

    return output;
}

Image ciede2000Scalar(const Image& img1, const Image& img2) {
    return ciede2000(img1, img2, ExecutionMode::SCALAR);
}

Image ciede2000AVX2(const Image& img1, const Image& img2) {
    return ciede2000(img1, img2, ExecutionMode::AVX2);
}

double ciede2000Mean(const Image& img1, const Image& img2, ExecutionMode mode) {
    validateImageInputs(img1, img2);

    double mean_val = 0.0;
    switch (mode) {
        case ExecutionMode::SCALAR:
            ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), nullptr, img1.width, img1.height, &mean_val);
            break;
        case ExecutionMode::AVX2:
            ciede2000ImageAVX2Kernel(img1.data.data(), img2.data.data(), nullptr, img1.width, img1.height, &mean_val);
            break;
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), nullptr, img1.width, img1.height, &mean_val);
            } else if (isAVX2Supported()) {
                ciede2000ImageAVX2Kernel(img1.data.data(), img2.data.data(), nullptr, img1.width, img1.height, &mean_val);
            } else {
                ciede2000ImageScalarKernel(img1.data.data(), img2.data.data(), nullptr, img1.width, img1.height, &mean_val);
            }
            break;
    }

    return mean_val;
}

} // namespace pixelforge

