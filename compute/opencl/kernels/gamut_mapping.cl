/**
 * PixelForge OpenCL Kernel: Gamut Mapping
 *
 * Implements:
 * 1. Direct RGB channel clipping (identity copy for sRGB-bounded inputs)
 * 2. Perceptual CIELCh Chroma Compression:
 *    sRGB -> XYZ -> CIELAB -> CIELCh
 *    Test sRGB gamut boundary ([-1e-5, 1.0 + 1e-5])
 *    Binary search on Chroma C (20 iterations) keeping Lightness and Hue constant
 *    CIELCh -> CIELAB -> XYZ -> Linear sRGB -> Non-linear sRGB (IEC 61966-2-1)
 */

#ifndef M_PI_F
  #define M_PI_F 3.14159265358979323846f
#endif

#define DEG2RAD_F (M_PI_F / 180.0f)
#define RAD2DEG_F (180.0f / M_PI_F)

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float f_cielab(float t) {
    const float delta_cubed = 0.008856451679035631f; // (6/29)^3
    return (t > delta_cubed) ? cbrt(t) : ((841.0f / 108.0f) * t + (4.0f / 29.0f));
}

inline float f_cielab_inv(float t) {
    const float delta = 6.0f / 29.0f;
    return (t > delta) ? (t * t * t) : ((108.0f / 841.0f) * (t - 4.0f / 29.0f));
}

inline float linear_to_srgb(float c) {
    const float clamped = clamp(c, 0.0f, 1.0f);
    return (clamped <= 0.0031308f) ? (12.92f * clamped) : (1.055f * pow(clamped, 1.0f / 2.4f) - 0.055f);
}

inline void lab_to_linear_rgb(float L, float a, float b, float* r_lin, float* g_lin, float* b_lin) {
    const float fy = (L + 16.0f) / 116.0f;
    const float fx = a / 500.0f + fy;
    const float fz = fy - b / 200.0f;

    const float X = 0.95047f * f_cielab_inv(fx);
    const float Y = 1.00000f * f_cielab_inv(fy);
    const float Z = 1.08883f * f_cielab_inv(fz);

    *r_lin =  3.24045484f * X - 1.53713885f * Y - 0.49853155f * Z;
    *g_lin = -0.96926639f * X + 1.87601093f * Y + 0.04155609f * Z;
    *b_lin =  0.05564342f * X - 0.20402585f * Y + 1.05722519f * Z;
}

inline bool is_in_srgb_gamut(float L, float a, float b, float tol) {
    float r_lin, g_lin, b_lin;
    lab_to_linear_rgb(L, a, b, &r_lin, &g_lin, &b_lin);
    return (r_lin >= -tol && r_lin <= 1.0f + tol) &&
           (g_lin >= -tol && g_lin <= 1.0f + tol) &&
           (b_lin >= -tol && b_lin <= 1.0f + tol);
}

__kernel void gamut_mapping_clip(
    __global const uchar* src,
    __global uchar* dst,
    const int total_bytes
) {
    const int gid = get_global_id(0);
    if (gid < total_bytes) {
        dst[gid] = src[gid];
    }
}

__kernel void gamut_mapping_chroma(
    __global const uchar* src,
    __global uchar* dst,
    const int width,
    const int height
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int pixel_idx = y * width + x;
    const int rgb_idx = pixel_idx * 3;

    const float r_lin = srgb_to_linear((float)src[rgb_idx + 0] * (1.0f / 255.0f));
    const float g_lin = srgb_to_linear((float)src[rgb_idx + 1] * (1.0f / 255.0f));
    const float b_lin = srgb_to_linear((float)src[rgb_idx + 2] * (1.0f / 255.0f));

    const float X = 0.4124564f * r_lin + 0.3575761f * g_lin + 0.1804375f * b_lin;
    const float Y = 0.2126729f * r_lin + 0.7151522f * g_lin + 0.0721750f * b_lin;
    const float Z = 0.0193339f * r_lin + 0.1191920f * g_lin + 0.9503041f * b_lin;

    const float xr = X / 0.95047f;
    const float yr = Y / 1.00000f;
    const float zr = Z / 1.08883f;

    const float fx = f_cielab(xr);
    const float fy = f_cielab(yr);
    const float fz = f_cielab(zr);

    const float L = 116.0f * fy - 16.0f;
    const float a = 500.0f * (fx - fy);
    const float b = 200.0f * (fy - fz);

    // Boundary cases: Pure Black / Pure White
    if (L <= 0.0f) {
        dst[rgb_idx + 0] = 0;
        dst[rgb_idx + 1] = 0;
        dst[rgb_idx + 2] = 0;
        return;
    }
    if (L >= 100.0f) {
        dst[rgb_idx + 0] = 255;
        dst[rgb_idx + 1] = 255;
        dst[rgb_idx + 2] = 255;
        return;
    }

    // Convert to LCh
    const float C = sqrt(a * a + b * b);
    float h_deg = 0.0f;
    if (a != 0.0f || b != 0.0f) {
        h_deg = atan2(b, a) * RAD2DEG_F;
        if (h_deg < 0.0f) h_deg += 360.0f;
    }
    const float rad = h_deg * DEG2RAD_F;
    const float cos_h = cos(rad);
    const float sin_h = sin(rad);

    float final_r_lin, final_g_lin, final_b_lin;

    if (is_in_srgb_gamut(L, a, b, 1e-5f)) {
        lab_to_linear_rgb(L, a, b, &final_r_lin, &final_g_lin, &final_b_lin);
    } else {
        // Binary search along chroma C in [0.0, C]
        float c_low = 0.0f;
        float c_high = C;

        for (int iter = 0; iter < 20; ++iter) {
            const float c_mid = 0.5f * (c_low + c_high);
            const float a_test = c_mid * cos_h;
            const float b_test = c_mid * sin_h;

            if (is_in_srgb_gamut(L, a_test, b_test, 1e-5f)) {
                c_low = c_mid;
            } else {
                c_high = c_mid;
            }
        }

        const float a_mapped = c_low * cos_h;
        const float b_mapped = c_low * sin_h;
        lab_to_linear_rgb(L, a_mapped, b_mapped, &final_r_lin, &final_g_lin, &final_b_lin);
    }

    dst[rgb_idx + 0] = (uchar)clamp(round(linear_to_srgb(final_r_lin) * 255.0f), 0.0f, 255.0f);
    dst[rgb_idx + 1] = (uchar)clamp(round(linear_to_srgb(final_g_lin) * 255.0f), 0.0f, 255.0f);
    dst[rgb_idx + 2] = (uchar)clamp(round(linear_to_srgb(final_b_lin) * 255.0f), 0.0f, 255.0f);
}
