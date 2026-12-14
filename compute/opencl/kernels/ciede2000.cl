/**
 * PixelForge OpenCL Kernel: CIEDE2000
 *
 * Implements perceptual color difference calculation:
 *   1. 8-bit sRGB -> linear RGB (IEC 61966-2-1)
 *   2. linear RGB -> CIE XYZ (D65 standard observer 2°)
 *   3. CIE XYZ -> CIELAB (L*, a*, b*)
 *   4. CIEDE2000 Delta E evaluation (Sharma 2005 formulation)
 *
 * Output: Full 2D float32 Delta E map (out_diff_map).
 */

#ifndef M_PI_F
  #define M_PI_F 3.14159265358979323846f
#endif

#define DEG2RAD_F (M_PI_F / 180.0f)
#define RAD2DEG_F (180.0f / M_PI_F)
#define CONST_25_POW_7_F 6103515625.0f

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float f_cielab(float t) {
    const float delta_cubed = 0.008856451679035631f; // (6/29)^3
    return (t > delta_cubed) ? cbrt(t) : ((841.0f / 108.0f) * t + (4.0f / 29.0f));
}

inline void rgb_to_lab(uchar r_b, uchar g_b, uchar b_b, float* L, float* a, float* b) {
    const float r_lin = srgb_to_linear((float)r_b * (1.0f / 255.0f));
    const float g_lin = srgb_to_linear((float)g_b * (1.0f / 255.0f));
    const float b_lin = srgb_to_linear((float)b_b * (1.0f / 255.0f));

    // Linear RGB to CIE XYZ (D65)
    const float X = 0.4124564f * r_lin + 0.3575761f * g_lin + 0.1804375f * b_lin;
    const float Y = 0.2126729f * r_lin + 0.7151522f * g_lin + 0.0721750f * b_lin;
    const float Z = 0.0193339f * r_lin + 0.1191920f * g_lin + 0.9503041f * b_lin;

    // D65 reference white normalized
    const float xr = X / 0.95047f;
    const float yr = Y / 1.00000f;
    const float zr = Z / 1.08883f;

    const float fx = f_cielab(xr);
    const float fy = f_cielab(yr);
    const float fz = f_cielab(zr);

    *L = 116.0f * fy - 16.0f;
    *a = 500.0f * (fx - fy);
    *b = 200.0f * (fy - fz);
}

inline float calculate_hue_deg(float b, float a_prime) {
    if (a_prime == 0.0f && b == 0.0f) return 0.0f;
    float deg = atan2(b, a_prime) * RAD2DEG_F;
    return (deg >= 0.0f) ? deg : (deg + 360.0f);
}

inline float ciede2000_eval(
    float L1, float a1, float b1,
    float L2, float a2, float b2
) {
    // Step 1: Calculate C_prime, a_prime
    const float C1 = sqrt(a1 * a1 + b1 * b1);
    const float C2 = sqrt(a2 * a2 + b2 * b2);
    const float C_bar = 0.5f * (C1 + C2);
    const float C_bar_7 = pow(C_bar, 7.0f);
    const float G = 0.5f * (1.0f - sqrt(C_bar_7 / (C_bar_7 + CONST_25_POW_7_F)));

    const float a1_prime = (1.0f + G) * a1;
    const float a2_prime = (1.0f + G) * a2;
    const float C1_prime = sqrt(a1_prime * a1_prime + b1 * b1);
    const float C2_prime = sqrt(a2_prime * a2_prime + b2 * b2);

    const float h1_prime = calculate_hue_deg(b1, a1_prime);
    const float h2_prime = calculate_hue_deg(b2, a2_prime);

    // Step 2: Differences delta_L', delta_C', delta_h'
    const float delta_L_prime = L2 - L1;
    const float delta_C_prime = C2_prime - C1_prime;

    float delta_h_prime = 0.0f;
    if (C1_prime != 0.0f && C2_prime != 0.0f) {
        const float diff = h2_prime - h1_prime;
        if (fabs(diff) <= 180.0f) {
            delta_h_prime = diff;
        } else if (diff > 180.0f) {
            delta_h_prime = diff - 360.0f;
        } else {
            delta_h_prime = diff + 360.0f;
        }
    }
    const float delta_H_prime = 2.0f * sqrt(C1_prime * C2_prime) * sin(0.5f * delta_h_prime * DEG2RAD_F);

    // Step 3: Mean values
    const float L_bar_prime = 0.5f * (L1 + L2);
    const float C_bar_prime = 0.5f * (C1_prime + C2_prime);

    float h_bar_prime = 0.0f;
    if (C1_prime == 0.0f || C2_prime == 0.0f) {
        h_bar_prime = h1_prime + h2_prime;
    } else {
        const float diff = fabs(h1_prime - h2_prime);
        const float sum = h1_prime + h2_prime;
        if (diff <= 180.0f) {
            h_bar_prime = 0.5f * sum;
        } else if (sum < 360.0f) {
            h_bar_prime = 0.5f * (sum + 360.0f);
        } else {
            h_bar_prime = 0.5f * (sum - 360.0f);
        }
    }

    const float T = 1.0f
        - 0.17f * cos((h_bar_prime - 30.0f) * DEG2RAD_F)
        + 0.24f * cos((2.0f * h_bar_prime) * DEG2RAD_F)
        + 0.32f * cos((3.0f * h_bar_prime + 6.0f) * DEG2RAD_F)
        - 0.20f * cos((4.0f * h_bar_prime - 63.0f) * DEG2RAD_F);

    // Step 4: Weighting functions SL, SC, SH, and RT rotation factor
    const float L_diff_sq = (L_bar_prime - 50.0f) * (L_bar_prime - 50.0f);
    const float S_L = 1.0f + (0.015f * L_diff_sq) / sqrt(20.0f + L_diff_sq);
    const float S_C = 1.0f + 0.045f * C_bar_prime;
    const float S_H = 1.0f + 0.015f * C_bar_prime * T;

    const float delta_theta = 30.0f * exp(-pow((h_bar_prime - 275.0f) / 25.0f, 2.0f));
    const float C_bar_prime_7 = pow(C_bar_prime, 7.0f);
    const float R_C = 2.0f * sqrt(C_bar_prime_7 / (C_bar_prime_7 + CONST_25_POW_7_F));
    const float R_T = -sin(2.0f * delta_theta * DEG2RAD_F) * R_C;

    // Step 5: Total color difference dE00
    const float term_L = delta_L_prime / S_L;
    const float term_C = delta_C_prime / S_C;
    const float term_H = delta_H_prime / S_H;

    const float dE00_sq = term_L * term_L +
                          term_C * term_C +
                          term_H * term_H +
                          R_T * term_C * term_H;

    return sqrt(max(0.0f, dE00_sq));
}

__kernel void ciede2000_image(
    __global const uchar* img1,
    __global const uchar* img2,
    __global float* out_diff_map,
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

    float L1, a1, b1;
    float L2, a2, b2;

    rgb_to_lab(img1[rgb_idx + 0], img1[rgb_idx + 1], img1[rgb_idx + 2], &L1, &a1, &b1);
    rgb_to_lab(img2[rgb_idx + 0], img2[rgb_idx + 1], img2[rgb_idx + 2], &L2, &a2, &b2);

    const float dE = ciede2000_eval(L1, a1, b1, L2, a2, b2);
    out_diff_map[pixel_idx] = dE;
}
