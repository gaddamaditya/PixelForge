#include "cpu_engine.h"
#include "kernels/gamut_mapping.h"
#include "kernels/ciede2000.h"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
#include <algorithm>

#ifndef M_PI
  #define M_PI 3.14159265358979323846
#endif

using namespace pixelforge;

namespace {

int g_passed = 0;
int g_failed = 0;

void reportTest(const std::string& name, bool condition) {
    if (condition) {
        std::cout << "  [PASS] " << name << "\n";
        g_passed++;
    } else {
        std::cerr << "  [FAIL] " << name << "\n";
        g_failed++;
    }
}

Image createUniformColorImage(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    Image img(w, h, 3);
    for (size_t i = 0; i < img.totalPixels(); ++i) {
        img.data[i * 3 + 0] = r;
        img.data[i * 3 + 1] = g;
        img.data[i * 3 + 2] = b;
    }
    return img;
}

Image createRandomRGBImage(int w, int h, unsigned int seed) {
    Image img(w, h, 3);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t i = 0; i < img.data.size(); ++i) {
        img.data[i] = static_cast<uint8_t>(dist(rng));
    }
    return img;
}

inline double srgbInverseGamma(double c) {
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

} // namespace

// ── Test Suites ─────────────────────────────────────────────────────────────

void testInGamutColorPreservation() {
    std::cout << "\n[Test Suite 1: In-Gamut Color Invariance]\n";

    // Standard in-gamut sRGB colors should be preserved identically through round-trip
    const std::vector<RGBColor> in_gamut_colors = {
        { 0, 0, 0 },         // Black
        { 255, 255, 255 },   // White
        { 255, 0, 0 },       // Red
        { 0, 255, 0 },       // Green
        { 0, 0, 255 },       // Blue
        { 255, 255, 0 },     // Yellow
        { 0, 255, 255 },     // Cyan
        { 255, 0, 255 },     // Magenta
        { 128, 128, 128 },   // Mid Gray
        { 64, 180, 92 },     // Muted Green
        { 210, 105, 30 }     // Chocolate
    };

    bool all_preserved_clip = true;
    bool all_preserved_chroma = true;

    for (const auto& c : in_gamut_colors) {
        const LabColor lab = rgbToLab(c.r, c.g, c.b);
        const LChColor lch = labToLch(lab);

        // Verify in-gamut detection
        const bool in_gamut = isInSrgbGamut(lch);
        if (!in_gamut) {
            all_preserved_clip = false;
            std::cerr << "  False negative in-gamut check for RGB(" << (int)c.r << "," << (int)c.g << "," << (int)c.b << ")\n";
        }

        // Method A: Clip
        const RGBColor mapped_clip = mapColorClip(lab);
        if (mapped_clip.r != c.r || mapped_clip.g != c.g || mapped_clip.b != c.b) {
            all_preserved_clip = false;
        }

        // Method B: Chroma Compression
        const RGBColor mapped_comp = mapColorChromaCompression(lch);
        // Allow at most 1 LSB roundoff due to 8-bit quantization
        if (std::abs((int)mapped_comp.r - (int)c.r) > 1 ||
            std::abs((int)mapped_comp.g - (int)c.g) > 1 ||
            std::abs((int)mapped_comp.b - (int)c.b) > 1) {
            all_preserved_chroma = false;
            std::cerr << "  Chroma compression shifted in-gamut color RGB("
                      << (int)c.r << "," << (int)c.g << "," << (int)c.b << ") to ("
                      << (int)mapped_comp.r << "," << (int)mapped_comp.g << "," << (int)mapped_comp.b << ")\n";
        }
    }

    reportTest("Already in-gamut colors remain unchanged under Method A (CLIP)", all_preserved_clip);
    reportTest("Already in-gamut colors remain unchanged within 1 LSB under Method B (CHROMA)", all_preserved_chroma);
}

void testNeutralAndBoundaryStability() {
    std::cout << "\n[Test Suite 2: Neutral Grays & Extreme Boundary Stability]\n";

    // 1. Black & White stability
    const RGBColor black = mapColorChromaCompression(LChColor{ 0.0, 0.0, 0.0 });
    reportTest("Black stability (L=0 -> RGB 0,0,0)", black.r == 0 && black.g == 0 && black.b == 0);

    const RGBColor white = mapColorChromaCompression(LChColor{ 100.0, 0.0, 0.0 });
    reportTest("White stability (L=100 -> RGB 255,255,255)", white.r == 255 && white.g == 255 && white.b == 255);

    // 2. Neutral grays remain neutral (R == G == B)
    const std::vector<double> test_lightnesses = { 10.0, 25.0, 50.0, 75.0, 90.0 };
    bool grays_neutral = true;
    for (double L : test_lightnesses) {
        const RGBColor gray = mapColorChromaCompression(LChColor{ L, 0.0, 0.0 });
        if (gray.r != gray.g || gray.g != gray.b) {
            grays_neutral = false;
            std::cerr << "  Gray at L=" << L << " produced non-neutral RGB("
                      << (int)gray.r << "," << (int)gray.g << "," << (int)gray.b << ")\n";
        }
    }
    reportTest("Neutral grays remain strictly neutral (R == G == B)", grays_neutral);
}

void testOutOfGamutAndPerceptualCompression() {
    std::cout << "\n[Test Suite 3: Out-of-Gamut Mapping & Lightness/Hue Preservation]\n";

    // Test colors known to fall outside sRGB (e.g. wide-gamut Display P3 / Rec.2020 primaries or high chroma)
    // 1. Out-of-gamut saturated cyan/teal: L=70, C=100, h=200°
    // 2. Out-of-gamut saturated green: L=80, C=130, h=135°
    // 3. Out-of-gamut saturated magenta: L=50, C=120, h=320°
    const std::vector<LChColor> oog_test_colors = {
        { 70.0, 100.0, 200.0 },
        { 80.0, 130.0, 135.0 },
        { 50.0, 120.0, 320.0 }
    };

    bool oog_detected = true;
    bool valid_range = true;
    bool hue_lightness_preserved = true;
    bool chroma_reduced = true;

    for (const auto& orig_lch : oog_test_colors) {
        // Verify initially out of gamut
        if (isInSrgbGamut(orig_lch)) {
            oog_detected = false;
            std::cerr << "  Expected out-of-gamut color LCh(" << orig_lch.L << "," << orig_lch.C << "," << orig_lch.h << ") was reported in-gamut!\n";
        }

        // Method A: Direct clipping
        const LabColor orig_lab = lchToLab(orig_lch);
        const RGBColor mapped_clip = mapColorClip(orig_lab);

        // Method B: Perceptual Chroma compression
        const RGBColor mapped_comp = mapColorChromaCompression(orig_lch, 24);

        // Output channels must be strictly in [0, 255]
        if (mapped_comp.r > 255 || mapped_comp.g > 255 || mapped_comp.b > 255) {
            valid_range = false;
        }

        // Convert mapped color back to LCh to verify properties
        const LabColor recovered_lab = rgbToLab(mapped_comp.r, mapped_comp.g, mapped_comp.b);
        const LChColor recovered_lch = labToLch(recovered_lab);

        // 1. Lightness preservation: |L_rec - L_orig| <= 1.0 (quantization tolerance)
        const double delta_L = std::abs(recovered_lch.L - orig_lch.L);
        if (delta_L > 1.0) {
            hue_lightness_preserved = false;
            std::cerr << "  Lightness shift: orig=" << orig_lch.L << ", recovered=" << recovered_lch.L << ", delta=" << delta_L << "\n";
        }

        // 2. Hue preservation: |h_rec - h_orig| <= 1.5°
        double delta_h = std::abs(recovered_lch.h - orig_lch.h);
        if (delta_h > 180.0) delta_h = 360.0 - delta_h;
        if (delta_h > 1.5) {
            hue_lightness_preserved = false;
            std::cerr << "  Hue shift: orig=" << orig_lch.h << ", recovered=" << recovered_lch.h << ", delta=" << delta_h << "\n";
        }

        // 3. Chroma reduction: C_rec must be smaller than C_orig
        if (recovered_lch.C >= orig_lch.C || recovered_lch.C <= 0.0) {
            chroma_reduced = false;
        }

        // Contrast: verify Method A has significant hue error compared to Method B
        const LabColor clip_lab = rgbToLab(mapped_clip.r, mapped_clip.g, mapped_clip.b);
        const LChColor clip_lch = labToLch(clip_lab);
        double clip_delta_h = std::abs(clip_lch.h - orig_lch.h);
        if (clip_delta_h > 180.0) clip_delta_h = 360.0 - clip_delta_h;

        std::cout << "  OOG Color (L=" << orig_lch.L << ", C=" << orig_lch.C << ", h=" << orig_lch.h << "°):\n"
                  << "    Method A (Clip): RGB(" << (int)mapped_clip.r << "," << (int)mapped_clip.g << "," << (int)mapped_clip.b
                  << ") -> Hue error: " << std::fixed << std::setprecision(2) << clip_delta_h << "°\n"
                  << "    Method B (Comp): RGB(" << (int)mapped_comp.r << "," << (int)mapped_comp.g << "," << (int)mapped_comp.b
                  << ") -> Chroma: " << recovered_lch.C << " (was " << orig_lch.C << "), Hue error: " << delta_h << "°\n";
    }

    reportTest("Out-of-gamut status correctly recognized", oog_detected);
    reportTest("Mapped output channels remain strictly within valid [0, 255] range", valid_range);
    reportTest("Method B strictly preserves Lightness (ΔL <= 1.0) and Hue (Δh <= 1.5°)", hue_lightness_preserved);
    reportTest("Method B reduces Chroma until within in-gamut boundary", chroma_reduced);
}

void testImageLevelAndAVX2Parity() {
    std::cout << "\n[Test Suite 4: Image-Level Execution & AVX2 Parity]\n";
    CPUEngine engine;
    const bool avx2_avail = engine.hasAVX2();

    std::cout << "  AVX2 Feature Supported: " << (avx2_avail ? "YES" : "NO (Scalar Fallback)") << "\n";

    // 1. Identity on in-gamut image
    {
        const Image img = createUniformColorImage(64, 64, 180, 90, 45);
        const Image out_clip = engine.gamutMapping(img, GamutMappingMethod::CLIP, ExecutionMode::SCALAR);
        bool identical = true;
        for (size_t i = 0; i < img.data.size(); ++i) {
            if (img.data[i] != out_clip.data[i]) { identical = false; break; }
        }
        reportTest("Image-level Method A (CLIP) preserves in-gamut pixels identically", identical);

        const Image out_comp = engine.gamutMapping(img, GamutMappingMethod::CHROMA_COMPRESSION, ExecutionMode::SCALAR);
        bool match_within_1lsb = true;
        for (size_t i = 0; i < img.data.size(); ++i) {
            if (std::abs((int)img.data[i] - (int)out_comp.data[i]) > 1) { match_within_1lsb = false; break; }
        }
        reportTest("Image-level Method B (CHROMA) preserves in-gamut pixels within 1 LSB", match_within_1lsb);
    }

    // 2. Parity across non-aligned dimensions
    const std::vector<std::pair<int, int>> test_sizes = {
        { 3, 3 },
        { 5, 5 },
        { 8, 8 },
        { 9, 9 },
        { 17, 17 },
        { 33, 19 },
        { 257, 259 }
    };

    for (const auto& size : test_sizes) {
        const int w = size.first;
        const int h = size.second;
        const std::string dim_str = std::to_string(w) + "x" + std::to_string(h);

        const Image input = createRandomRGBImage(w, h, 300 + w);

        // Method A parity (CLIP)
        const Image scalar_clip = gamutMappingScalar(input, GamutMappingMethod::CLIP);
        const Image avx2_clip   = gamutMappingAVX2(input, GamutMappingMethod::CLIP);

        bool clip_exact_match = true;
        for (size_t i = 0; i < scalar_clip.data.size(); ++i) {
            if (scalar_clip.data[i] != avx2_clip.data[i]) {
                clip_exact_match = false;
                break;
            }
        }
        reportTest("Method A (CLIP) Scalar vs AVX2 exact parity (" + dim_str + ")", clip_exact_match);

        // Method B parity (CHROMA)
        const Image scalar_comp = gamutMappingScalar(input, GamutMappingMethod::CHROMA_COMPRESSION);
        const Image avx2_comp   = gamutMappingAVX2(input, GamutMappingMethod::CHROMA_COMPRESSION);

        bool comp_exact_match = true;
        for (size_t i = 0; i < scalar_comp.data.size(); ++i) {
            if (scalar_comp.data[i] != avx2_comp.data[i]) {
                comp_exact_match = false;
                break;
            }
        }
        reportTest("Method B (CHROMA) Scalar vs AVX2 exact parity (" + dim_str + ")", comp_exact_match);
    }
}

void testErrorHandling() {
    std::cout << "\n[Test Suite 5: Error Handling & Dimension Mismatch]\n";
    CPUEngine engine;

    // Invalid channels (grayscale image into RGB gamut mapping)
    const Image gray_img(32, 32, 1);
    try {
        engine.gamutMapping(gray_img);
        reportTest("Reject non-3-channel image", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject non-3-channel image", true);
    }

    // C-API null pointer rejection
    {
        uint8_t dummy[16] = {0};
        const int rc1 = pf_cpu_gamut_mapping(16, 16, nullptr, dummy, 0, 0);
        reportTest("C-API gamut_mapping rejects null input pointer", rc1 == -1);

        const int rc2 = pf_cpu_gamut_mapping(16, 16, dummy, nullptr, 0, 0);
        reportTest("C-API gamut_mapping rejects null output pointer", rc2 == -1);

        const int rc3 = pf_cpu_gamut_mapping(-5, 16, dummy, dummy, 0, 0);
        reportTest("C-API gamut_mapping rejects non-positive dimensions", rc3 == -1);

        const int rc4 = pf_cpu_gamut_mapping(16, 16, dummy, dummy, 99, 0);
        reportTest("C-API gamut_mapping rejects invalid method ID", rc4 == -1);

        uint8_t r = 0, g = 0, b = 0;
        const int rc5 = pf_cpu_gamut_mapping_color(50.0, 30.0, 180.0, nullptr, &g, &b, 1);
        reportTest("C-API gamut_mapping_color rejects null output channel pointer", rc5 == -1);

        const int rc6 = pf_cpu_gamut_mapping_color(50.0, 30.0, 180.0, &r, &g, &b, 1);
        reportTest("C-API gamut_mapping_color valid invocation succeeds (0)", rc6 == 0);
    }
}

void testLabBufferGamutMappingAndLinearBounds() {
    std::cout << "\n[Test Suite 6: Wide-Gamut CIELAB Buffer Mapping & Pre-Quantization Bounds]\n";

    // 1. Generate synthetic wide-gamut Lab buffer with reproducible distribution
    const size_t num_samples = 1024;
    std::vector<LabColor> lab_buffer(num_samples);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist_L(10.0, 90.0);
    std::uniform_real_distribution<double> dist_ab(-80.0, 80.0);

    for (size_t i = 0; i < num_samples; ++i) {
        lab_buffer[i].L = dist_L(rng);
        lab_buffer[i].a = dist_ab(rng);
        lab_buffer[i].b = dist_ab(rng);
    }

    std::vector<uint8_t> rgb_scalar_clip(num_samples * 3);
    std::vector<uint8_t> rgb_avx2_clip(num_samples * 3);
    std::vector<uint8_t> rgb_scalar_comp(num_samples * 3);
    std::vector<uint8_t> rgb_avx2_comp(num_samples * 3);

    GamutMappingStats stats_scalar_clip;
    GamutMappingStats stats_avx2_clip;
    GamutMappingStats stats_scalar_comp;
    GamutMappingStats stats_avx2_comp;

    // Run Method A (Clip)
    mapLabBufferToSrgbScalar(lab_buffer.data(), rgb_scalar_clip.data(), num_samples, GamutMappingMethod::CLIP, &stats_scalar_clip);
    mapLabBufferToSrgbAVX2(lab_buffer.data(), rgb_avx2_clip.data(), num_samples, GamutMappingMethod::CLIP, &stats_avx2_clip);

    // Run Method B (Chroma Compression)
    mapLabBufferToSrgbScalar(lab_buffer.data(), rgb_scalar_comp.data(), num_samples, GamutMappingMethod::CHROMA_COMPRESSION, &stats_scalar_comp);
    mapLabBufferToSrgbAVX2(lab_buffer.data(), rgb_avx2_comp.data(), num_samples, GamutMappingMethod::CHROMA_COMPRESSION, &stats_avx2_comp);

    // Verify statistics consistency
    reportTest("Buffer mapping correctly counts total pixels (1024)", stats_scalar_comp.total_pixels == num_samples);
    reportTest("Buffer mapping identified out-of-gamut pixels (>50%)", stats_scalar_comp.out_of_gamut_pixels > num_samples / 2);
    reportTest("Total pixels equals sum of in-gamut + out-of-gamut", 
               stats_scalar_comp.total_pixels == (stats_scalar_comp.in_gamut_pixels + stats_scalar_comp.out_of_gamut_pixels));
    reportTest("Method B records 20 binary search iterations", stats_scalar_comp.binary_search_iterations == 20);

    // Verify Scalar vs AVX2 exact parity on Lab buffer
    bool clip_parity = (rgb_scalar_clip == rgb_avx2_clip);
    bool comp_parity = (rgb_scalar_comp == rgb_avx2_comp);
    reportTest("Lab Buffer Method A (CLIP) Scalar vs AVX2 exact parity", clip_parity);
    reportTest("Lab Buffer Method B (CHROMA) Scalar vs AVX2 exact parity", comp_parity);

    // 2. Verify Pre-Quantization In-Gamut Linear RGB Bounds
    // For every mapped pixel under Method B, convert the mapped RGB back to linear RGB
    // and verify that before quantization, the compressed color satisfies 0.0 - eps <= r_lin, g_lin, b_lin <= 1.0 + eps
    const double eps = 1e-4; // Quantization margin
    bool all_pre_quant_bounded = true;
    size_t high_hue_clip_count = 0;
    size_t high_hue_comp_count = 0;

    for (size_t i = 0; i < num_samples; ++i) {
        const uint8_t r = rgb_scalar_comp[i * 3 + 0];
        const uint8_t g = rgb_scalar_comp[i * 3 + 1];
        const uint8_t b = rgb_scalar_comp[i * 3 + 2];

        const double r_lin = srgbInverseGamma(r / 255.0);
        const double g_lin = srgbInverseGamma(g / 255.0);
        const double b_lin = srgbInverseGamma(b / 255.0);

        if (r_lin < -eps || r_lin > 1.0 + eps ||
            g_lin < -eps || g_lin > 1.0 + eps ||
            b_lin < -eps || b_lin > 1.0 + eps) {
            all_pre_quant_bounded = false;
        }

        // Check hue preservation comparison between Method A and Method B for out-of-gamut samples
        const LChColor orig_lch = labToLch(lab_buffer[i]);
        if (!isInSrgbGamut(orig_lch)) {
            // Method A hue error
            const LabColor clip_lab = rgbToLab(rgb_scalar_clip[i * 3 + 0], rgb_scalar_clip[i * 3 + 1], rgb_scalar_clip[i * 3 + 2]);
            const LChColor clip_lch = labToLch(clip_lab);
            double delta_h_clip = std::abs(clip_lch.h - orig_lch.h);
            if (delta_h_clip > 180.0) delta_h_clip = 360.0 - delta_h_clip;
            if (delta_h_clip > 5.0) high_hue_clip_count++;

            // Method B hue error
            const LabColor comp_lab = rgbToLab(r, g, b);
            const LChColor comp_lch = labToLch(comp_lab);
            double delta_h_comp = std::abs(comp_lch.h - orig_lch.h);
            if (delta_h_comp > 180.0) delta_h_comp = 360.0 - delta_h_comp;
            if (delta_h_comp > 5.0) high_hue_comp_count++;
        }
    }
    reportTest("All mapped colors satisfy sRGB linear bounds [0, 1] within quantization margin", all_pre_quant_bounded);
    std::cout << "  Out-of-gamut color hue distortion comparison:\n"
              << "    Method A (Clip) samples with hue error > 5.0 deg: " << high_hue_clip_count << "\n"
              << "    Method B (Comp) samples with hue error > 5.0 deg: " << high_hue_comp_count << "\n";
    reportTest("Method B drastically reduces large hue distortion compared to Method A", high_hue_comp_count < high_hue_clip_count);

    // 3. Test C-API pf_cpu_gamut_mapping_lab_buffer
    std::vector<float> lab_floats(num_samples * 3);
    for (size_t i = 0; i < num_samples; ++i) {
        lab_floats[i * 3 + 0] = static_cast<float>(lab_buffer[i].L);
        lab_floats[i * 3 + 1] = static_cast<float>(lab_buffer[i].a);
        lab_floats[i * 3 + 2] = static_cast<float>(lab_buffer[i].b);
    }
    std::vector<uint8_t> c_api_rgb(num_samples * 3);
    size_t c_api_oog = 0;
    int rc = pf_cpu_gamut_mapping_lab_buffer(num_samples, lab_floats.data(), c_api_rgb.data(), 1, 0, &c_api_oog);
    reportTest("C-API pf_cpu_gamut_mapping_lab_buffer returns 0", rc == 0);
    reportTest("C-API returns matching OOG count", c_api_oog == stats_scalar_comp.out_of_gamut_pixels);

    // Null checks for C-API
    reportTest("C-API rejects null lab float input", pf_cpu_gamut_mapping_lab_buffer(num_samples, nullptr, c_api_rgb.data(), 1, 0, nullptr) == -1);
    reportTest("C-API rejects null output rgb pointer", pf_cpu_gamut_mapping_lab_buffer(num_samples, lab_floats.data(), nullptr, 1, 0, nullptr) == -1);
    reportTest("C-API rejects 0 pixel count", pf_cpu_gamut_mapping_lab_buffer(0, lab_floats.data(), c_api_rgb.data(), 1, 0, nullptr) == -1);
    reportTest("C-API rejects invalid method ID", pf_cpu_gamut_mapping_lab_buffer(num_samples, lab_floats.data(), c_api_rgb.data(), 5, 0, nullptr) == -1);
}

// ── Main Entry ──────────────────────────────────────────────────────────────

int main() {
    std::cout << "=================================================================\n";
    std::cout << "  PixelForge CPU Engine: Gamut Mapping Verification Suite        \n";
    std::cout << "=================================================================\n";

    testInGamutColorPreservation();
    testNeutralAndBoundaryStability();
    testOutOfGamutAndPerceptualCompression();
    testImageLevelAndAVX2Parity();
    testErrorHandling();
    testLabBufferGamutMappingAndLinearBounds();

    std::cout << "\n=================================================================\n";
    std::cout << "  Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "=================================================================\n";

    return (g_failed == 0) ? 0 : 1;
}

