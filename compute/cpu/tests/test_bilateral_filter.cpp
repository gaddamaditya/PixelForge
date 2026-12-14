#include "cpu_engine.h"

#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
#include <algorithm>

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

// ── Synthetic Image Generators ──────────────────────────────────────────────

Image createUniformColor(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    Image img(w, h, 3);
    for (size_t i = 0; i < img.totalPixels(); ++i) {
        img.data[i * 3 + 0] = r;
        img.data[i * 3 + 1] = g;
        img.data[i * 3 + 2] = b;
    }
    return img;
}

Image createUniformGrayscale(int w, int h, uint8_t val) {
    Image img(w, h, 1);
    std::fill(img.data.begin(), img.data.end(), val);
    return img;
}

Image createStepEdge(int w, int h) {
    Image img(w, h, 3);
    const int mid_x = w / 2;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            const uint8_t val = (x < mid_x) ? 0 : 255;
            img.data[idx + 0] = val;
            img.data[idx + 1] = val;
            img.data[idx + 2] = val;
        }
    }
    return img;
}

Image createNoisyFlat(int w, int h, uint8_t base_val, int noise_range) {
    Image img(w, h, 3);
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> dist(-noise_range, noise_range);
    for (size_t i = 0; i < img.totalPixels(); ++i) {
        const int n1 = std::min(255, std::max(0, static_cast<int>(base_val) + dist(rng)));
        const int n2 = std::min(255, std::max(0, static_cast<int>(base_val) + dist(rng)));
        const int n3 = std::min(255, std::max(0, static_cast<int>(base_val) + dist(rng)));
        img.data[i * 3 + 0] = static_cast<uint8_t>(n1);
        img.data[i * 3 + 1] = static_cast<uint8_t>(n2);
        img.data[i * 3 + 2] = static_cast<uint8_t>(n3);
    }
    return img;
}

Image createRandomRGB(int w, int h, unsigned int seed = 42) {
    Image img(w, h, 3);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t i = 0; i < img.data.size(); ++i) {
        img.data[i] = static_cast<uint8_t>(dist(rng));
    }
    return img;
}

Image createRandomGray(int w, int h, unsigned int seed = 42) {
    Image img(w, h, 1);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t i = 0; i < img.data.size(); ++i) {
        img.data[i] = static_cast<uint8_t>(dist(rng));
    }
    return img;
}

} // namespace

// ── Test Suites ─────────────────────────────────────────────────────────────

void testUniformInvariance() {
    std::cout << "\n[Test Suite: Uniform Invariance]\n";
    CPUEngine engine;

    // RGB Uniform Invariance
    {
        const Image img = createUniformColor(64, 64, 128, 64, 200);
        const Image filtered = engine.applyBilateralFilter(img, 5, 2.0f, 30.0f, ExecutionMode::SCALAR);

        bool identical = true;
        for (size_t i = 0; i < img.data.size(); ++i) {
            if (img.data[i] != filtered.data[i]) {
                identical = false;
                break;
            }
        }
        reportTest("RGB Uniform Color Invariance (Scalar)", identical);
    }

    // Grayscale Uniform Invariance
    {
        const Image img = createUniformGrayscale(64, 64, 180);
        const Image filtered = engine.applyBilateralFilter(img, 5, 2.0f, 30.0f, ExecutionMode::SCALAR);

        bool identical = true;
        for (size_t i = 0; i < img.data.size(); ++i) {
            if (img.data[i] != filtered.data[i]) {
                identical = false;
                break;
            }
        }
        reportTest("Grayscale Uniform Invariance (Scalar)", identical);
    }

    // AVX2 Uniform Invariance if supported
    if (engine.hasAVX2()) {
        const Image img = createUniformColor(64, 64, 75, 150, 225);
        const Image filtered = engine.applyBilateralFilter(img, 5, 2.0f, 30.0f, ExecutionMode::AVX2);

        bool identical = true;
        for (size_t i = 0; i < img.data.size(); ++i) {
            if (img.data[i] != filtered.data[i]) {
                identical = false;
                break;
            }
        }
        reportTest("RGB Uniform Color Invariance (AVX2)", identical);
    }
}

void testStepEdgePreservation() {
    std::cout << "\n[Test Suite: Step Edge Preservation]\n";
    CPUEngine engine;

    const int w = 64;
    const int h = 64;
    const Image img = createStepEdge(w, h);

    // Apply bilateral filter with small range sigma (sigma_r = 5.0f, sigma_s = 3.0f, kernel_size = 5)
    const Image bilateral = engine.applyBilateralFilter(img, 5, 3.0f, 5.0f, ExecutionMode::SCALAR);

    // Apply Gaussian blur with same spatial sigma
    const Image gaussian = engine.applyGaussianBlur(img, 5, 3.0f, ExecutionMode::SCALAR);

    const int mid_x = w / 2;
    const int check_y = h / 2;

    const size_t left_idx = (static_cast<size_t>(check_y) * w + (mid_x - 1)) * 3;
    const size_t right_idx = (static_cast<size_t>(check_y) * w + mid_x) * 3;

    const uint8_t bi_left = bilateral.data[left_idx];
    const uint8_t bi_right = bilateral.data[right_idx];
    const uint8_t g_left = gaussian.data[left_idx];
    const uint8_t g_right = gaussian.data[right_idx];

    // Bilateral should preserve sharp contrast across the boundary (bi_left ~ 0, bi_right ~ 255)
    // Gaussian will blur heavily across the boundary (g_left and g_right move towards ~128)
    const int bi_contrast = std::abs(static_cast<int>(bi_right) - static_cast<int>(bi_left));
    const int g_contrast = std::abs(static_cast<int>(g_right) - static_cast<int>(g_left));

    reportTest("Bilateral preserves sharp edge (bi_contrast > 240)", bi_contrast >= 240);
    reportTest("Bilateral contrast significantly higher than Gaussian blur", bi_contrast > g_contrast);
    reportTest("Gaussian blur smoothed edge (g_contrast < 180)", g_contrast < 180);
}

void testNoiseSmoothing() {
    std::cout << "\n[Test Suite: Flat Region Noise Smoothing]\n";
    CPUEngine engine;

    const int w = 64;
    const int h = 64;
    const uint8_t base_val = 128;
    const Image noisy = createNoisyFlat(w, h, base_val, 8); // +/- 8 noise

    // Bilateral filter with sigma_r = 30.0f (larger than noise range 8)
    const Image filtered = engine.applyBilateralFilter(noisy, 5, 2.0f, 30.0f, ExecutionMode::SCALAR);

    // Compute variance of input noisy image vs filtered image
    double noisy_var = 0.0;
    double filtered_var = 0.0;
    const size_t n = noisy.totalPixels() * 3;

    for (size_t i = 0; i < n; ++i) {
        const double d_noisy = static_cast<double>(noisy.data[i]) - base_val;
        const double d_filt = static_cast<double>(filtered.data[i]) - base_val;
        noisy_var += d_noisy * d_noisy;
        filtered_var += d_filt * d_filt;
    }
    noisy_var /= n;
    filtered_var /= n;

    reportTest("Bilateral filter reduces variance on flat noisy region", filtered_var < (noisy_var * 0.5));
}

void testNarrowAndNonAlignedDimensions() {
    std::cout << "\n[Test Suite: Narrow & Non-Aligned Dimensions / SIMD Parity]\n";
    CPUEngine engine;

    const std::vector<std::pair<int, int>> test_sizes = {
        { 3, 3 },
        { 5, 5 },
        { 8, 8 },
        { 9, 9 },
        { 17, 17 },
        { 257, 259 },
        { 33, 19 }
    };

    for (const auto& size : test_sizes) {
        const int w = size.first;
        const int h = size.second;
        const std::string dim_str = std::to_string(w) + "x" + std::to_string(h);

        // 1. RGB Test
        {
            const Image input = createRandomRGB(w, h, 100 + w);
            const Image out_scalar = engine.applyBilateralFilter(input, 5, 2.0f, 30.0f, ExecutionMode::SCALAR);

            reportTest("RGB Narrow/Non-Aligned execution without faults (" + dim_str + ")", out_scalar.data.size() == static_cast<size_t>(w) * h * 3);

            if (engine.hasAVX2()) {
                const Image out_avx2 = engine.applyBilateralFilter(input, 5, 2.0f, 30.0f, ExecutionMode::AVX2);

                int max_diff = 0;
                for (size_t i = 0; i < out_scalar.data.size(); ++i) {
                    const int diff = std::abs(static_cast<int>(out_scalar.data[i]) - static_cast<int>(out_avx2.data[i]));
                    if (diff > max_diff) max_diff = diff;
                }
                reportTest("RGB Scalar vs AVX2 Parity (max diff <= 1) (" + dim_str + ")", max_diff <= 1);
            }
        }

        // 2. Grayscale Test
        {
            const Image input_gray = createRandomGray(w, h, 200 + w);
            const Image out_gray_scalar = engine.applyBilateralFilter(input_gray, 5, 2.0f, 30.0f, ExecutionMode::SCALAR);

            reportTest("Grayscale Narrow/Non-Aligned execution without faults (" + dim_str + ")", out_gray_scalar.data.size() == static_cast<size_t>(w) * h);

            if (engine.hasAVX2()) {
                const Image out_gray_avx2 = engine.applyBilateralFilter(input_gray, 5, 2.0f, 30.0f, ExecutionMode::AVX2);

                int max_diff = 0;
                for (size_t i = 0; i < out_gray_scalar.data.size(); ++i) {
                    const int diff = std::abs(static_cast<int>(out_gray_scalar.data[i]) - static_cast<int>(out_gray_avx2.data[i]));
                    if (diff > max_diff) max_diff = diff;
                }
                reportTest("Grayscale Scalar vs AVX2 Parity (max diff <= 1) (" + dim_str + ")", max_diff <= 1);
            }
        }
    }
}

void testInvalidParameterHandling() {
    std::cout << "\n[Test Suite: Invalid Parameter Handling]\n";
    CPUEngine engine;
    const Image valid_img = createUniformColor(16, 16, 100, 100, 100);

    // Even kernel size
    try {
        engine.applyBilateralFilter(valid_img, 4, 2.0f, 30.0f);
        reportTest("Reject even kernel_size (4)", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject even kernel_size (4)", true);
    }

    // Zero / negative kernel size
    try {
        engine.applyBilateralFilter(valid_img, 0, 2.0f, 30.0f);
        reportTest("Reject kernel_size <= 0", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject kernel_size <= 0", true);
    }

    // Non-positive spatial sigma
    try {
        engine.applyBilateralFilter(valid_img, 5, 0.0f, 30.0f);
        reportTest("Reject sigma_spatial <= 0.0", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject sigma_spatial <= 0.0", true);
    }

    // Non-positive range sigma
    try {
        engine.applyBilateralFilter(valid_img, 5, 2.0f, -1.0f);
        reportTest("Reject sigma_range <= 0.0", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject sigma_range <= 0.0", true);
    }

    // Null pointer in C-API
    {
        std::vector<uint8_t> buf(16 * 16 * 3, 0);
        const int rc1 = pf_cpu_bilateral_filter(16, 16, 3, nullptr, buf.data(), 5, 2.0f, 30.0f, 0);
        const int rc2 = pf_cpu_bilateral_filter(16, 16, 3, buf.data(), nullptr, 5, 2.0f, 30.0f, 0);
        reportTest("C-API null input pointer returns -1", rc1 == -1);
        reportTest("C-API null output pointer returns -1", rc2 == -1);
    }

    // Invalid dimension in C-API
    {
        std::vector<uint8_t> buf(16 * 16 * 3, 0);
        const int rc = pf_cpu_bilateral_filter(-1, 16, 3, buf.data(), buf.data(), 5, 2.0f, 30.0f, 0);
        reportTest("C-API negative dimension returns -1", rc == -1);
    }

    // Invalid channels in C-API
    {
        std::vector<uint8_t> buf(16 * 16 * 4, 0);
        const int rc = pf_cpu_bilateral_filter(16, 16, 4, buf.data(), buf.data(), 5, 2.0f, 30.0f, 0);
        reportTest("C-API invalid channel count (4) returns -1", rc == -1);
    }
}

// ── Main Entry ──────────────────────────────────────────────────────────────

int main() {
    std::cout << "=================================================================\n";
    std::cout << "  PixelForge CPU Engine: Bilateral Filtering Verification Suite  \n";
    std::cout << "=================================================================\n";

    testUniformInvariance();
    testStepEdgePreservation();
    testNoiseSmoothing();
    testNarrowAndNonAlignedDimensions();
    testInvalidParameterHandling();

    std::cout << "\n=================================================================\n";
    std::cout << "  Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "=================================================================\n";

    return (g_failed == 0) ? 0 : 1;
}
