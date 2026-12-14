#include "cpu_engine.h"

#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>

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

Image createSolidColor(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    Image img(w, h, 3);
    for (size_t i = 0; i < img.totalPixels(); ++i) {
        img.data[i * 3 + 0] = r;
        img.data[i * 3 + 1] = g;
        img.data[i * 3 + 2] = b;
    }
    return img;
}

Image createGradient(int w, int h) {
    Image img(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            img.data[idx + 0] = static_cast<uint8_t>((x * 255) / (w > 1 ? w - 1 : 1));
            img.data[idx + 1] = static_cast<uint8_t>((y * 255) / (h > 1 ? h - 1 : 1));
            img.data[idx + 2] = static_cast<uint8_t>(((x + y) * 255) / (w + h > 2 ? w + h - 2 : 1));
        }
    }
    return img;
}

Image createCheckerboard(int w, int h, int blockSize = 16) {
    Image img(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool white = ((x / blockSize) + (y / blockSize)) % 2 == 0;
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            const uint8_t val = white ? 255 : 0;
            img.data[idx + 0] = val;
            img.data[idx + 1] = val;
            img.data[idx + 2] = val;
        }
    }
    return img;
}

Image createRandomImage(int w, int h, unsigned int seed = 42) {
    Image img(w, h, 3);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t i = 0; i < img.data.size(); ++i) {
        img.data[i] = static_cast<uint8_t>(dist(rng));
    }
    return img;
}

bool compareImagesWithinTolerance(const Image& a, const Image& b, int max_diff = 1) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels) {
        return false;
    }
    if (a.data.size() != b.data.size()) {
        return false;
    }
    for (size_t i = 0; i < a.data.size(); ++i) {
        const int diff = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
        if (diff > max_diff) {
            return false;
        }
    }
    return true;
}

int computeMaxDifference(const Image& a, const Image& b) {
    int max_diff = 0;
    const size_t n = std::min(a.data.size(), b.data.size());
    for (size_t i = 0; i < n; ++i) {
        const int diff = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}

} // namespace

int main() {
    std::cout << "==========================================================\n";
    std::cout << "PixelForge CPU Engine - Gamma Correction Correctness Tests\n";
    std::cout << "==========================================================\n\n";

    CPUEngine engine;
    std::cout << engine.getCapabilitiesDescription() << "\n\n";

    const std::vector<float> testGammas = { 0.5f, 1.0f, 1.5f, 2.0f, 2.2f };

    // ── 1. Dimension, Channel, and Type Preservation ────────────────────────
    std::cout << "1. Testing dimensions & channel preservation:\n";
    {
        Image input = createSolidColor(64, 48, 100, 150, 200);
        Image output = engine.applyGammaCorrection(input, 2.2f, ExecutionMode::SCALAR);
        reportTest("Output width equals input width (64)", output.width == 64);
        reportTest("Output height equals input height (48)", output.height == 48);
        reportTest("Output channel count is preserved (3)", output.channels == 3);
        reportTest("Output data size matches width * height * 3 (9216)", output.data.size() == 64 * 48 * 3);
        reportTest("Original input buffer remains unmodified", input.data[0] == 100 && input.data[1] == 150 && input.data[2] == 200);
    }

    // ── 2. Boundary Values (Black, White, Identity Gamma) ────────────────────
    std::cout << "\n2. Testing boundary values and identity transformations:\n";
    {
        // Identity: Gamma = 1.0 must reproduce exact original image
        Image gradient = createGradient(128, 128);
        Image idScalar = gammaCorrectionScalar(gradient, 1.0f);
        Image idAVX2   = gammaCorrectionAVX2(gradient, 1.0f);
        reportTest("Gamma = 1.0 (Scalar) reproduces exact original image (bit-identical)",
                   compareImagesWithinTolerance(gradient, idScalar, 0));
        reportTest("Gamma = 1.0 (AVX2) reproduces exact original image (bit-identical)",
                   compareImagesWithinTolerance(gradient, idAVX2, 0));

        // Black (0) must remain black (0) for all gamma values
        Image black = createSolidColor(16, 16, 0, 0, 0);
        bool blackRemainsBlack = true;
        for (float g : testGammas) {
            Image outScalar = gammaCorrectionScalar(black, g);
            Image outAVX2   = gammaCorrectionAVX2(black, g);
            for (uint8_t val : outScalar.data) {
                if (val != 0) blackRemainsBlack = false;
            }
            for (uint8_t val : outAVX2.data) {
                if (val != 0) blackRemainsBlack = false;
            }
        }
        reportTest("Black pixels (0) remain black (0) across all tested gamma values", blackRemainsBlack);

        // White (255) must remain white (255) for all gamma values
        Image white = createSolidColor(16, 16, 255, 255, 255);
        bool whiteRemainsWhite = true;
        for (float g : testGammas) {
            Image outScalar = gammaCorrectionScalar(white, g);
            Image outAVX2   = gammaCorrectionAVX2(white, g);
            for (uint8_t val : outScalar.data) {
                if (val != 255) whiteRemainsWhite = false;
            }
            for (uint8_t val : outAVX2.data) {
                if (val != 255) whiteRemainsWhite = false;
            }
        }
        reportTest("White pixels (255) remain white (255) across all tested gamma values", whiteRemainsWhite);
    }

    // ── 3. Expected Analytical Values ────────────────────────────────────────
    std::cout << "\n3. Testing expected analytical values for standard inputs:\n";
    {
        // Uniform Gray (128):
        // Gamma 0.5: round(255 * (128/255)^0.5) = 181
        // Gamma 2.0: round(255 * (128/255)^2.0) = 64
        // Gamma 2.2: round(255 * (128/255)^2.2) = 56
        Image gray128 = createSolidColor(10, 10, 128, 128, 128);

        Image outG05 = gammaCorrectionScalar(gray128, 0.5f);
        reportTest("Uniform Gray (128) with gamma=0.5 -> expected 181", outG05.data[0] == 181);

        Image outG20 = gammaCorrectionScalar(gray128, 2.0f);
        reportTest("Uniform Gray (128) with gamma=2.0 -> expected 64", outG20.data[0] == 64);

        Image outG22 = gammaCorrectionScalar(gray128, 2.2f);
        reportTest("Uniform Gray (128) with gamma=2.2 -> expected 56", outG22.data[0] == 56);

        // Primary RGB Colors (pure Red, Green, Blue)
        Image pureRed = createSolidColor(10, 10, 255, 0, 0);
        Image redOut = gammaCorrectionScalar(pureRed, 2.2f);
        reportTest("Primary Red (255, 0, 0) with gamma=2.2 -> expected (255, 0, 0)",
                   redOut.data[0] == 255 && redOut.data[1] == 0 && redOut.data[2] == 0);
    }

    // ── 4. Multi-Variant Equivalence Across Gamma Values & Resolutions ───────
    std::cout << "\n4. Testing multi-variant equivalence (Scalar vs AVX2) with tolerance <= 1:\n";
    {
        // Non-vector-aligned resolution (257 x 259) as requested
        const int w = 257;
        const int h = 259;
        Image testImgs[] = {
            createGradient(w, h),
            createCheckerboard(w, h, 13),
            createRandomImage(w, h, 1337)
        };
        const std::string imgNames[] = { "Gradient", "Checkerboard", "Random RGB" };

        for (size_t idx = 0; idx < 3; ++idx) {
            for (float g : testGammas) {
                Image ref = gammaCorrectionScalar(testImgs[idx], g);
                Image avx = gammaCorrectionAVX2(testImgs[idx], g);

                const int maxDiff = computeMaxDifference(ref, avx);
                const std::string label = imgNames[idx] + " [257x259, gamma=" + std::to_string(g).substr(0, 3) + "]";

                reportTest(label + " Scalar == AVX2 (max diff: " + std::to_string(maxDiff) + " <= 1)", maxDiff <= 1);
            }
        }
    }

    // ── 5. OpenMP Availability & Behavior ────────────────────────────────────
    std::cout << "\n5. Testing OpenMP availability and fallback path:\n";
    {
        if (isOpenMPSupported()) {
            reportTest("OpenMP reports enabled", true);
            Image input = createRandomImage(64, 64, 99);
            Image ref = gammaCorrectionScalar(input, 1.5f);
            Image ompOut = gammaCorrectionOpenMP(input, 1.5f);
            reportTest("OpenMP == Scalar equivalence", compareImagesWithinTolerance(ref, ompOut, 0));
        } else {
            std::cout << "  [INFO] OpenMP disabled in binary; testing scalar fallback path.\n";
            Image input = createRandomImage(64, 64, 99);
            Image ref = gammaCorrectionScalar(input, 1.5f);
            Image fallback = gammaCorrectionOpenMP(input, 1.5f);
            reportTest("Scalar fallback works when OpenMP is unavailable",
                       compareImagesWithinTolerance(ref, fallback, 0));
        }
    }

    // ── 6. Robust Error & Boundary Protections ────────────────────────────────
    std::cout << "\n6. Testing invalid parameter and buffer rejection:\n";
    {
        Image validImg = createSolidColor(10, 10, 100, 100, 100);

        // Gamma = 0.0
        bool caughtZeroGamma = false;
        try {
            gammaCorrectionScalar(validImg, 0.0f);
        } catch (const std::invalid_argument&) {
            caughtZeroGamma = true;
        }
        reportTest("Reject gamma = 0.0 with std::invalid_argument", caughtZeroGamma);

        // Negative gamma
        bool caughtNegGamma = false;
        try {
            gammaCorrectionScalar(validImg, -1.5f);
        } catch (const std::invalid_argument&) {
            caughtNegGamma = true;
        }
        reportTest("Reject negative gamma (-1.5) with std::invalid_argument", caughtNegGamma);

        // NaN gamma
        bool caughtNaNGamma = false;
        try {
            gammaCorrectionScalar(validImg, std::numeric_limits<float>::quiet_NaN());
        } catch (const std::invalid_argument&) {
            caughtNaNGamma = true;
        }
        reportTest("Reject NaN gamma with std::invalid_argument", caughtNaNGamma);

        // Negative width
        bool caughtNegW = false;
        try {
            Image img(-5, 100, 3);
        } catch (const std::invalid_argument&) {
            caughtNegW = true;
        }
        reportTest("Reject negative width with std::invalid_argument", caughtNegW);

        // Zero height
        bool caughtZeroH = false;
        try {
            Image img(100, 0, 3);
        } catch (const std::invalid_argument&) {
            caughtZeroH = true;
        }
        reportTest("Reject zero height with std::invalid_argument", caughtZeroH);

        // Corrupted / truncated buffer
        bool caughtBufferMismatch = false;
        try {
            std::vector<uint8_t> corrupted(10 * 10 * 3 - 3, 0);
            Image img(10, 10, 3, std::move(corrupted));
        } catch (const std::invalid_argument&) {
            caughtBufferMismatch = true;
        }
        reportTest("Reject truncated / undersized pixel buffer", caughtBufferMismatch);
    }

    std::cout << "\n==========================================================\n";
    std::cout << "Test Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "==========================================================\n";

    return (g_failed == 0) ? 0 : 1;
}

