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

Image createUniformColor(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    Image img(w, h, 3);
    for (size_t i = 0; i < img.totalPixels(); ++i) {
        img.data[i * 3 + 0] = r;
        img.data[i * 3 + 1] = g;
        img.data[i * 3 + 2] = b;
    }
    return img;
}

Image createImpulseImage(int w, int h) {
    Image img(w, h, 3);
    const int cx = w / 2;
    const int cy = h / 2;
    const size_t center_idx = (static_cast<size_t>(cy) * w + cx) * 3;
    img.data[center_idx + 0] = 255;
    img.data[center_idx + 1] = 255;
    img.data[center_idx + 2] = 255;
    return img;
}

Image createHorizontalGradient(int w, int h) {
    Image img(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            const uint8_t v = static_cast<uint8_t>((x * 255) / (w > 1 ? w - 1 : 1));
            img.data[idx + 0] = v;
            img.data[idx + 1] = v;
            img.data[idx + 2] = v;
        }
    }
    return img;
}

Image createVerticalGradient(int w, int h) {
    Image img(w, h, 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t v = static_cast<uint8_t>((y * 255) / (h > 1 ? h - 1 : 1));
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            img.data[idx + 0] = v;
            img.data[idx + 1] = v;
            img.data[idx + 2] = v;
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
    std::cout << "=========================================================\n";
    std::cout << "PixelForge CPU Engine - Convolution Correctness Tests\n";
    std::cout << "=========================================================\n\n";

    CPUEngine engine;
    std::cout << engine.getCapabilitiesDescription() << "\n\n";

    // ── 1. Mathematical Kernel Validation ───────────────────────────────────
    std::cout << "1. Testing Gaussian kernel generation & normalization:\n";
    {
        for (int k_size : { 3, 5, 7, 11 }) {
            const auto kernel = generateGaussianKernel1D(k_size, 1.5f);
            float sum = 0.0f;
            for (float w : kernel) sum += w;

            reportTest("Gaussian kernel (size=" + std::to_string(k_size) + ") weights sum to 1.0 (actual: " +
                       std::to_string(sum) + ")", std::abs(sum - 1.0f) < 1e-6f);

            // Verify symmetry: G(-x) == G(x)
            bool symmetric = true;
            for (int i = 0; i < k_size / 2; ++i) {
                if (std::abs(kernel[i] - kernel[k_size - 1 - i]) > 1e-6f) {
                    symmetric = false;
                }
            }
            reportTest("Gaussian kernel (size=" + std::to_string(k_size) + ") is perfectly symmetric", symmetric);
        }
    }

    // ── 2. Dimension and Channel Preservation ────────────────────────────────
    std::cout << "\n2. Testing dimensions & channel preservation:\n";
    {
        Image input = createUniformColor(64, 48, 100, 150, 200);

        Image blurred = engine.applyGaussianBlur(input, 5, 1.5f, ExecutionMode::SCALAR);
        reportTest("Gaussian blur output width matches input (64)", blurred.width == 64);
        reportTest("Gaussian blur output height matches input (48)", blurred.height == 48);
        reportTest("Gaussian blur channel count is preserved (3)", blurred.channels == 3);
        reportTest("Gaussian blur buffer size matches (64*48*3)", blurred.data.size() == 64 * 48 * 3);

        Image sharpened = engine.applySharpen(input, ExecutionMode::SCALAR);
        reportTest("Sharpen output width matches input (64)", sharpened.width == 64);
        reportTest("Sharpen output height matches input (48)", sharpened.height == 48);
        reportTest("Sharpen channel count is preserved (3)", sharpened.channels == 3);
        reportTest("Sharpen buffer size matches (64*48*3)", sharpened.data.size() == 64 * 48 * 3);

        // Verify input buffer unmodified
        reportTest("Original input remains unmodified", input.data[0] == 100 && input.data[1] == 150 && input.data[2] == 200);
    }

    // ── 3. Conservation of Uniform Color Images ──────────────────────────────
    std::cout << "\n3. Testing uniform image preservation (energy conservation):\n";
    {
        Image uniform = createUniformColor(64, 64, 120, 150, 180);

        // Gaussian blur on uniform image must stay uniform (weights sum to 1.0 with clamp boundary)
        Image blurredScalar = gaussianBlurScalar(uniform, 5, 1.5f);
        Image blurredAVX2   = gaussianBlurAVX2(uniform, 5, 1.5f);

        int maxDiffBlurScalar = computeMaxDifference(uniform, blurredScalar);
        int maxDiffBlurAVX2   = computeMaxDifference(uniform, blurredAVX2);

        reportTest("Uniform image blurred (Scalar): max diff == 0", maxDiffBlurScalar == 0);
        reportTest("Uniform image blurred (AVX2): max diff == 0", maxDiffBlurAVX2 == 0);

        // Sharpen on uniform image must stay uniform (5 - 1 - 1 - 1 - 1 = 1.0)
        Image sharpScalar = sharpenScalar(uniform);
        Image sharpAVX2   = sharpenAVX2(uniform);

        int maxDiffSharpScalar = computeMaxDifference(uniform, sharpScalar);
        int maxDiffSharpAVX2   = computeMaxDifference(uniform, sharpAVX2);

        reportTest("Uniform image sharpened (Scalar): max diff == 0", maxDiffSharpScalar == 0);
        reportTest("Uniform image sharpened (AVX2): max diff == 0", maxDiffSharpAVX2 == 0);
    }

    // ── 4. Impulse Response Symmetry ─────────────────────────────────────────
    std::cout << "\n4. Testing impulse response symmetry:\n";
    {
        const int size = 33;
        Image impulse = createImpulseImage(size, size);
        Image blurred = gaussianBlurScalar(impulse, 7, 2.0f);

        const int cx = size / 2;
        const int cy = size / 2;

        bool symmetric = true;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                const uint8_t p1 = blurred.data[(static_cast<size_t>(cy + dy) * size + (cx + dx)) * 3];
                const uint8_t p2 = blurred.data[(static_cast<size_t>(cy - dy) * size + (cx - dx)) * 3];
                const uint8_t p3 = blurred.data[(static_cast<size_t>(cy + dx) * size + (cx + dy)) * 3];
                if (p1 != p2 || p1 != p3) {
                    symmetric = false;
                }
            }
        }
        reportTest("Gaussian 2D impulse response exhibits exact 4-quadrant radial symmetry", symmetric);
    }

    // ── 5. Multi-Variant Equivalence (Scalar vs AVX2) on 257x259 ─────────────
    std::cout << "\n5. Testing multi-variant equivalence (Scalar vs AVX2) on non-aligned 257x259:\n";
    {
        const int w = 257;
        const int h = 259;
        Image testImgs[] = {
            createHorizontalGradient(w, h),
            createVerticalGradient(w, h),
            createCheckerboard(w, h, 13),
            createRandomImage(w, h, 1337)
        };
        const std::string imgNames[] = {
            "Horizontal Gradient",
            "Vertical Gradient",
            "Checkerboard",
            "Random RGB"
        };

        // Gaussian Blur Equivalence across multiple kernel sizes
        for (size_t idx = 0; idx < 4; ++idx) {
            for (int k_size : { 3, 5, 7, 11 }) {
                Image ref = gaussianBlurScalar(testImgs[idx], k_size, 1.5f);
                Image avx = gaussianBlurAVX2(testImgs[idx], k_size, 1.5f);

                const int maxDiff = computeMaxDifference(ref, avx);
                const std::string label = imgNames[idx] + " [Gaussian " + std::to_string(k_size) + "x" + std::to_string(k_size) + "]";
                reportTest(label + " Scalar == AVX2 (max diff: " + std::to_string(maxDiff) + " <= 1)", maxDiff <= 1);
            }
        }

        // Sharpening Equivalence
        for (size_t idx = 0; idx < 4; ++idx) {
            Image ref = sharpenScalar(testImgs[idx]);
            Image avx = sharpenAVX2(testImgs[idx]);

            const int maxDiff = computeMaxDifference(ref, avx);
            const std::string label = imgNames[idx] + " [Sharpen 3x3]";
            reportTest(label + " Scalar == AVX2 (max diff: " + std::to_string(maxDiff) + " <= 1)", maxDiff <= 1);
        }
    }

    // ── 6. OpenMP Availability & Fallback ────────────────────────────────────
    std::cout << "\n6. Testing OpenMP fallback and availability:\n";
    {
        Image input = createRandomImage(64, 64, 77);
        if (isOpenMPSupported()) {
            reportTest("OpenMP reports enabled", true);
            Image ref = gaussianBlurScalar(input, 5, 1.5f);
            Image ompOut = gaussianBlurOpenMP(input, 5, 1.5f);
            reportTest("OpenMP == Scalar equivalence", computeMaxDifference(ref, ompOut) == 0);
        } else {
            std::cout << "  [INFO] OpenMP disabled in binary; testing scalar fallback path.\n";
            Image ref = gaussianBlurScalar(input, 5, 1.5f);
            Image fallback = gaussianBlurOpenMP(input, 5, 1.5f);
            reportTest("Scalar fallback works when OpenMP is unavailable",
                       computeMaxDifference(ref, fallback) == 0);

            Image refSh = sharpenScalar(input);
            Image fallbackSh = sharpenOpenMP(input);
            reportTest("Sharpen scalar fallback works when OpenMP is unavailable",
                       computeMaxDifference(refSh, fallbackSh) == 0);
        }
    }

    // ── 7. Narrow & Non-Multiple-of-8 Widths for SIMD Boundary Safety ───────
    std::cout << "\n7. Testing narrow and non-multiple-of-8 widths (Exact Allocation & AVX2 Parity):\n";
    {
        const std::vector<int> narrowWidths = { 3, 5, 8, 9, 17 };
        const int testHeight = 5;

        for (int w : narrowWidths) {
            // Allocate exact-sized buffers on the heap
            const size_t totalBytes = static_cast<size_t>(w) * testHeight * 3;
            std::vector<uint8_t> src(totalBytes);
            std::vector<uint8_t> dstScalar(totalBytes, 0);
            std::vector<uint8_t> dstAVX(totalBytes, 0);

            // Populate with deterministic gradient/pattern
            for (size_t i = 0; i < totalBytes; ++i) {
                src[i] = static_cast<uint8_t>((i * 37 + 13) % 256);
            }

            // Execute raw kernels directly on exact-sized heap buffers
            sharpenScalarKernel(src.data(), dstScalar.data(), w, testHeight);
            sharpenAVX2Kernel(src.data(), dstAVX.data(), w, testHeight);

            // Verify exact parity between scalar and AVX2 on narrow widths
            int maxDiff = 0;
            for (size_t i = 0; i < totalBytes; ++i) {
                const int diff = std::abs(static_cast<int>(dstScalar[i]) - static_cast<int>(dstAVX[i]));
                if (diff > maxDiff) maxDiff = diff;
            }

            const std::string label = "Narrow width " + std::to_string(w) + "x" + std::to_string(testHeight) +
                                      " exact heap buffer parity";
            reportTest(label + " (max diff: " + std::to_string(maxDiff) + ")", maxDiff == 0);

            // Also test via Image object API
            Image img(w, testHeight, 3, src);
            Image imgScalar = sharpenScalar(img);
            Image imgAVX = sharpenAVX2(img);
            reportTest("Image API " + std::to_string(w) + "x" + std::to_string(testHeight) + " scalar == AVX2",
                       computeMaxDifference(imgScalar, imgAVX) == 0);
        }
    }

    // ── 8. Input Validation & Error Handling ─────────────────────────────────
    std::cout << "\n8. Testing invalid parameters and boundary error handling:\n";
    {
        Image validImg = createUniformColor(10, 10, 100, 100, 100);

        // Even kernel size
        bool caughtEvenK = false;
        try {
            gaussianBlurScalar(validImg, 4, 1.5f);
        } catch (const std::invalid_argument&) {
            caughtEvenK = true;
        }
        reportTest("Reject even kernel size (4) with std::invalid_argument", caughtEvenK);

        // Non-positive kernel size
        bool caughtZeroK = false;
        try {
            gaussianBlurScalar(validImg, 0, 1.5f);
        } catch (const std::invalid_argument&) {
            caughtZeroK = true;
        }
        reportTest("Reject non-positive kernel size (0) with std::invalid_argument", caughtZeroK);

        // Non-positive sigma
        bool caughtZeroSigma = false;
        try {
            gaussianBlurScalar(validImg, 5, 0.0f);
        } catch (const std::invalid_argument&) {
            caughtZeroSigma = true;
        }
        reportTest("Reject zero sigma (0.0) with std::invalid_argument", caughtZeroSigma);

        // Negative sigma
        bool caughtNegSigma = false;
        try {
            gaussianBlurScalar(validImg, 5, -1.0f);
        } catch (const std::invalid_argument&) {
            caughtNegSigma = true;
        }
        reportTest("Reject negative sigma (-1.0) with std::invalid_argument", caughtNegSigma);

        // Negative image dimension
        bool caughtNegW = false;
        try {
            Image img(-10, 50, 3);
        } catch (const std::invalid_argument&) {
            caughtNegW = true;
        }
        reportTest("Reject negative image dimensions with std::invalid_argument", caughtNegW);
    }

    std::cout << "\n=========================================================\n";
    std::cout << "Test Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "=========================================================\n";

    return (g_failed == 0) ? 0 : 1;
}

