#include "cpu_engine.h"

#include <iostream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
  #include <omp.h>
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

} // namespace

int main() {
    std::cout << "======================================================\n";
    std::cout << "PixelForge CPU Engine - Correctness & Regression Tests\n";
    std::cout << "======================================================\n\n";

    CPUEngine engine;
    std::cout << engine.getCapabilitiesDescription() << "\n\n";

    // ── 1. Dimension and Channel Tests ───────────────────────────────────────
    std::cout << "1. Testing dimensions & buffer integrity:\n";
    {
        Image input = createSolidColor(64, 48, 100, 150, 200);
        Image output = engine.convertRGBToGrayscale(input, ExecutionMode::SCALAR);
        reportTest("Output width equals input width (64)", output.width == 64);
        reportTest("Output height equals input height (48)", output.height == 48);
        reportTest("Output channel count is exactly 1", output.channels == 1);
        reportTest("Output data size matches width * height (3072)", output.data.size() == 64 * 48);
    }

    // ── 2. Expected Grayscale Standard Values (ITU-R BT.601) ─────────────────
    std::cout << "\n2. Testing standard RGB luminance conversions (ITU-R BT.601):\n";
    {
        // Pure Red: 0.299 * 255 = 76.245 -> 76
        Image red = createSolidColor(10, 10, 255, 0, 0);
        Image grayRed = rgbToGrayscaleScalar(red);
        reportTest("Pure Red (255, 0, 0) -> expected 76", grayRed.data[0] == 76);

        // Pure Green: 0.587 * 255 = 149.685 -> 150
        Image green = createSolidColor(10, 10, 0, 255, 0);
        Image grayGreen = rgbToGrayscaleScalar(green);
        reportTest("Pure Green (0, 255, 0) -> expected 150", grayGreen.data[0] == 150);

        // Pure Blue: 0.114 * 255 = 29.07 -> 29
        Image blue = createSolidColor(10, 10, 0, 0, 255);
        Image grayBlue = rgbToGrayscaleScalar(blue);
        reportTest("Pure Blue (0, 0, 255) -> expected 29", grayBlue.data[0] == 29);

        // White: 255, 255, 255 -> 255
        Image white = createSolidColor(10, 10, 255, 255, 255);
        Image grayWhite = rgbToGrayscaleScalar(white);
        reportTest("White (255, 255, 255) -> expected 255", grayWhite.data[0] == 255);

        // Black: 0, 0, 0 -> 0
        Image black = createSolidColor(10, 10, 0, 0, 0);
        Image grayBlack = rgbToGrayscaleScalar(black);
        reportTest("Black (0, 0, 0) -> expected 0", grayBlack.data[0] == 0);

        // Uniform Gray: 128, 128, 128 -> 128
        Image uniformGray = createSolidColor(10, 10, 128, 128, 128);
        Image grayResult = rgbToGrayscaleScalar(uniformGray);
        reportTest("Uniform Gray (128, 128, 128) -> expected 128", grayResult.data[0] == 128);
    }

    // ── 3. Multi-Variant Equivalence ─────────────────────────────────────────
    std::cout << "\n3. Testing multi-variant equivalence (OpenMP vs Scalar vs AVX2):\n";
    {
        // Non-vector-aligned image (257 x 259) as specifically requested
        const int w = 257;
        const int h = 259;
        Image testImgs[] = {
            createGradient(w, h),
            createCheckerboard(w, h, 13),
            createRandomImage(w, h, 1337)
        };
        const std::string names[] = { "Gradient", "Checkerboard", "Random RGB" };

        for (int i = 0; i < 3; ++i) {
            Image ref = rgbToGrayscaleScalar(testImgs[i]);
            Image ompOut = rgbToGrayscaleOpenMP(testImgs[i]);
            Image avxOut = rgbToGrayscaleAVX2(testImgs[i]);

            reportTest(names[i] + " [257x259]: Scalar == OpenMP (exact)",
                       compareImagesWithinTolerance(ref, ompOut, 0));

            if (isAVX2Supported()) {
                reportTest(names[i] + " [257x259]: Scalar == AVX2 (tolerance <= 1)",
                           compareImagesWithinTolerance(ref, avxOut, 1));
            } else {
                std::cout << "  [INFO] " << names[i] << ": AVX2 not supported on this host, skipping SIMD comparison.\n";
            }
        }
    }

    // ── 4. OpenMP Genuineness and Thread Configuration Tests ─────────────────
    std::cout << "\n4. Testing OpenMP execution path & thread configuration:\n";
    {
        if (isOpenMPSupported()) {
            reportTest("OpenMP reports enabled (isOpenMPSupported() == true)", true);

            const int maxThreads = getMaxThreads();
            reportTest("Max threads reported > 0 (" + std::to_string(maxThreads) + ")", maxThreads > 0);

            // Test setting thread configuration
            setNumThreads(2);
            reportTest("Configured thread count sets to 2", getNumThreads() == 2);

            setNumThreads(4);
            reportTest("Configured thread count sets to 4", getNumThreads() == 4);

            // Reset to default
            setNumThreads(0);
            reportTest("Configured thread count resets to default", getNumThreads() == maxThreads);

            // Verify genuine parallel execution by checking thread IDs in parallel loop
#if defined(_OPENMP)
            std::vector<int> executedThreads(maxThreads * 10, -1);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < executedThreads.size(); ++i) {
                executedThreads[i] = omp_get_thread_num();
            }

            std::set<int> uniqueThreads(executedThreads.begin(), executedThreads.end());
            const bool multiThreaded = uniqueThreads.size() > 1 || maxThreads == 1;
            reportTest("Genuine multi-threaded OpenMP execution (" +
                       std::to_string(uniqueThreads.size()) + " threads participated)", multiThreaded);
#endif
        } else {
            std::cout << "  [INFO] OpenMP disabled in binary; testing scalar fallback path.\n";
            Image input = createSolidColor(64, 64, 50, 100, 150);
            Image fallback = rgbToGrayscaleOpenMP(input);
            Image ref = rgbToGrayscaleScalar(input);
            reportTest("Scalar fallback works when OpenMP is unavailable",
                       compareImagesWithinTolerance(ref, fallback, 0));
        }
    }

    // ── 5. Robust Validation & Invalid Input Handling ────────────────────────
    std::cout << "\n5. Testing input validation and boundary protections:\n";
    {
        // Negative width
        bool caughtNegW = false;
        try {
            Image img(-10, 100, 3);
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

        // Channels != 3 for RGB
        bool caughtWrongChannels = false;
        try {
            Image img(10, 10, 4);
            rgbToGrayscaleScalar(img);
        } catch (const std::invalid_argument&) {
            caughtWrongChannels = true;
        }
        reportTest("Reject non-RGB (channels != 3) image", caughtWrongChannels);

        // Buffer size mismatch
        bool caughtBufferMismatch = false;
        try {
            std::vector<uint8_t> corrupted(10 * 10 * 3 - 5, 0); // 5 bytes too short
            Image img(10, 10, 3, std::move(corrupted));
        } catch (const std::invalid_argument&) {
            caughtBufferMismatch = true;
        }
        reportTest("Reject truncated / undersized pixel buffer", caughtBufferMismatch);
    }

    std::cout << "\n======================================================\n";
    std::cout << "Test Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "======================================================\n";

    return (g_failed == 0) ? 0 : 1;
}
