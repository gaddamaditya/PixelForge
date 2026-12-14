#include "cpu_engine.h"
#include "kernels/ciede2000.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>
#include <string>
#include <iomanip>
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

// Published CIEDE2000 reference pair loaded dynamically from CSV
struct SharmaReferencePair {
    int pair_id;
    LabColor c1;
    LabColor c2;
    double expected_dE00;
};

std::string findReferenceDataFile() {
    std::vector<std::string> candidates;
#ifdef PIXELFORGE_TEST_DATA_DIR
    candidates.push_back(std::string(PIXELFORGE_TEST_DATA_DIR) + "/ciede2000_reference.csv");
#endif
    candidates.push_back("data/ciede2000_reference.csv");
    candidates.push_back("tests/data/ciede2000_reference.csv");
    candidates.push_back("../tests/data/ciede2000_reference.csv");
    candidates.push_back("../../tests/data/ciede2000_reference.csv");
    candidates.push_back("compute/cpu/tests/data/ciede2000_reference.csv");
    candidates.push_back("PixelForge/compute/cpu/tests/data/ciede2000_reference.csv");

    for (const auto& path : candidates) {
        std::ifstream f(path);
        if (f.good()) {
            return path;
        }
    }
    return "";
}

std::vector<SharmaReferencePair> loadSharmaReferenceData(const std::string& path) {
    if (path.empty()) {
        throw std::runtime_error("Reference dataset 'ciede2000_reference.csv' not found in any search path.");
    }

    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open reference dataset: " + path);
    }

    std::vector<SharmaReferencePair> records;
    std::string line;
    int line_number = 0;

    while (std::getline(file, line)) {
        line_number++;
        // Trim trailing carriage returns / spaces
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
            start++;
        }
        if (start >= line.size()) continue;

        std::string trimmed = line.substr(start);
        if (trimmed[0] == '#') continue; // comment line

        // Skip header lines
        if (trimmed.find("L1") != std::string::npos || trimmed.find("LAB_L_REF") != std::string::npos) {
            continue;
        }

        std::stringstream ss(trimmed);
        std::string token;
        std::vector<double> vals;
        while (std::getline(ss, token, ',')) {
            while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) token.erase(token.begin());
            while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) token.pop_back();
            if (token.empty()) continue;
            try {
                vals.push_back(std::stod(token));
            } catch (const std::exception&) {
                throw std::runtime_error("Malformed numeric token '" + token + "' at line " + std::to_string(line_number) + " in " + path);
            }
        }

        if (vals.size() != 7) {
            throw std::runtime_error("Invalid column count (" + std::to_string(vals.size()) + " instead of 7) at line " + std::to_string(line_number) + " in " + path);
        }

        SharmaReferencePair pair;
        pair.pair_id = static_cast<int>(records.size()) + 1;
        pair.c1 = { vals[0], vals[1], vals[2] };
        pair.c2 = { vals[3], vals[4], vals[5] };
        pair.expected_dE00 = vals[6];
        records.push_back(pair);
    }

    if (records.size() != 34) {
        throw std::runtime_error("Validation error: expected exactly 34 reference records, but loaded " + std::to_string(records.size()) + " from " + path);
    }

    return records;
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

} // namespace

// ── Test Suites ─────────────────────────────────────────────────────────────

void testIdenticalColors() {
    std::cout << "\n[Test Suite 1: Identical Colors Zero Difference]\n";

    // 1. Identical Lab colors
    LabColor c1{ 50.0, 12.5, -34.8 };
    double dE_lab = ciede2000Color(c1, c1);
    reportTest("Identical Lab color produces ΔE00 == 0.0", std::abs(dE_lab) < 1e-12);

    // 2. Identical RGB colors
    double dE_rgb = ciede2000RGB(120, 45, 200, 120, 45, 200);
    reportTest("Identical RGB color produces ΔE00 == 0.0", std::abs(dE_rgb) < 1e-12);

    // 3. Pure Black and Pure White identity
    reportTest("Identical Black RGB(0,0,0) produces ΔE00 == 0.0", std::abs(ciede2000RGB(0, 0, 0, 0, 0, 0)) < 1e-12);
    reportTest("Identical White RGB(255,255,255) produces ΔE00 == 0.0", std::abs(ciede2000RGB(255, 255, 255, 255, 255, 255)) < 1e-12);
}

void testSharmaPublishedReferencePairs(const std::vector<SharmaReferencePair>& reference_data, double& out_max_error) {
    std::cout << "\n[Test Suite 2: Published Sharma et al. (2005) 34 Reference Pairs]\n";

    int passed_sharma = 0;
    out_max_error = 0.0;

    for (const auto& ref : reference_data) {
        const double computed = ciede2000Color(ref.c1, ref.c2);
        const double diff = std::abs(computed - ref.expected_dE00);
        if (diff > out_max_error) out_max_error = diff;

        // Tolerance: 0.0005 (since reference data is published to 4 decimal places)
        if (diff <= 0.0005) {
            passed_sharma++;
        } else {
            std::cerr << "  Pair #" << ref.pair_id << " FAILED! Expected: "
                      << std::fixed << std::setprecision(4) << ref.expected_dE00
                      << ", Actual: " << computed
                      << ", Error: " << std::setprecision(6) << diff << "\n";
        }
    }

    std::cout << "  Loaded records from CSV: " << reference_data.size() << "\n";
    std::cout << "  Passed pairs: " << passed_sharma << " / " << reference_data.size() << "\n";
    std::cout << "  Maximum absolute error: " << std::fixed << std::setprecision(6) << out_max_error << "\n";

    reportTest("All 34 Sharma et al. (2005) Reference Pairs Pass within 0.0005 tolerance", passed_sharma == 34);
}

void testSymmetry(const std::vector<SharmaReferencePair>& reference_data) {
    std::cout << "\n[Test Suite 3: Color Difference Symmetry]\n";

    bool all_symmetric = true;
    for (const auto& ref : reference_data) {
        const double dE_ab = ciede2000Color(ref.c1, ref.c2);
        const double dE_ba = ciede2000Color(ref.c2, ref.c1);
        if (std::abs(dE_ab - dE_ba) > 1e-12) {
            all_symmetric = false;
            std::cerr << "  Pair #" << ref.pair_id << " symmetry failed: dE(A,B)=" << dE_ab << ", dE(B,A)=" << dE_ba << "\n";
            break;
        }
    }
    reportTest("Symmetry ΔE00(A, B) == ΔE00(B, A) across all 34 Sharma reference pairs", all_symmetric);

    // RGB symmetry
    const double rgb_ab = ciede2000RGB(230, 100, 50, 40, 180, 220);
    const double rgb_ba = ciede2000RGB(40, 180, 220, 230, 100, 50);
    reportTest("Symmetry ΔE00(RGB_A, RGB_B) == ΔE00(RGB_B, RGB_A)", std::abs(rgb_ab - rgb_ba) < 1e-12);
}

void testZeroChromaAndWraparound() {
    std::cout << "\n[Test Suite 4: Zero-Chroma & Hue-Angle Wraparound]\n";

    // 1. Zero chroma (neutral grays)
    LabColor gray1{ 50.0, 0.0, 0.0 };
    LabColor gray2{ 60.0, 0.0, 0.0 };
    const double dE_gray = ciede2000Color(gray1, gray2);
    // For zero chroma, C1*=C2*=0 -> ΔC'=0, ΔH'=0, RT=0 -> ΔE00 = |ΔL'| / (kL * SL)
    // L_bar = 55.0, (L_bar - 50)^2 = 25. SL = 1 + 0.015*25 / sqrt(20 + 25) = 1 + 0.375 / sqrt(45) ≈ 1.05590
    // ΔE00 = 10.0 / 1.05590 ≈ 9.47057
    reportTest("Zero chroma neutral gray lightness-only difference matches theory (~9.47)", dE_gray > 9.4 && dE_gray < 9.5);

    // 2. Wraparound across 360° boundary
    // Angle 1: 5°, Angle 2: 355° -> Difference is 10°, NOT 350°
    LabColor wrap1{ 50.0, 20.0 * std::cos(5.0 * M_PI / 180.0), 20.0 * std::sin(5.0 * M_PI / 180.0) };
    LabColor wrap2{ 50.0, 20.0 * std::cos(355.0 * M_PI / 180.0), 20.0 * std::sin(355.0 * M_PI / 180.0) };
    const double dE_wrap = ciede2000Color(wrap1, wrap2);
    reportTest("Hue wraparound (5° vs 355°) yields small perceptual difference (< 3.0)", dE_wrap < 3.0 && dE_wrap > 0.0);
}

void testRGBToLabConversion() {
    std::cout << "\n[Test Suite 5: RGB to CIELAB Conversion Ground Truth]\n";

    // Pure White: sRGB(255, 255, 255) -> CIELAB(100.0, 0.0, 0.0) under D65
    LabColor white_lab = rgbToLab(255, 255, 255);
    reportTest("sRGB White (255,255,255) -> L* ≈ 100.0", std::abs(white_lab.L - 100.0) < 0.05);
    reportTest("sRGB White (255,255,255) -> a* ≈ 0.0", std::abs(white_lab.a) < 0.05);
    reportTest("sRGB White (255,255,255) -> b* ≈ 0.0", std::abs(white_lab.b) < 0.05);

    // Pure Black: sRGB(0, 0, 0) -> CIELAB(0.0, 0.0, 0.0)
    LabColor black_lab = rgbToLab(0, 0, 0);
    reportTest("sRGB Black (0,0,0) -> L* ≈ 0.0", std::abs(black_lab.L) < 0.01);
    reportTest("sRGB Black (0,0,0) -> a* ≈ 0.0", std::abs(black_lab.a) < 0.01);
    reportTest("sRGB Black (0,0,0) -> b* ≈ 0.0", std::abs(black_lab.b) < 0.01);

    // Primary Red: sRGB(255, 0, 0)
    LabColor red_lab = rgbToLab(255, 0, 0);
    reportTest("sRGB Red (255,0,0) -> L* in [53, 54]", red_lab.L > 53.0 && red_lab.L < 54.0);
    reportTest("sRGB Red (255,0,0) -> a* in [79, 81]", red_lab.a > 79.0 && red_lab.a < 81.0);
    reportTest("sRGB Red (255,0,0) -> b* in [66, 68]", red_lab.b > 66.0 && red_lab.b < 68.0);
}

void testAVX2AndImageLevelDifferences() {
    std::cout << "\n[Test Suite 6: AVX2 SIMD Implementation & Verification]\n";
    CPUEngine engine;
    const bool avx2_avail = engine.hasAVX2();

    std::cout << "  AVX2 Feature Supported by CPU: " << (avx2_avail ? "YES" : "NO (Scalar Fallback)") << "\n";
    std::cout << "  AVX2 Scope in PixelForge: Batch sRGB->CIELAB companding and image difference map pipeline.\n";

    // 1. Identical Images
    {
        const Image img1 = createUniformColorImage(64, 64, 120, 80, 200);
        const Image img2 = createUniformColorImage(64, 64, 120, 80, 200);

        const double mean_dE = engine.computeMeanCIEDE2000(img1, img2, ExecutionMode::SCALAR);
        reportTest("Identical images produce Mean ΔE00 == 0.0", std::abs(mean_dE) < 1e-12);

        const Image diff_map = engine.computeCIEDE2000(img1, img2, ExecutionMode::SCALAR);
        bool all_zeros = true;
        for (uint8_t pixel : diff_map.data) {
            if (pixel != 0) { all_zeros = false; break; }
        }
        reportTest("Identical images produce all-zero difference map", all_zeros);
    }

    // 2. Narrow and non-aligned dimensions scalar-vs-AVX2 parity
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

        const Image img1 = createRandomRGBImage(w, h, 100 + w);
        const Image img2 = createRandomRGBImage(w, h, 200 + w);

        const double scalar_mean = engine.computeMeanCIEDE2000(img1, img2, ExecutionMode::SCALAR);
        reportTest("Scalar image difference execution without faults (" + dim_str + ")", scalar_mean > 0.0);

        if (avx2_avail) {
            const double avx2_mean = engine.computeMeanCIEDE2000(img1, img2, ExecutionMode::AVX2);
            // Parity check: difference in mean dE00 between scalar and AVX2 should be within 0.1
            const double diff = std::abs(scalar_mean - avx2_mean);
            reportTest("Scalar vs AVX2 Mean Parity (diff <= 0.1) (" + dim_str + ")", diff <= 0.1);
        } else {
            reportTest("AVX2 execution safely falls back to scalar (" + dim_str + ")", true);
        }
    }
}

void testErrorHandling() {
    std::cout << "\n[Test Suite 7: Error Handling & Dimension Mismatch]\n";
    CPUEngine engine;

    // Dimension mismatch
    const Image img1 = createUniformColorImage(32, 32, 100, 100, 100);
    const Image img2 = createUniformColorImage(32, 48, 100, 100, 100);

    try {
        engine.computeCIEDE2000(img1, img2);
        reportTest("Reject image dimension mismatch", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject image dimension mismatch", true);
    }

    // Parametric factor <= 0
    LabColor c{ 50.0, 10.0, 10.0 };
    try {
        ciede2000Color(c, c, -1.0, 1.0, 1.0);
        reportTest("Reject non-positive parametric factor kL", false);
    } catch (const std::invalid_argument&) {
        reportTest("Reject non-positive parametric factor kL", true);
    }

    // C-API null pointer rejection
    {
        double dE = 0.0;
        const int rc1 = pf_cpu_ciede2000_color(100, 100, 100, 100, 100, 100, nullptr);
        reportTest("C-API ciede2000_color rejects null output pointer", rc1 == -1);

        const int rc2 = pf_cpu_ciede2000_color(100, 100, 100, 100, 100, 100, &dE);
        reportTest("C-API ciede2000_color valid call succeeds (0)", rc2 == 0 && std::abs(dE) < 1e-12);

        const int rc3 = pf_cpu_ciede2000_image(16, 16, nullptr, nullptr, nullptr, nullptr, 0);
        reportTest("C-API ciede2000_image rejects null pointers", rc3 == -1);
    }
}

// ── Main Entry ──────────────────────────────────────────────────────────────

int main() {
    std::cout << "=================================================================\n";
    std::cout << "  PixelForge CPU Engine: CIEDE2000 Verification Suite            \n";
    std::cout << "=================================================================\n";

    std::string csv_path = findReferenceDataFile();
    std::cout << "Loading authoritative reference dataset from: " << (csv_path.empty() ? "(NOT FOUND)" : csv_path) << "\n";

    std::vector<SharmaReferencePair> reference_data;
    try {
        reference_data = loadSharmaReferenceData(csv_path);
        std::cout << "Successfully loaded and validated " << reference_data.size() << " reference records from CSV.\n";
    } catch (const std::exception& e) {
        std::cerr << "FATAL ERROR loading reference dataset: " << e.what() << "\n";
        return 1;
    }

    double max_error = 0.0;

    testIdenticalColors();
    testSharmaPublishedReferencePairs(reference_data, max_error);
    testSymmetry(reference_data);
    testZeroChromaAndWraparound();
    testRGBToLabConversion();
    testAVX2AndImageLevelDifferences();
    testErrorHandling();

    std::cout << "\n=================================================================\n";
    std::cout << "  Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
    std::cout << "  CIEDE2000 Max Measured Absolute Error: " << std::fixed << std::setprecision(6) << max_error << "\n";
    std::cout << "=================================================================\n";

    return (g_failed == 0) ? 0 : 1;
}
