#include "cpu_engine.h"
#include "kernels/gamut_mapping.h"

#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <iomanip>
#include <random>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <thread>
#endif

using namespace pixelforge;

namespace {

// Monotonic High-Resolution Timing Primitive
struct HighResTimer {
#if defined(_WIN32)
    LARGE_INTEGER frequency;
    HighResTimer() {
        QueryPerformanceFrequency(&frequency);
    }
    using TimePoint = LARGE_INTEGER;

    TimePoint now() const {
        LARGE_INTEGER t;
        QueryPerformanceCounter(&t);
        return t;
    }

    double elapsedMilliseconds(TimePoint start, TimePoint end) const {
        return static_cast<double>(end.QuadPart - start.QuadPart) * 1000.0 / static_cast<double>(frequency.QuadPart);
    }
#else
    using TimePoint = std::chrono::steady_clock::time_point;
    TimePoint now() const {
        return std::chrono::steady_clock::now();
    }
    double elapsedMilliseconds(TimePoint start, TimePoint end) const {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
#endif
};

// Deterministic generator of wide-gamut synthetic CIELAB color buffers
std::vector<LabColor> generateWideGamutLabBuffer(size_t num_pixels, unsigned int seed) {
    std::vector<LabColor> buf(num_pixels);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist_L(10.0, 90.0);
    std::uniform_real_distribution<double> dist_ab(-80.0, 80.0);
    for (size_t i = 0; i < num_pixels; ++i) {
        buf[i].L = dist_L(rng);
        buf[i].a = dist_ab(rng);
        buf[i].b = dist_ab(rng);
    }
    return buf;
}

struct BenchmarkResult {
    std::string variant;
    std::string method;
    int width = 0;
    int height = 0;
    size_t total_pixels = 0;
    size_t oog_pixels = 0;
    double oog_pct = 0.0;
    int bs_iters = 0;
    int repetitions = 0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double throughput_mpps = 0.0;
};

void printResultRow(const BenchmarkResult& res) {
    std::ostringstream ss_med, ss_min, ss_max, ss_std, ss_oog;
    ss_med << std::fixed << std::setprecision(3) << res.median_ms << " ms";
    ss_min << std::fixed << std::setprecision(3) << res.min_ms << " ms";
    ss_max << std::fixed << std::setprecision(3) << res.max_ms << " ms";
    ss_std << std::fixed << std::setprecision(4) << res.stddev_ms << " ms";
    ss_oog << std::fixed << std::setprecision(1) << res.oog_pct << "%";

    std::cout << std::left << std::setw(8)  << res.variant
              << std::setw(14) << res.method
              << std::setw(12) << (std::to_string(res.width) + "x" + std::to_string(res.height))
              << std::setw(10) << ss_oog.str()
              << std::setw(8)  << res.bs_iters
              << std::setw(6)  << res.repetitions
              << std::setw(14) << ss_med.str()
              << std::setw(12) << ss_min.str()
              << std::setw(12) << ss_max.str()
              << std::setw(13) << ss_std.str()
              << std::setw(14) << std::fixed << std::setprecision(2) << res.throughput_mpps
              << "\n";
}

} // namespace

int main() {
    std::cout << "====================================================================================================================\n";
    std::cout << "  PixelForge CPU Engine: Gamut Mapping Benchmark (Wide-Gamut CIELAB Source Buffer)                                \n";
    std::cout << "====================================================================================================================\n";

    constexpr int repetitions = 30;
    constexpr int warmup_runs = 5;

    CPUEngine engine;
    const bool has_avx2 = engine.hasAVX2();

    std::cout << "  Source Gamut:         Wide-Gamut Synthetic CIELAB D65 (L in [10,90], a,b in [-80,80])\n";
    std::cout << "  Target Gamut:         sRGB D65 (IEC 61966-2-1)\n";
    std::cout << "  Methods:              Method A (Direct RGB Clip) vs Method B (Perceptual CIELCh Chroma Compression)\n";
    std::cout << "  AVX2 SIMD Status:     " << (has_avx2 ? "ENABLED (Hardware + Compiler validated)" : "DISABLED") << "\n";
    std::cout << "  Repetitions:          " << repetitions << " measured iterations (+ " << warmup_runs << " warmup runs)\n";
    std::cout << "====================================================================================================================\n\n";

    struct Res { int w, h; };
    const std::vector<Res> resolutions = {
        { 256, 256 },
        { 512, 512 },
        { 1024, 1024 },
        { 1920, 1080 }
    };

    std::cout << std::left << std::setw(8)  << "Variant"
              << std::setw(14) << "Method"
              << std::setw(12) << "Resolution"
              << std::setw(10) << "OOG Pct"
              << std::setw(8)  << "BS Iter"
              << std::setw(6)  << "Runs"
              << std::setw(14) << "Median (ms)"
              << std::setw(12) << "Min"
              << std::setw(12) << "Max"
              << std::setw(13) << "StdDev"
              << std::setw(14) << "Throughput (MP/s)"
              << "\n";
    std::cout << std::string(116, '-') << "\n";

    HighResTimer timer;

    for (const auto& r : resolutions) {
        const size_t total_pixels = static_cast<size_t>(r.w) * r.h;
        const double total_megapixels = static_cast<double>(total_pixels) / 1e6;

        // Generate identical wide-gamut CIELAB input buffer for all methods and variants
        const std::vector<LabColor> input_lab = generateWideGamutLabBuffer(total_pixels, 12345);
        std::vector<uint8_t> output_rgb(total_pixels * 3);

        // ── 1. Method A: Direct RGB Clipping (Scalar) ───────────────────────
        {
            GamutMappingStats stats;
            for (int w = 0; w < warmup_runs; ++w) {
                mapLabBufferToSrgbScalar(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CLIP, &stats);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto t0 = timer.now();
                mapLabBufferToSrgbScalar(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CLIP, &stats);
                const auto t1 = timer.now();

#if defined(_WIN32)
                Sleep(2);
#else
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
                timings.push_back(timer.elapsedMilliseconds(t0, t1));
            }

            std::sort(timings.begin(), timings.end());
            const double median = timings[repetitions / 2];
            const double min_t  = timings.front();
            const double max_t  = timings.back();
            const double mean   = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double sq_sum = 0.0;
            for (double t : timings) sq_sum += (t - mean) * (t - mean);
            const double stddev = std::sqrt(sq_sum / repetitions);
            const double mpps   = (median > 0.0) ? (total_megapixels / (median / 1000.0)) : 0.0;

            printResultRow({ "Scalar", "Clip", r.w, r.h, total_pixels, stats.out_of_gamut_pixels,
                             stats.out_of_gamut_percentage, stats.binary_search_iterations,
                             repetitions, median, min_t, max_t, stddev, mpps });
        }

        // ── 2. Method A: Direct RGB Clipping (AVX2) ─────────────────────────
        if (has_avx2) {
            GamutMappingStats stats;
            for (int w = 0; w < warmup_runs; ++w) {
                mapLabBufferToSrgbAVX2(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CLIP, &stats);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto t0 = timer.now();
                mapLabBufferToSrgbAVX2(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CLIP, &stats);
                const auto t1 = timer.now();

#if defined(_WIN32)
                Sleep(2);
#else
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
                timings.push_back(timer.elapsedMilliseconds(t0, t1));
            }

            std::sort(timings.begin(), timings.end());
            const double median = timings[repetitions / 2];
            const double min_t  = timings.front();
            const double max_t  = timings.back();
            const double mean   = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double sq_sum = 0.0;
            for (double t : timings) sq_sum += (t - mean) * (t - mean);
            const double stddev = std::sqrt(sq_sum / repetitions);
            const double mpps   = (median > 0.0) ? (total_megapixels / (median / 1000.0)) : 0.0;

            printResultRow({ "AVX2", "Clip", r.w, r.h, total_pixels, stats.out_of_gamut_pixels,
                             stats.out_of_gamut_percentage, stats.binary_search_iterations,
                             repetitions, median, min_t, max_t, stddev, mpps });
        }

        // ── 3. Method B: Chroma Compression (Scalar) ────────────────────────
        {
            GamutMappingStats stats;
            for (int w = 0; w < warmup_runs; ++w) {
                mapLabBufferToSrgbScalar(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CHROMA_COMPRESSION, &stats);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto t0 = timer.now();
                mapLabBufferToSrgbScalar(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CHROMA_COMPRESSION, &stats);
                const auto t1 = timer.now();

#if defined(_WIN32)
                Sleep(2);
#else
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
                timings.push_back(timer.elapsedMilliseconds(t0, t1));
            }

            std::sort(timings.begin(), timings.end());
            const double median = timings[repetitions / 2];
            const double min_t  = timings.front();
            const double max_t  = timings.back();
            const double mean   = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double sq_sum = 0.0;
            for (double t : timings) sq_sum += (t - mean) * (t - mean);
            const double stddev = std::sqrt(sq_sum / repetitions);
            const double mpps   = (median > 0.0) ? (total_megapixels / (median / 1000.0)) : 0.0;

            printResultRow({ "Scalar", "ChromaComp", r.w, r.h, total_pixels, stats.out_of_gamut_pixels,
                             stats.out_of_gamut_percentage, stats.binary_search_iterations,
                             repetitions, median, min_t, max_t, stddev, mpps });
        }

        // ── 4. Method B: Chroma Compression (AVX2) ──────────────────────────
        if (has_avx2) {
            GamutMappingStats stats;
            for (int w = 0; w < warmup_runs; ++w) {
                mapLabBufferToSrgbAVX2(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CHROMA_COMPRESSION, &stats);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto t0 = timer.now();
                mapLabBufferToSrgbAVX2(input_lab.data(), output_rgb.data(), total_pixels, GamutMappingMethod::CHROMA_COMPRESSION, &stats);
                const auto t1 = timer.now();

#if defined(_WIN32)
                Sleep(2);
#else
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
#endif
                timings.push_back(timer.elapsedMilliseconds(t0, t1));
            }

            std::sort(timings.begin(), timings.end());
            const double median = timings[repetitions / 2];
            const double min_t  = timings.front();
            const double max_t  = timings.back();
            const double mean   = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double sq_sum = 0.0;
            for (double t : timings) sq_sum += (t - mean) * (t - mean);
            const double stddev = std::sqrt(sq_sum / repetitions);
            const double mpps   = (median > 0.0) ? (total_megapixels / (median / 1000.0)) : 0.0;

            printResultRow({ "AVX2", "ChromaComp", r.w, r.h, total_pixels, stats.out_of_gamut_pixels,
                             stats.out_of_gamut_percentage, stats.binary_search_iterations,
                             repetitions, median, min_t, max_t, stddev, mpps });
        }

        std::cout << std::string(116, '-') << "\n";
    }

    std::cout << "\nBenchmark completed successfully across all four resolutions.\n";
    return 0;
}