#include "cpu_engine.h"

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

#if defined(_OPENMP)
  #include <omp.h>
#endif

using namespace pixelforge;

namespace {

// ── Monotonic High-Resolution Timing Primitive ──────────────────────────────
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

Image generateBenchmarkImage(int width, int height) {
    Image img(width, height, 3);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, 255);
    for (size_t i = 0; i < img.data.size(); ++i) {
        img.data[i] = static_cast<uint8_t>(dist(rng));
    }
    return img;
}

struct BenchmarkResult {
    std::string variant;
    std::string operation;
    int width = 0;
    int height = 0;
    int repetitions = 0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double throughput_mpps = 0.0;
};

void printResultRow(const BenchmarkResult& res) {
    std::ostringstream ss_med, ss_min, ss_max, ss_std;
    ss_med << std::fixed << std::setprecision(3) << res.median_ms << " ms";
    ss_min << std::fixed << std::setprecision(3) << res.min_ms << " ms";
    ss_max << std::fixed << std::setprecision(3) << res.max_ms << " ms";
    ss_std << std::fixed << std::setprecision(4) << res.stddev_ms << " ms";

    std::cout << std::left << std::setw(8)  << res.variant
              << std::setw(18) << res.operation
              << std::setw(12) << (std::to_string(res.width) + "x" + std::to_string(res.height))
              << std::setw(6)  << res.repetitions
              << std::setw(15) << ss_med.str()
              << std::setw(13) << ss_min.str()
              << std::setw(13) << ss_max.str()
              << std::setw(14) << ss_std.str()
              << std::setw(14) << std::fixed << std::setprecision(2) << res.throughput_mpps
              << "\n";
}

} // namespace

int main() {
    std::cout << "=======================================================================================================\n";
    std::cout << "  PixelForge CPU Engine: Bilateral Filtering Performance Benchmark Suite                                \n";
    std::cout << "=======================================================================================================\n";

    constexpr int repetitions = 30;
    constexpr int warmup_runs = 5;
    constexpr int kernel_size = 5;
    constexpr float sigma_spatial = 2.0f;
    constexpr float sigma_range = 30.0f;

    const bool has_openmp = isOpenMPSupported();
    const bool has_avx2 = isAVX2Supported();

    std::cout << "  Kernel Size:          5x5 (radius = 2)\n";
    std::cout << "  Spatial Sigma:        " << sigma_spatial << "\n";
    std::cout << "  Range Sigma:          " << sigma_range << "\n";
    std::cout << "  OpenMP Status:        " << (has_openmp ? "ENABLED" : "DISABLED (Fallback: Scalar sequential execution)") << "\n";
    std::cout << "  AVX2 SIMD Status:     " << (has_avx2 ? "ENABLED (Hardware + Compiler validated)" : "DISABLED") << "\n";
    std::cout << "  Repetitions:          " << repetitions << " measured iterations (+ " << warmup_runs << " warmup runs)\n";
    std::cout << "=======================================================================================================\n\n";

    struct Res { int w, h; };
    const std::vector<Res> resolutions = {
        { 256, 256 },
        { 512, 512 },
        { 1024, 1024 },
        { 1920, 1080 }
    };

    std::cout << std::left << std::setw(8)  << "Variant"
              << std::setw(18) << "Operation"
              << std::setw(12) << "Resolution"
              << std::setw(6)  << "Runs"
              << std::setw(15) << "Median (ms)"
              << std::setw(13) << "Min"
              << std::setw(13) << "Max"
              << std::setw(14) << "StdDev"
              << std::setw(14) << "Throughput (MP/s)"
              << "\n";
    std::cout << std::string(105, '-') << "\n";

    HighResTimer timer;

    for (const auto& r : resolutions) {
        const Image img = generateBenchmarkImage(r.w, r.h);
        const size_t total_elements = static_cast<size_t>(r.w) * r.h * 3;
        const double total_megapixels = (static_cast<double>(r.w) * r.h) / 1e6;
        std::vector<uint8_t> output(total_elements, 0);

        const std::string op_name = "Bilateral 5x5";

        // 1. Scalar Bilateral Filter
        {
            for (int w = 0; w < warmup_runs; ++w) {
                bilateralFilterScalarKernel(img.data.data(), output.data(), r.w, r.h, 3, kernel_size, sigma_spatial, sigma_range);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto start = timer.now();
                bilateralFilterScalarKernel(img.data.data(), output.data(), r.w, r.h, 3, kernel_size, sigma_spatial, sigma_range);
                const auto end = timer.now();
                timings.push_back(timer.elapsedMilliseconds(start, end));

#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : : "r"(output.data()) : "memory");
#endif
                static volatile uint8_t s_sink = 0;
                s_sink ^= output[0] ^ output[total_elements / 2] ^ output[total_elements - 1];
            }

            std::sort(timings.begin(), timings.end());
            const double med_total = timings[repetitions / 2];
            const double min_total = timings.front();
            const double max_total = timings.back();
            const double mean_total = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double var_sum = 0.0;
            for (double t : timings) var_sum += (t - mean_total) * (t - mean_total);
            const double stddev = (repetitions > 1) ? std::sqrt(var_sum / (repetitions - 1)) : 0.0;
            const double tput = (med_total > 0.0) ? (total_megapixels / (med_total / 1000.0)) : 0.0;

            printResultRow(BenchmarkResult{
                "Scalar", op_name, r.w, r.h, repetitions,
                med_total, min_total, max_total, stddev, tput
            });
        }

        // 2. AVX2 Bilateral Filter
        if (has_avx2) {
            for (int w = 0; w < warmup_runs; ++w) {
                bilateralFilterAVX2Kernel(img.data.data(), output.data(), r.w, r.h, 3, kernel_size, sigma_spatial, sigma_range);
            }

            std::vector<double> timings;
            timings.reserve(repetitions);

            for (int rep = 0; rep < repetitions; ++rep) {
                const auto start = timer.now();
                bilateralFilterAVX2Kernel(img.data.data(), output.data(), r.w, r.h, 3, kernel_size, sigma_spatial, sigma_range);
                const auto end = timer.now();
                timings.push_back(timer.elapsedMilliseconds(start, end));

#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : : "r"(output.data()) : "memory");
#endif
                static volatile uint8_t s_sink = 0;
                s_sink ^= output[0] ^ output[total_elements / 2] ^ output[total_elements - 1];
            }

            std::sort(timings.begin(), timings.end());
            const double med_total = timings[repetitions / 2];
            const double min_total = timings.front();
            const double max_total = timings.back();
            const double mean_total = std::accumulate(timings.begin(), timings.end(), 0.0) / repetitions;
            double var_sum = 0.0;
            for (double t : timings) var_sum += (t - mean_total) * (t - mean_total);
            const double stddev = (repetitions > 1) ? std::sqrt(var_sum / (repetitions - 1)) : 0.0;
            const double tput = (med_total > 0.0) ? (total_megapixels / (med_total / 1000.0)) : 0.0;

            printResultRow(BenchmarkResult{
                "AVX2", op_name, r.w, r.h, repetitions,
                med_total, min_total, max_total, stddev, tput
            });
        }

        std::cout << std::string(105, '-') << "\n";

        // Inter-resolution cooldown pause to reduce thermal throttling distortion
#if defined(_WIN32)
        Sleep(150);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
#endif
    }

    std::cout << "\nBenchmark complete. Timings reflect pure kernel compute time with buffer allocations excluded.\n";
    return 0;
}

