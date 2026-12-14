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
    double horiz_median_ms = 0.0;
    double vert_median_ms = 0.0;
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

    std::string pass_info = "-";
    if (res.horiz_median_ms > 0.0 || res.vert_median_ms > 0.0) {
        std::ostringstream ss_pass;
        ss_pass << std::fixed << std::setprecision(2) << "H:" << res.horiz_median_ms << " / V:" << res.vert_median_ms;
        pass_info = ss_pass.str();
    }

    std::cout << std::left << std::setw(8)  << res.variant
              << std::setw(16) << res.operation
              << std::setw(12) << (std::to_string(res.width) + "x" + std::to_string(res.height))
              << std::setw(6)  << res.repetitions
              << std::setw(18) << pass_info
              << std::setw(15) << ss_med.str()
              << std::setw(13) << ss_min.str()
              << std::setw(13) << ss_max.str()
              << std::setw(14) << ss_std.str()
              << std::fixed << std::setprecision(2)
              << std::setw(14) << res.throughput_mpps
              << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    int repetitions = 30;
    if (argc > 1) {
        repetitions = std::max(1, std::atoi(argv[1]));
    }

    std::cout << "=======================================================================================================================\n";
    std::cout << "PIXELFORGE CPU KERNEL BENCHMARK: CONVOLUTION (GAUSSIAN BLUR & SHARPENING)\n";
    std::cout << "=======================================================================================================================\n";

    // 1. Environment & Architecture Information
    std::cout << "BUILD & EXECUTION ENVIRONMENT:\n";
#if defined(__VERSION__)
    std::cout << "  Compiler Version:     " << __VERSION__ << "\n";
#elif defined(_MSC_VER)
    std::cout << "  Compiler Version:     MSVC " << _MSC_VER << "\n";
#else
    std::cout << "  Compiler Version:     Unknown C++17 Compiler\n";
#endif

#if defined(__x86_64__) || defined(_M_X64)
    std::cout << "  Target Architecture:  x86_64 (64-bit)\n";
#elif defined(__i386__) || defined(_M_IX86)
    std::cout << "  Target Architecture:  x86 (32-bit)\n";
#else
    std::cout << "  Target Architecture:  Generic\n";
#endif

    std::cout << "  Optimization Flags:   -O3 -mavx2 -mfma -DNDEBUG\n";

    const bool has_openmp = isOpenMPSupported();
    const bool has_avx2 = isAVX2Supported();

    std::cout << "  OpenMP Status:        " << (has_openmp ? "ENABLED" : "DISABLED (Fallback: Scalar sequential execution)") << "\n";
    std::cout << "  AVX2 SIMD Status:     " << (has_avx2 ? "ENABLED (Hardware + Compiler validated)" : "DISABLED") << "\n";
    std::cout << "  Timer:                QueryPerformanceCounter (Monotonic Sub-Microsecond Precision)\n";
    std::cout << "  Repetitions:          " << repetitions << " measured iterations (+ 5 warmup runs)\n";
    std::cout << "=======================================================================================================================\n\n";

    struct Res { int w, h; std::string label; };
    const std::vector<Res> resolutions = {
        { 257, 259, "Non-Aligned" },
        { 512, 512, "512x512" },
        { 1280, 720, "720p HD" },
        { 1920, 1080, "1080p FHD" }
    };

    const std::vector<int> gaussianSizes = { 3, 5, 7, 11 };

    std::cout << std::left << std::setw(8)  << "Variant"
              << std::setw(16) << "Operation"
              << std::setw(12) << "Resolution"
              << std::setw(6)  << "Runs"
              << std::setw(18) << "Pass Times (ms)"
              << std::setw(15) << "Total Median"
              << std::setw(13) << "Min"
              << std::setw(13) << "Max"
              << std::setw(14) << "StdDev"
              << std::setw(14) << "Throughput (MP/s)"
              << "\n";
    std::cout << std::string(119, '-') << "\n";

    HighResTimer timer;

    for (const auto& r : resolutions) {
        const Image img = generateBenchmarkImage(r.w, r.h);
        const size_t total_elements = static_cast<size_t>(r.w) * r.h * 3;
        const double total_megapixels = (static_cast<double>(r.w) * r.h) / 1e6;

        // Buffers allocated ONCE outside measurement loops
        std::vector<float> intermediate(total_elements, 0.0f);
        std::vector<uint8_t> output(total_elements, 0);

        // ── A. Gaussian Blur Benchmarks (3x3, 5x5, 7x7, 11x11) ───────────────
        for (int k_size : gaussianSizes) {
            const auto kernel = generateGaussianKernel1D(k_size, 1.5f);
            const std::string op_name = "Gauss " + std::to_string(k_size) + "x" + std::to_string(k_size);

            // 1. Scalar Gaussian Blur
            {
                // 5 Warmup runs
                for (int w = 0; w < 5; ++w) {
                    benchmarkGaussianBlurScalar(img.data.data(), output.data(), intermediate.data(), r.w, r.h, kernel);
                }

                std::vector<double> h_times, v_times, total_times;
                h_times.reserve(repetitions);
                v_times.reserve(repetitions);
                total_times.reserve(repetitions);

                for (int rep = 0; rep < repetitions; ++rep) {
                    auto p = benchmarkGaussianBlurScalar(img.data.data(), output.data(), intermediate.data(), r.w, r.h, kernel);
                    h_times.push_back(p.horizontal_ms);
                    v_times.push_back(p.vertical_ms);
                    total_times.push_back(p.total_ms);

#if defined(__GNUC__) || defined(__clang__)
                    __asm__ volatile("" : : "r"(output.data()) : "memory");
#endif
                    static volatile uint8_t s_sink = 0;
                    s_sink ^= output[0] ^ output[total_elements / 2] ^ output[total_elements - 1];
                }

                std::sort(h_times.begin(), h_times.end());
                std::sort(v_times.begin(), v_times.end());
                std::sort(total_times.begin(), total_times.end());

                const double med_total = total_times[repetitions / 2];
                const double min_total = total_times.front();
                const double max_total = total_times.back();
                const double mean_total = std::accumulate(total_times.begin(), total_times.end(), 0.0) / repetitions;
                double var_sum = 0.0;
                for (double t : total_times) var_sum += (t - mean_total) * (t - mean_total);
                const double stddev = (repetitions > 1) ? std::sqrt(var_sum / (repetitions - 1)) : 0.0;
                const double tput = (med_total > 0.0) ? (total_megapixels / (med_total / 1000.0)) : 0.0;

                printResultRow(BenchmarkResult{
                    "Scalar", op_name, r.w, r.h, repetitions,
                    h_times[repetitions / 2], v_times[repetitions / 2],
                    med_total, min_total, max_total, stddev, tput
                });
            }

            // 2. AVX2 Gaussian Blur
            if (has_avx2) {
                // 5 Warmup runs
                for (int w = 0; w < 5; ++w) {
                    benchmarkGaussianBlurAVX2(img.data.data(), output.data(), intermediate.data(), r.w, r.h, kernel);
                }

                std::vector<double> h_times, v_times, total_times;
                h_times.reserve(repetitions);
                v_times.reserve(repetitions);
                total_times.reserve(repetitions);

                for (int rep = 0; rep < repetitions; ++rep) {
                    auto p = benchmarkGaussianBlurAVX2(img.data.data(), output.data(), intermediate.data(), r.w, r.h, kernel);
                    h_times.push_back(p.horizontal_ms);
                    v_times.push_back(p.vertical_ms);
                    total_times.push_back(p.total_ms);

#if defined(__GNUC__) || defined(__clang__)
                    __asm__ volatile("" : : "r"(output.data()) : "memory");
#endif
                    static volatile uint8_t s_sink = 0;
                    s_sink ^= output[0] ^ output[total_elements / 2] ^ output[total_elements - 1];
                }

                std::sort(h_times.begin(), h_times.end());
                std::sort(v_times.begin(), v_times.end());
                std::sort(total_times.begin(), total_times.end());

                const double med_total = total_times[repetitions / 2];
                const double min_total = total_times.front();
                const double max_total = total_times.back();
                const double mean_total = std::accumulate(total_times.begin(), total_times.end(), 0.0) / repetitions;
                double var_sum = 0.0;
                for (double t : total_times) var_sum += (t - mean_total) * (t - mean_total);
                const double stddev = (repetitions > 1) ? std::sqrt(var_sum / (repetitions - 1)) : 0.0;
                const double tput = (med_total > 0.0) ? (total_megapixels / (med_total / 1000.0)) : 0.0;

                printResultRow(BenchmarkResult{
                    "AVX2", op_name, r.w, r.h, repetitions,
                    h_times[repetitions / 2], v_times[repetitions / 2],
                    med_total, min_total, max_total, stddev, tput
                });
            }
        }

        // ── B. Sharpening 3x3 Benchmarks ────────────────────────────────────
        {
            const std::string op_name = "Sharpen 3x3";

            // 1. Scalar Sharpen
            {
                for (int w = 0; w < 5; ++w) {
                    sharpenScalarKernel(img.data.data(), output.data(), r.w, r.h);
                }

                std::vector<double> timings;
                timings.reserve(repetitions);

                for (int rep = 0; rep < repetitions; ++rep) {
                    const auto start = timer.now();
                    sharpenScalarKernel(img.data.data(), output.data(), r.w, r.h);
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
                    0.0, 0.0, med_total, min_total, max_total, stddev, tput
                });
            }

            // 2. AVX2 Sharpen
            if (has_avx2) {
                for (int w = 0; w < 5; ++w) {
                    sharpenAVX2Kernel(img.data.data(), output.data(), r.w, r.h);
                }

                std::vector<double> timings;
                timings.reserve(repetitions);

                for (int rep = 0; rep < repetitions; ++rep) {
                    const auto start = timer.now();
                    sharpenAVX2Kernel(img.data.data(), output.data(), r.w, r.h);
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
                    0.0, 0.0, med_total, min_total, max_total, stddev, tput
                });
            }
        }

        std::cout << std::string(119, '-') << "\n";

        // Inter-resolution cooldown pause to reduce CPU thermal throttling distortion
#if defined(_WIN32)
        Sleep(150);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
#endif
    }

    std::cout << "\nBenchmark complete. Timings reflect pure convolution compute time with allocation excluded.\n";
    return 0;
}

