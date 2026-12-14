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
    int width = 0;
    int height = 0;
    int repetitions = 0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double stddev_ms = 0.0;
    double throughput_mpps = 0.0; // Megapixels per second
};

template <typename KernelFunc>
BenchmarkResult runBenchmarkVariant(
    const std::string& name,
    const Image& input,
    KernelFunc kernelFunc,
    int warmup_runs = 5,
    int repetitions = 30
) {
    static const HighResTimer timer;
    const size_t total_elements = input.data.size();
    const uint8_t* const src_ptr = input.data.data();

    // Pre-allocate output buffer OUTSIDE the measurement region so memory allocation
    // and heap manager latency are excluded from kernel compute timing
    std::vector<uint8_t> output_buffer(total_elements, 0);
    uint8_t* const dst_ptr = output_buffer.data();

    // 1. Warm-up iterations (stabilize CPU frequencies, turboboost, and cache lines)
    for (int w = 0; w < warmup_runs; ++w) {
        kernelFunc(src_ptr, dst_ptr, total_elements);
    }

    // 2. Measured iterations using monotonic high-resolution timer
    std::vector<double> timings_ms;
    timings_ms.reserve(repetitions);

    for (int r = 0; r < repetitions; ++r) {
        const auto start = timer.now();
        kernelFunc(src_ptr, dst_ptr, total_elements);
        const auto end = timer.now();

        // Compiler optimization barrier & volatile sink to prevent dead-store elimination
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : : "r"(dst_ptr) : "memory");
#endif
        static volatile uint8_t s_sink = 0;
        s_sink ^= dst_ptr[0] ^ dst_ptr[total_elements / 2] ^ dst_ptr[total_elements - 1];

        const double elapsed_ms = timer.elapsedMilliseconds(start, end);
        timings_ms.push_back(elapsed_ms);
    }

    // 3. Statistical computations (Median, Min, Max, Standard Deviation)
    std::sort(timings_ms.begin(), timings_ms.end());
    const double median_ms = (repetitions % 2 == 1)
        ? timings_ms[repetitions / 2]
        : 0.5 * (timings_ms[(repetitions / 2) - 1] + timings_ms[repetitions / 2]);
    const double min_ms = timings_ms.front();
    const double max_ms = timings_ms.back();

    double sum = 0.0;
    for (double t : timings_ms) {
        sum += t;
    }
    const double mean = sum / repetitions;

    double variance_sum = 0.0;
    for (double t : timings_ms) {
        variance_sum += (t - mean) * (t - mean);
    }
    const double stddev_ms = (repetitions > 1) ? std::sqrt(variance_sum / (repetitions - 1)) : 0.0;

    const double total_megapixels = (static_cast<double>(input.width) * input.height) / 1e6;
    const double throughput_mpps = (median_ms > 0.0) ? (total_megapixels / (median_ms / 1000.0)) : 0.0;

    return BenchmarkResult{
        name,
        input.width,
        input.height,
        repetitions,
        median_ms,
        min_ms,
        max_ms,
        stddev_ms,
        throughput_mpps
    };
}

void printResultRow(const BenchmarkResult& res) {
    std::ostringstream ss_med, ss_min, ss_max, ss_std;
    if (res.median_ms < 1.0) {
        ss_med << std::fixed << std::setprecision(3) << res.median_ms << " ms ("
               << std::setprecision(1) << (res.median_ms * 1000.0) << " us)";
    } else {
        ss_med << std::fixed << std::setprecision(3) << res.median_ms << " ms";
    }

    ss_min << std::fixed << std::setprecision(3) << res.min_ms << " ms";
    ss_max << std::fixed << std::setprecision(3) << res.max_ms << " ms";
    ss_std << std::fixed << std::setprecision(4) << res.stddev_ms << " ms";

    std::cout << std::left << std::setw(10) << res.variant
              << std::setw(12) << (std::to_string(res.width) + "x" + std::to_string(res.height))
              << std::setw(8)  << res.repetitions
              << std::setw(22) << ss_med.str()
              << std::setw(14) << ss_min.str()
              << std::setw(14) << ss_max.str()
              << std::setw(14) << ss_std.str()
              << std::fixed << std::setprecision(2)
              << std::setw(14) << res.throughput_mpps
              << "\n";
}

} // namespace

int main(int argc, char* argv[]) {
    int repetitions = 30;
    float gamma = 2.2f;

    if (argc > 1) {
        repetitions = std::max(1, std::atoi(argv[1]));
    }
    if (argc > 2) {
        gamma = static_cast<float>(std::atof(argv[2]));
        if (gamma <= 0.0f) gamma = 2.2f;
    }

    std::cout << "===============================================================================================================\n";
    std::cout << "PIXELFORGE CPU KERNEL BENCHMARK: GAMMA CORRECTION (gamma = " << std::fixed << std::setprecision(1) << gamma << ")\n";
    std::cout << "===============================================================================================================\n";

    // 1. Record Environment & Architecture Information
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

    std::cout << "  OpenMP Status:        " << (has_openmp ? "ENABLED" : "DISABLED");
#if defined(_OPENMP)
    std::cout << " (Specification: " << _OPENMP << ", Available Cores: " << omp_get_num_procs()
              << ", Default Threads: " << omp_get_max_threads() << ")";
#else
    std::cout << " (Fallback: Scalar sequential execution)";
#endif
    std::cout << "\n";

    std::cout << "  AVX2 SIMD Status:     " << (has_avx2 ? "ENABLED (Hardware + Compiler validated)" : "DISABLED") << "\n";
#if defined(_WIN32)
    std::cout << "  Timer:                QueryPerformanceCounter (Monotonic Sub-Microsecond Precision)\n";
#else
    std::cout << "  Timer:                std::chrono::steady_clock (Monotonic High-Resolution)\n";
#endif
    std::cout << "  Repetitions:          " << repetitions << " measured iterations (+ 5 warmup runs)\n";
    std::cout << "===============================================================================================================\n\n";

    // Required benchmark resolutions
    struct Res { int w, h; std::string label; };
    const std::vector<Res> resolutions = {
        { 257, 259, "Non-Aligned" },
        { 512, 512, "512x512" },
        { 1280, 720, "720p HD" },
        { 1920, 1080, "1080p FHD" }
    };

    std::cout << std::left << std::setw(10) << "Variant"
              << std::setw(12) << "Resolution"
              << std::setw(8)  << "Runs"
              << std::setw(22) << "Median"
              << std::setw(14) << "Min"
              << std::setw(14) << "Max"
              << std::setw(14) << "StdDev"
              << std::setw(14) << "Throughput (MP/s)"
              << "\n";
    std::cout << std::string(110, '-') << "\n";

    for (const auto& r : resolutions) {
        // Generate synthetic test image ONCE per resolution outside timing region
        const Image img = generateBenchmarkImage(r.w, r.h);

        // 1. Scalar Reference Benchmark
        {
            auto res = runBenchmarkVariant("Scalar", img,
                [gamma](const uint8_t* s, uint8_t* d, size_t n) {
                    gammaCorrectionScalarKernel(s, d, n, gamma);
                }, 5, repetitions);
            printResultRow(res);
        }

        // 2. OpenMP Parallel Benchmark (Only if OpenMP genuinely supported)
        if (has_openmp) {
            auto res = runBenchmarkVariant("OpenMP", img,
                [gamma](const uint8_t* s, uint8_t* d, size_t n) {
                    gammaCorrectionOpenMPKernel(s, d, n, gamma);
                }, 5, repetitions);
            printResultRow(res);
        } else {
            std::cout << std::left << std::setw(10) << "OpenMP"
                      << std::setw(12) << (std::to_string(r.w) + "x" + std::to_string(r.h))
                      << " [SKIPPED: OpenMP not compiled into binary]\n";
        }

        // 3. AVX2 SIMD Benchmark (Only if AVX2 genuinely supported)
        if (has_avx2) {
            auto res = runBenchmarkVariant("AVX2", img,
                [gamma](const uint8_t* s, uint8_t* d, size_t n) {
                    gammaCorrectionAVX2Kernel(s, d, n, gamma);
                }, 5, repetitions);
            printResultRow(res);
        } else {
            std::cout << std::left << std::setw(10) << "AVX2"
                      << std::setw(12) << (std::to_string(r.w) + "x" + std::to_string(r.h))
                      << " [SKIPPED: AVX2 not supported by CPU or compiler]\n";
        }

        std::cout << std::string(110, '-') << "\n";

        // Inter-resolution cooldown pause to reduce CPU thermal throttling distortion
#if defined(_WIN32)
        Sleep(150);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
#endif
    }

    std::cout << "\nBenchmark complete. Timings reflect pure kernel compute time with memory allocation excluded.\n";
    return 0;
}

