#include "kernels/convolution.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <chrono>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#endif

// Platform & SIMD headers
#if defined(_MSC_VER)
  #include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <cpuid.h>
  #include <immintrin.h>
#endif

#if defined(_OPENMP)
  #include <omp.h>
#endif

namespace pixelforge {

namespace {

inline int clampCoord(int c, int max_val) {
    return (c < 0) ? 0 : ((c >= max_val) ? (max_val - 1) : c);
}

// High-resolution monotonic timing helper
double getMonotonicTimeMs() {
#if defined(_WIN32)
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart);
#else
    using Clock = std::chrono::steady_clock;
    static auto start = Clock::now();
    auto now = Clock::now();
    return std::chrono::duration<double, std::milli>(now - start).count();
#endif
}

} // namespace

// ── 1D Gaussian Kernel Generation ───────────────────────────────────────────

std::vector<float> generateGaussianKernel1D(int kernel_size, float sigma) {
    if (kernel_size <= 0 || kernel_size % 2 == 0) {
        throw std::invalid_argument(
            "Gaussian kernel size must be an odd positive integer (>= 3): got " +
            std::to_string(kernel_size)
        );
    }
    if (std::isnan(sigma) || std::isinf(sigma) || sigma <= 0.0f) {
        throw std::invalid_argument(
            "Gaussian sigma must be strictly positive: got " + std::to_string(sigma)
        );
    }

    std::vector<float> kernel(kernel_size);
    const int radius = kernel_size / 2;
    const float two_sigma_sq = 2.0f * sigma * sigma;

    float sum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float val = std::exp(-static_cast<float>(i * i) / two_sigma_sq);
        kernel[i + radius] = val;
        sum += val;
    }

    // Normalize weights to sum exactly to 1.0
    const float inv_sum = 1.0f / sum;
    for (int i = 0; i < kernel_size; ++i) {
        kernel[i] *= inv_sum;
    }

    return kernel;
}

// ── Gaussian Blur: Scalar Reference ─────────────────────────────────────────

void gaussianBlurScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
) {
    if (width <= 0 || height <= 0 || src == nullptr || dst == nullptr || intermediate_buffer == nullptr) {
        throw std::invalid_argument("Invalid buffer or dimension in gaussianBlurScalarKernel");
    }
    const int k_size = static_cast<int>(kernel.size());
    if (k_size <= 0 || k_size % 2 == 0) {
        throw std::invalid_argument("Gaussian kernel size must be an odd positive integer");
    }

    const int radius = k_size / 2;
    const size_t stride = static_cast<size_t>(width) * 3;

    // Pass 1: Horizontal 1D Convolution (uint8 -> float intermediate)
    for (int y = 0; y < height; ++y) {
        const uint8_t* const row_src = src + (static_cast<size_t>(y) * stride);
        float* const row_inter = intermediate_buffer + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            float r_acc = 0.0f;
            float g_acc = 0.0f;
            float b_acc = 0.0f;

            for (int k = -radius; k <= radius; ++k) {
                const int clamped_x = clampCoord(x + k, width);
                const float w = kernel[k + radius];
                const size_t in_idx = static_cast<size_t>(clamped_x) * 3;

                r_acc += w * static_cast<float>(row_src[in_idx + 0]);
                g_acc += w * static_cast<float>(row_src[in_idx + 1]);
                b_acc += w * static_cast<float>(row_src[in_idx + 2]);
            }

            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r_acc;
            row_inter[out_idx + 1] = g_acc;
            row_inter[out_idx + 2] = b_acc;
        }
    }

    // Pass 2: Vertical 1D Convolution (float intermediate -> uint8 dst)
    for (int y = 0; y < height; ++y) {
        uint8_t* const row_dst = dst + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            float r_acc = 0.0f;
            float g_acc = 0.0f;
            float b_acc = 0.0f;

            for (int k = -radius; k <= radius; ++k) {
                const int clamped_y = clampCoord(y + k, height);
                const float w = kernel[k + radius];
                const float* const k_inter_row = intermediate_buffer + (static_cast<size_t>(clamped_y) * stride);
                const size_t in_idx = static_cast<size_t>(x) * 3;

                r_acc += w * k_inter_row[in_idx + 0];
                g_acc += w * k_inter_row[in_idx + 1];
                b_acc += w * k_inter_row[in_idx + 2];
            }

            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_dst[out_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(r_acc))));
            row_dst[out_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(g_acc))));
            row_dst[out_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(b_acc))));
        }
    }
}

// ── Gaussian Blur: OpenMP Implementation ────────────────────────────────────

void gaussianBlurOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel,
    int num_threads
) {
#if !defined(_OPENMP)
    (void)num_threads;
    gaussianBlurScalarKernel(src, dst, intermediate_buffer, width, height, kernel);
#else
    if (width <= 0 || height <= 0 || src == nullptr || dst == nullptr || intermediate_buffer == nullptr) {
        throw std::invalid_argument("Invalid buffer or dimension in gaussianBlurOpenMPKernel");
    }
    const int k_size = static_cast<int>(kernel.size());
    const int radius = k_size / 2;
    const size_t stride = static_cast<size_t>(width) * 3;
    const int threads = (num_threads > 0) ? num_threads : getNumThreads();

    // Pass 1: Parallel Horizontal 1D Convolution
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < height; ++y) {
        const uint8_t* const row_src = src + (static_cast<size_t>(y) * stride);
        float* const row_inter = intermediate_buffer + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int clamped_x = clampCoord(x + k, width);
                const float w = kernel[k + radius];
                const size_t in_idx = static_cast<size_t>(clamped_x) * 3;
                r_acc += w * static_cast<float>(row_src[in_idx + 0]);
                g_acc += w * static_cast<float>(row_src[in_idx + 1]);
                b_acc += w * static_cast<float>(row_src[in_idx + 2]);
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r_acc;
            row_inter[out_idx + 1] = g_acc;
            row_inter[out_idx + 2] = b_acc;
        }
    }

    // Pass 2: Parallel Vertical 1D Convolution
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < height; ++y) {
        uint8_t* const row_dst = dst + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int clamped_y = clampCoord(y + k, height);
                const float w = kernel[k + radius];
                const float* const k_inter_row = intermediate_buffer + (static_cast<size_t>(clamped_y) * stride);
                const size_t in_idx = static_cast<size_t>(x) * 3;
                r_acc += w * k_inter_row[in_idx + 0];
                g_acc += w * k_inter_row[in_idx + 1];
                b_acc += w * k_inter_row[in_idx + 2];
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_dst[out_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(r_acc))));
            row_dst[out_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(g_acc))));
            row_dst[out_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(b_acc))));
        }
    }
#endif
}

// ── Gaussian Blur: AVX2 Implementation ──────────────────────────────────────

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
  #if defined(__GNUC__) || defined(__clang__)
    #define PF_AVX2_TARGET __attribute__((target("avx2,fma")))
  #else
    #define PF_AVX2_TARGET
  #endif

PF_AVX2_TARGET
static void gaussianBlurAVX2Horizontal(
    const uint8_t* src,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
) {
    const int k_size = static_cast<int>(kernel.size());
    const int radius = k_size / 2;
    const size_t stride = static_cast<size_t>(width) * 3;

    for (int y = 0; y < height; ++y) {
        const uint8_t* const row_src = src + (static_cast<size_t>(y) * stride);
        float* const row_inter = intermediate_buffer + (static_cast<size_t>(y) * stride);

        // Clamped boundary pixels: Left margin
        const int left_end = std::min(radius, width);
        for (int x = 0; x < left_end; ++x) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int clamped_x = clampCoord(x + k, width);
                const float w = kernel[k + radius];
                const size_t in_idx = static_cast<size_t>(clamped_x) * 3;
                r_acc += w * static_cast<float>(row_src[in_idx + 0]);
                g_acc += w * static_cast<float>(row_src[in_idx + 1]);
                b_acc += w * static_cast<float>(row_src[in_idx + 2]);
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r_acc;
            row_inter[out_idx + 1] = g_acc;
            row_inter[out_idx + 2] = b_acc;
        }

        // Interior unconstrained pixels
        const int right_start = std::max(radius, width - radius);
        for (int x = radius; x < right_start; ++x) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const float w = kernel[k + radius];
                const size_t in_idx = static_cast<size_t>(x + k) * 3;
                r_acc += w * static_cast<float>(row_src[in_idx + 0]);
                g_acc += w * static_cast<float>(row_src[in_idx + 1]);
                b_acc += w * static_cast<float>(row_src[in_idx + 2]);
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r_acc;
            row_inter[out_idx + 1] = g_acc;
            row_inter[out_idx + 2] = b_acc;
        }

        // Clamped boundary pixels: Right margin
        for (int x = right_start; x < width; ++x) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int clamped_x = clampCoord(x + k, width);
                const float w = kernel[k + radius];
                const size_t in_idx = static_cast<size_t>(clamped_x) * 3;
                r_acc += w * static_cast<float>(row_src[in_idx + 0]);
                g_acc += w * static_cast<float>(row_src[in_idx + 1]);
                b_acc += w * static_cast<float>(row_src[in_idx + 2]);
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r_acc;
            row_inter[out_idx + 1] = g_acc;
            row_inter[out_idx + 2] = b_acc;
        }
    }
}

PF_AVX2_TARGET
static void gaussianBlurAVX2Vertical(
    const float* intermediate_buffer,
    uint8_t* dst,
    int width,
    int height,
    const std::vector<float>& kernel
) {
    const int k_size = static_cast<int>(kernel.size());
    const int radius = k_size / 2;
    const size_t row_floats = static_cast<size_t>(width) * 3;
    const size_t aligned_floats = row_floats - (row_floats % 8);

    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255  = _mm256_set1_ps(255.0f);

    for (int y = 0; y < height; ++y) {
        uint8_t* const row_dst = dst + (static_cast<size_t>(y) * row_floats);

        // Vectorized row combination: 8 contiguous floats per instruction
        for (size_t col = 0; col < aligned_floats; col += 8) {
            __m256 acc = _mm256_setzero_ps();

            for (int k = -radius; k <= radius; ++k) {
                const int clamped_y = clampCoord(y + k, height);
                const float* const k_row = intermediate_buffer + (static_cast<size_t>(clamped_y) * row_floats);
                const __m256 w = _mm256_set1_ps(kernel[k + radius]);
                const __m256 v = _mm256_loadu_ps(k_row + col);
                acc = _mm256_fmadd_ps(v, w, acc);
            }

            // Rounding and clamping to [0, 255]
            acc = _mm256_add_ps(acc, v_half);
            acc = _mm256_min_ps(_mm256_max_ps(acc, v_zero), v_255);

            const __m256i i32 = _mm256_cvttps_epi32(acc);
            const __m128i lo = _mm256_castsi256_si128(i32);
            const __m128i hi = _mm256_extracti128_si256(i32, 1);
            const __m128i p16 = _mm_packus_epi32(lo, hi);
            const __m128i p8  = _mm_packus_epi16(p16, p16);

            uint64_t out_val;
            _mm_storel_epi64(reinterpret_cast<__m128i*>(&out_val), p8);
            std::memcpy(row_dst + col, &out_val, sizeof(out_val));
        }

        // Remainder tail for row y
        for (size_t col = aligned_floats; col < row_floats; ++col) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int clamped_y = clampCoord(y + k, height);
                acc += kernel[k + radius] * intermediate_buffer[(static_cast<size_t>(clamped_y) * row_floats) + col];
            }
            row_dst[col] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(acc))));
        }
    }
}
#endif

void gaussianBlurAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
) {
    if (!isAVX2Supported()) {
        gaussianBlurScalarKernel(src, dst, intermediate_buffer, width, height, kernel);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    gaussianBlurAVX2Horizontal(src, intermediate_buffer, width, height, kernel);
    gaussianBlurAVX2Vertical(intermediate_buffer, dst, width, height, kernel);
#else
    gaussianBlurScalarKernel(src, dst, intermediate_buffer, width, height, kernel);
#endif
}

// ── Pass-Distinguished Timed Routines (for Benchmarking) ────────────────────

GaussianPassTimings benchmarkGaussianBlurScalar(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
) {
    GaussianPassTimings timings;
    const int k_size = static_cast<int>(kernel.size());
    const int radius = k_size / 2;
    const size_t stride = static_cast<size_t>(width) * 3;

    // Horizontal pass
    const double t0 = getMonotonicTimeMs();
    for (int y = 0; y < height; ++y) {
        const uint8_t* const row_src = src + (static_cast<size_t>(y) * stride);
        float* const row_inter = intermediate_buffer + (static_cast<size_t>(y) * stride);
        for (int x = 0; x < width; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int cx = clampCoord(x + k, width);
                const float w = kernel[k + radius];
                const size_t idx = static_cast<size_t>(cx) * 3;
                r += w * static_cast<float>(row_src[idx + 0]);
                g += w * static_cast<float>(row_src[idx + 1]);
                b += w * static_cast<float>(row_src[idx + 2]);
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_inter[out_idx + 0] = r;
            row_inter[out_idx + 1] = g;
            row_inter[out_idx + 2] = b;
        }
    }
    const double t1 = getMonotonicTimeMs();
    timings.horizontal_ms = t1 - t0;

    // Vertical pass
    const double t2 = getMonotonicTimeMs();
    for (int y = 0; y < height; ++y) {
        uint8_t* const row_dst = dst + (static_cast<size_t>(y) * stride);
        for (int x = 0; x < width; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                const int cy = clampCoord(y + k, height);
                const float w = kernel[k + radius];
                const float* const k_inter = intermediate_buffer + (static_cast<size_t>(cy) * stride);
                const size_t idx = static_cast<size_t>(x) * 3;
                r += w * k_inter[idx + 0];
                g += w * k_inter[idx + 1];
                b += w * k_inter[idx + 2];
            }
            const size_t out_idx = static_cast<size_t>(x) * 3;
            row_dst[out_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(r))));
            row_dst[out_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(g))));
            row_dst[out_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(b))));
        }
    }
    const double t3 = getMonotonicTimeMs();
    timings.vertical_ms = t3 - t2;
    timings.total_ms = timings.horizontal_ms + timings.vertical_ms;
    return timings;
}

GaussianPassTimings benchmarkGaussianBlurAVX2(
    const uint8_t* src,
    uint8_t* dst,
    float* intermediate_buffer,
    int width,
    int height,
    const std::vector<float>& kernel
) {
#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    if (!isAVX2Supported()) {
        return benchmarkGaussianBlurScalar(src, dst, intermediate_buffer, width, height, kernel);
    }
    GaussianPassTimings timings;
    const double t0 = getMonotonicTimeMs();
    gaussianBlurAVX2Horizontal(src, intermediate_buffer, width, height, kernel);
    const double t1 = getMonotonicTimeMs();
    timings.horizontal_ms = t1 - t0;

    const double t2 = getMonotonicTimeMs();
    gaussianBlurAVX2Vertical(intermediate_buffer, dst, width, height, kernel);
    const double t3 = getMonotonicTimeMs();
    timings.vertical_ms = t3 - t2;

    timings.total_ms = timings.horizontal_ms + timings.vertical_ms;
    return timings;
#else
    return benchmarkGaussianBlurScalar(src, dst, intermediate_buffer, width, height, kernel);
#endif
}

// ── Sharpening: Scalar Reference ────────────────────────────────────────────

void sharpenScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height
) {
    if (width <= 0 || height <= 0 || src == nullptr || dst == nullptr) {
        throw std::invalid_argument("Invalid buffer or dimension in sharpenScalarKernel");
    }

    const size_t stride = static_cast<size_t>(width) * 3;

    for (int y = 0; y < height; ++y) {
        const int y_prev = clampCoord(y - 1, height);
        const int y_next = clampCoord(y + 1, height);

        const uint8_t* const row_c = src + (static_cast<size_t>(y) * stride);
        const uint8_t* const row_u = src + (static_cast<size_t>(y_prev) * stride);
        const uint8_t* const row_d = src + (static_cast<size_t>(y_next) * stride);
        uint8_t* const row_out     = dst + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            const int x_prev = clampCoord(x - 1, width);
            const int x_next = clampCoord(x + 1, width);

            for (int c = 0; c < 3; ++c) {
                const float center = static_cast<float>(row_c[static_cast<size_t>(x) * 3 + c]);
                const float up     = static_cast<float>(row_u[static_cast<size_t>(x) * 3 + c]);
                const float down   = static_cast<float>(row_d[static_cast<size_t>(x) * 3 + c]);
                const float left   = static_cast<float>(row_c[static_cast<size_t>(x_prev) * 3 + c]);
                const float right  = static_cast<float>(row_c[static_cast<size_t>(x_next) * 3 + c]);

                const float val = 5.0f * center - up - down - left - right;
                row_out[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, std::round(val)))
                );
            }
        }
    }
}

// ── Sharpening: OpenMP Implementation ───────────────────────────────────────

void sharpenOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int num_threads
) {
#if !defined(_OPENMP)
    (void)num_threads;
    sharpenScalarKernel(src, dst, width, height);
#else
    if (width <= 0 || height <= 0 || src == nullptr || dst == nullptr) {
        throw std::invalid_argument("Invalid buffer or dimension in sharpenOpenMPKernel");
    }

    const size_t stride = static_cast<size_t>(width) * 3;
    const int threads = (num_threads > 0) ? num_threads : getNumThreads();

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < height; ++y) {
        const int y_prev = clampCoord(y - 1, height);
        const int y_next = clampCoord(y + 1, height);

        const uint8_t* const row_c = src + (static_cast<size_t>(y) * stride);
        const uint8_t* const row_u = src + (static_cast<size_t>(y_prev) * stride);
        const uint8_t* const row_d = src + (static_cast<size_t>(y_next) * stride);
        uint8_t* const row_out     = dst + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            const int x_prev = clampCoord(x - 1, width);
            const int x_next = clampCoord(x + 1, width);

            for (int c = 0; c < 3; ++c) {
                const float center = static_cast<float>(row_c[static_cast<size_t>(x) * 3 + c]);
                const float up     = static_cast<float>(row_u[static_cast<size_t>(x) * 3 + c]);
                const float down   = static_cast<float>(row_d[static_cast<size_t>(x) * 3 + c]);
                const float left   = static_cast<float>(row_c[static_cast<size_t>(x_prev) * 3 + c]);
                const float right  = static_cast<float>(row_c[static_cast<size_t>(x_next) * 3 + c]);

                const float val = 5.0f * center - up - down - left - right;
                row_out[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, std::round(val)))
                );
            }
        }
    }
#endif
}

// ── Sharpening: AVX2 SIMD Implementation ────────────────────────────────────

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))

PF_AVX2_TARGET
static void sharpenAVX2KernelImpl(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height
) {
    const size_t stride = static_cast<size_t>(width) * 3;

    // Process top border row (y = 0) with scalar boundary handling
    for (int y : { 0, height - 1 }) {
        if (y < 0 || y >= height) continue;
        const int y_prev = clampCoord(y - 1, height);
        const int y_next = clampCoord(y + 1, height);
        const uint8_t* const row_c = src + (static_cast<size_t>(y) * stride);
        const uint8_t* const row_u = src + (static_cast<size_t>(y_prev) * stride);
        const uint8_t* const row_d = src + (static_cast<size_t>(y_next) * stride);
        uint8_t* const row_out     = dst + (static_cast<size_t>(y) * stride);

        for (int x = 0; x < width; ++x) {
            const int x_prev = clampCoord(x - 1, width);
            const int x_next = clampCoord(x + 1, width);
            for (int c = 0; c < 3; ++c) {
                const float center = static_cast<float>(row_c[static_cast<size_t>(x) * 3 + c]);
                const float up     = static_cast<float>(row_u[static_cast<size_t>(x) * 3 + c]);
                const float down   = static_cast<float>(row_d[static_cast<size_t>(x) * 3 + c]);
                const float left   = static_cast<float>(row_c[static_cast<size_t>(x_prev) * 3 + c]);
                const float right  = static_cast<float>(row_c[static_cast<size_t>(x_next) * 3 + c]);
                const float val = 5.0f * center - up - down - left - right;
                row_out[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(
                    std::min(255.0f, std::max(0.0f, std::round(val)))
                );
            }
        }
    }

    // Process interior rows (1 <= y < height - 1)
    const __m256 v_five = _mm256_set1_ps(5.0f);
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255  = _mm256_set1_ps(255.0f);

    for (int y = 1; y < height - 1; ++y) {
        const uint8_t* const row_c = src + (static_cast<size_t>(y) * stride);
        const uint8_t* const row_u = src + (static_cast<size_t>(y - 1) * stride);
        const uint8_t* const row_d = src + (static_cast<size_t>(y + 1) * stride);
        uint8_t* const row_out     = dst + (static_cast<size_t>(y) * stride);

        // Leftmost pixel (x = 0) with clamping
        {
            for (int c = 0; c < 3; ++c) {
                const float center = static_cast<float>(row_c[c]);
                const float up     = static_cast<float>(row_u[c]);
                const float down   = static_cast<float>(row_d[c]);
                const float left   = center; // clamp x-1 to 0
                const float right  = (width > 1) ? static_cast<float>(row_c[3 + c]) : center;
                const float val    = 5.0f * center - up - down - left - right;
                row_out[c]         = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
            }
        }

        // Interior pixels: 1 <= x < width - 1
        // Each pixel has 3 bytes. We vectorize contiguous channels:
        const size_t interior_start_byte = 3; // x = 1
        const size_t interior_end_byte   = (width > 1) ? static_cast<size_t>(width - 1) * 3 : 0;
        const size_t total_row_bytes     = static_cast<size_t>(width) * 3;

        // Ensure b + 11 <= width * 3 (so r_r = load 8 bytes at b + 3 never reads past width * 3)
        // and b + 8 <= interior_end_byte (so out_val writes 8 bytes strictly within the interior)
        size_t b = interior_start_byte;
        if (total_row_bytes >= 11 && interior_end_byte >= 8) {
            const size_t max_vec_b = std::min(total_row_bytes - 11, interior_end_byte - 8);
            for (; b <= max_vec_b; b += 8) {
                // Load 8 contiguous bytes of center, up, down, left (b - 3), right (b + 3)
                const __m128i r_c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_c + b));
                const __m128i r_u = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_u + b));
                const __m128i r_d = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_d + b));
                const __m128i r_l = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_c + b - 3));
                const __m128i r_r = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_c + b + 3));

                const __m256 v_c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_c));
                const __m256 v_u = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_u));
                const __m256 v_d = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_d));
                const __m256 v_l = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_l));
                const __m256 v_r = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_r));

                // 5 * center - up - down - left - right
                __m256 res = _mm256_fmadd_ps(v_c, v_five, _mm256_sub_ps(_mm256_setzero_ps(), v_u));
                res = _mm256_sub_ps(res, v_d);
                res = _mm256_sub_ps(res, v_l);
                res = _mm256_sub_ps(res, v_r);

                res = _mm256_add_ps(res, v_half);
                res = _mm256_min_ps(_mm256_max_ps(res, v_zero), v_255);

                const __m256i i32 = _mm256_cvttps_epi32(res);
                const __m128i lo = _mm256_castsi256_si128(i32);
                const __m128i hi = _mm256_extracti128_si256(i32, 1);
                const __m128i p16 = _mm_packus_epi32(lo, hi);
                const __m128i p8  = _mm_packus_epi16(p16, p16);

                uint64_t out_val;
                _mm_storel_epi64(reinterpret_cast<__m128i*>(&out_val), p8);
                std::memcpy(row_out + b, &out_val, sizeof(out_val));
            }
        }

        // Remainder scalar tail for interior
        for (; b < interior_end_byte; ++b) {
            const float center = static_cast<float>(row_c[b]);
            const float up     = static_cast<float>(row_u[b]);
            const float down   = static_cast<float>(row_d[b]);
            const float left   = static_cast<float>(row_c[b - 3]);
            const float right  = static_cast<float>(row_c[b + 3]);
            const float val    = 5.0f * center - up - down - left - right;
            row_out[b]         = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
        }

        // Rightmost pixel (x = width - 1) with clamping
        if (width > 1) {
            const size_t last_idx = static_cast<size_t>(width - 1) * 3;
            for (int c = 0; c < 3; ++c) {
                const float center = static_cast<float>(row_c[last_idx + c]);
                const float up     = static_cast<float>(row_u[last_idx + c]);
                const float down   = static_cast<float>(row_d[last_idx + c]);
                const float left   = static_cast<float>(row_c[last_idx - 3 + c]);
                const float right  = center; // clamp x+1 to width - 1
                const float val    = 5.0f * center - up - down - left - right;
                row_out[last_idx + c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
            }
        }
    }
}
#endif

void sharpenAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height
) {
    if (!isAVX2Supported()) {
        sharpenScalarKernel(src, dst, width, height);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    sharpenAVX2KernelImpl(src, dst, width, height);
#else
    sharpenScalarKernel(src, dst, width, height);
#endif
}

// ── Image Object High-Level APIs ───────────────────────────────────────────

Image gaussianBlurScalar(const Image& input, int kernel_size, float sigma) {
    input.validateRGB();
    const auto kernel = generateGaussianKernel1D(kernel_size, sigma);

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    std::vector<float> intermediate(static_cast<size_t>(input.width) * input.height * input.channels);

    gaussianBlurScalarKernel(input.data.data(), output.data.data(), intermediate.data(),
                             input.width, input.height, kernel);
    return output;
}

Image gaussianBlurOpenMP(const Image& input, int kernel_size, float sigma, int num_threads) {
    input.validateRGB();
    const auto kernel = generateGaussianKernel1D(kernel_size, sigma);

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    std::vector<float> intermediate(static_cast<size_t>(input.width) * input.height * input.channels);

    gaussianBlurOpenMPKernel(input.data.data(), output.data.data(), intermediate.data(),
                             input.width, input.height, kernel, num_threads);
    return output;
}

Image gaussianBlurAVX2(const Image& input, int kernel_size, float sigma) {
    input.validateRGB();
    const auto kernel = generateGaussianKernel1D(kernel_size, sigma);

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    std::vector<float> intermediate(static_cast<size_t>(input.width) * input.height * input.channels);

    gaussianBlurAVX2Kernel(input.data.data(), output.data.data(), intermediate.data(),
                           input.width, input.height, kernel);
    return output;
}

Image gaussianBlur(const Image& input, int kernel_size, float sigma, ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::SCALAR:
            return gaussianBlurScalar(input, kernel_size, sigma);
        case ExecutionMode::OPENMP:
            return gaussianBlurOpenMP(input, kernel_size, sigma);
        case ExecutionMode::AVX2:
            return gaussianBlurAVX2(input, kernel_size, sigma);
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                return gaussianBlurScalar(input, kernel_size, sigma);
            }
            if (isAVX2Supported()) {
                return gaussianBlurAVX2(input, kernel_size, sigma);
            }
            if (isOpenMPSupported()) {
                return gaussianBlurOpenMP(input, kernel_size, sigma);
            }
            return gaussianBlurScalar(input, kernel_size, sigma);
    }
}

Image sharpenScalar(const Image& input) {
    input.validateRGB();
    Image output(input.width, input.height, input.channels, DataType::UINT8);
    sharpenScalarKernel(input.data.data(), output.data.data(), input.width, input.height);
    return output;
}

Image sharpenOpenMP(const Image& input, int num_threads) {
    input.validateRGB();
    Image output(input.width, input.height, input.channels, DataType::UINT8);
    sharpenOpenMPKernel(input.data.data(), output.data.data(), input.width, input.height, num_threads);
    return output;
}

Image sharpenAVX2(const Image& input) {
    input.validateRGB();
    Image output(input.width, input.height, input.channels, DataType::UINT8);
    sharpenAVX2Kernel(input.data.data(), output.data.data(), input.width, input.height);
    return output;
}

Image sharpen(const Image& input, ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::SCALAR:
            return sharpenScalar(input);
        case ExecutionMode::OPENMP:
            return sharpenOpenMP(input);
        case ExecutionMode::AVX2:
            return sharpenAVX2(input);
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                return sharpenScalar(input);
            }
            if (isAVX2Supported()) {
                return sharpenAVX2(input);
            }
            if (isOpenMPSupported()) {
                return sharpenOpenMP(input);
            }
            return sharpenScalar(input);
    }
}

} // namespace pixelforge

