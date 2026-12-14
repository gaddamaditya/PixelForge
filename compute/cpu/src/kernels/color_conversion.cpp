#include "kernels/color_conversion.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>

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
    static int g_configured_threads = 0; // 0 = default (omp_get_max_threads)
}

// ── Hardware Capabilities & Thread Configuration ───────────────────────────

bool isAVX2Supported() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #if defined(_MSC_VER)
    int cpuInfo[4];
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] < 7) return false;
    __cpuid(cpuInfo, 1);
    if ((cpuInfo[2] & (1 << 27)) == 0) return false; // OSXSAVE
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) return false; // XMM (bit 1) and YMM (bit 2) state enabled by OS
    __cpuidex(cpuInfo, 7, 0);
    return (cpuInfo[1] & (1 << 5)) != 0; // AVX2
  #else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return false;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    // Check OSXSAVE (leaf 1, ECX bit 27)
    if ((ecx & (1 << 27)) == 0) {
        return false;
    }
    // Check XCR0 (XMM and YMM state enabled by OS)
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6) != 0x6) {
        return false;
    }
    // Check AVX2 (leaf 7 subleaf 0, EBX bit 5)
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ebx & (1 << 5)) != 0;
  #endif
#else
    return false;
#endif
}

bool isForceScalarRequested() {
    static const bool force = []() {
        const char* env = std::getenv("PIXELFORGE_FORCE_SCALAR");
        if (env == nullptr) return false;
        return (std::strcmp(env, "1") == 0 ||
                std::strcmp(env, "true") == 0 ||
                std::strcmp(env, "TRUE") == 0 ||
                std::strcmp(env, "yes") == 0 ||
                std::strcmp(env, "YES") == 0);
    }();
    return force;
}

bool isOpenMPSupported() {
#if defined(_OPENMP)
    return true;
#else
    return false;
#endif
}

void setNumThreads(int num_threads) {
    if (num_threads > 0) {
        g_configured_threads = num_threads;
#if defined(_OPENMP)
        omp_set_num_threads(num_threads);
#endif
    } else {
        g_configured_threads = 0;
#if defined(_OPENMP)
        omp_set_num_threads(omp_get_num_procs());
#endif
    }
}

int getNumThreads() {
#if defined(_OPENMP)
    if (g_configured_threads > 0) {
        return g_configured_threads;
    }
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int getMaxThreads() {
#if defined(_OPENMP)
    return omp_get_num_procs();
#else
    return 1;
#endif
}

// ── Raw Buffer Kernels ──────────────────────────────────────────────────────

void rgbToGrayscaleScalarKernel(const uint8_t* src, uint8_t* dst, size_t total_pixels) {
    constexpr float cR = 0.299f;
    constexpr float cG = 0.587f;
    constexpr float cB = 0.114f;

    for (size_t i = 0; i < total_pixels; ++i) {
        const size_t in_idx = i * 3;
        const float y = cR * static_cast<float>(src[in_idx]) +
                        cG * static_cast<float>(src[in_idx + 1]) +
                        cB * static_cast<float>(src[in_idx + 2]) + 0.5f;
        dst[i] = static_cast<uint8_t>(y);
    }
}

void rgbToGrayscaleOpenMPKernel(const uint8_t* src, uint8_t* dst, size_t total_pixels, int num_threads) {
#if !defined(_OPENMP)
    (void)num_threads;
    rgbToGrayscaleScalarKernel(src, dst, total_pixels);
#else
    constexpr float cR = 0.299f;
    constexpr float cG = 0.587f;
    constexpr float cB = 0.114f;

    const int threads = (num_threads > 0) ? num_threads : getNumThreads();

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < total_pixels; ++i) {
        const size_t in_idx = i * 3;
        const float y = cR * static_cast<float>(src[in_idx]) +
                        cG * static_cast<float>(src[in_idx + 1]) +
                        cB * static_cast<float>(src[in_idx + 2]) + 0.5f;
        dst[i] = static_cast<uint8_t>(y);
    }
#endif
}

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
  #if defined(__GNUC__) || defined(__clang__)
    #define PF_AVX2_TARGET __attribute__((target("avx2,fma")))
  #else
    #define PF_AVX2_TARGET
  #endif

PF_AVX2_TARGET
static void rgbToGrayscaleAVX2KernelImpl(
    const uint8_t* src,
    uint8_t* dst,
    size_t total_pixels
) {
    constexpr float cR = 0.299f;
    constexpr float cG = 0.587f;
    constexpr float cB = 0.114f;

    const size_t simd_width = 8;
    const size_t aligned_count = total_pixels - (total_pixels % simd_width);

    const __m256 wR = _mm256_set1_ps(cR);
    const __m256 wG = _mm256_set1_ps(cG);
    const __m256 wB = _mm256_set1_ps(cB);
    const __m256 half = _mm256_set1_ps(0.5f);

    // Shuffle masks to deinterleave 24 bytes (8 RGB pixels) into R, G, B
    // v0 contains bytes 0..15 from src:
    //   [0]=R0, [1]=G0, [2]=B0, [3]=R1, [4]=G1, [5]=B1, [6]=R2, [7]=G2,
    //   [8]=B2, [9]=R3, [10]=G3, [11]=B3, [12]=R4, [13]=G4, [14]=B4, [15]=R5
    // v1 contains bytes 16..23 from src:
    //   [0]=G5, [1]=B5, [2]=R6, [3]=G6, [4]=B6, [5]=R7, [6]=G7, [7]=B7
    // Negative values (-1 / 0x80) in shuffle mask produce zero in that byte.
    const __m128i maskR0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i maskR1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, -1, -1, -1, -1, -1, -1, -1, -1);

    const __m128i maskG0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i maskG1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, -1, -1, -1, -1, -1, -1, -1, -1);

    const __m128i maskB0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i maskB1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1);

    for (size_t i = 0; i < aligned_count; i += simd_width) {
        const size_t in_idx = i * 3;

        // Load 24 contiguous bytes directly into vector registers (zero stack memory traffic)
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + in_idx));
        const __m128i v1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + in_idx + 16));

        // Deinterleave RGB channels across register lanes
        const __m128i r8 = _mm_or_si128(_mm_shuffle_epi8(v0, maskR0), _mm_shuffle_epi8(v1, maskR1));
        const __m128i g8 = _mm_or_si128(_mm_shuffle_epi8(v0, maskG0), _mm_shuffle_epi8(v1, maskG1));
        const __m128i b8 = _mm_or_si128(_mm_shuffle_epi8(v0, maskB0), _mm_shuffle_epi8(v1, maskB1));

        // Convert low 8 bytes into 8 32-bit floats
        const __m256 r_vec = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r8));
        const __m256 g_vec = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
        const __m256 b_vec = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));

        // Luminance computation: Y = 0.299*R + 0.587*G + 0.114*B + 0.5
        const __m256 lum = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(r_vec, wR), _mm256_mul_ps(g_vec, wG)),
            _mm256_add_ps(_mm256_mul_ps(b_vec, wB), half)
        );

        // Convert to 32-bit integers with truncation
        const __m256i lum_i32 = _mm256_cvttps_epi32(lum);

        // Pack 8 32-bit integers into 8 8-bit unsigned integers
        const __m128i lo = _mm256_castsi256_si128(lum_i32);
        const __m128i hi = _mm256_extracti128_si256(lum_i32, 1);
        const __m128i packed16 = _mm_packus_epi32(lo, hi);
        const __m128i packed8  = _mm_packus_epi16(packed16, packed16);

        // Store 8 output bytes directly
#if defined(__x86_64__) || defined(_M_X64)
        const uint64_t out_val = static_cast<uint64_t>(_mm_cvtsi128_si64(packed8));
        std::memcpy(dst + i, &out_val, sizeof(out_val));
#else
        uint64_t out_val;
        _mm_storel_epi64(reinterpret_cast<__m128i*>(&out_val), packed8);
        std::memcpy(dst + i, &out_val, sizeof(out_val));
#endif
    }

    // Scalar tail for remaining pixels (< 8)
    for (size_t i = aligned_count; i < total_pixels; ++i) {
        const size_t in_idx = i * 3;
        const float y = cR * static_cast<float>(src[in_idx]) +
                        cG * static_cast<float>(src[in_idx + 1]) +
                        cB * static_cast<float>(src[in_idx + 2]) + 0.5f;
        dst[i] = static_cast<uint8_t>(y);
    }
}
#endif

void rgbToGrayscaleAVX2Kernel(const uint8_t* src, uint8_t* dst, size_t total_pixels) {
    if (!isAVX2Supported()) {
        rgbToGrayscaleScalarKernel(src, dst, total_pixels);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    rgbToGrayscaleAVX2KernelImpl(src, dst, total_pixels);
#else
    rgbToGrayscaleScalarKernel(src, dst, total_pixels);
#endif
}

// ── Image Object APIs ───────────────────────────────────────────────────────

Image rgbToGrayscaleScalar(const Image& input) {
    input.validateRGB();
    Image output(input.width, input.height, 1, DataType::UINT8);
    rgbToGrayscaleScalarKernel(input.data.data(), output.data.data(), input.totalPixels());
    return output;
}

Image rgbToGrayscaleOpenMP(const Image& input, int num_threads) {
    input.validateRGB();
    Image output(input.width, input.height, 1, DataType::UINT8);
    rgbToGrayscaleOpenMPKernel(input.data.data(), output.data.data(), input.totalPixels(), num_threads);
    return output;
}

Image rgbToGrayscaleAVX2(const Image& input) {
    input.validateRGB();
    Image output(input.width, input.height, 1, DataType::UINT8);
    rgbToGrayscaleAVX2Kernel(input.data.data(), output.data.data(), input.totalPixels());
    return output;
}

Image rgbToGrayscale(const Image& input, ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::SCALAR:
            return rgbToGrayscaleScalar(input);
        case ExecutionMode::OPENMP:
            return rgbToGrayscaleOpenMP(input);
        case ExecutionMode::AVX2:
            return rgbToGrayscaleAVX2(input);
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                return rgbToGrayscaleScalar(input);
            }
            if (isAVX2Supported()) {
                return rgbToGrayscaleAVX2(input);
            }
            if (isOpenMPSupported()) {
                return rgbToGrayscaleOpenMP(input);
            }
            return rgbToGrayscaleScalar(input);
    }
}

} // namespace pixelforge
