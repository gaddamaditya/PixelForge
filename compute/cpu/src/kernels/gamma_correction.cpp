#include "kernels/gamma_correction.h"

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

inline void validateGamma(float gamma) {
    if (std::isnan(gamma) || std::isinf(gamma) || gamma <= 0.0f) {
        throw std::invalid_argument(
            "Gamma value must be strictly positive (> 0.0): got " + std::to_string(gamma)
        );
    }
}

} // namespace

// ── Raw Buffer Kernels ──────────────────────────────────────────────────────

void gammaCorrectionScalarKernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma) {
    validateGamma(gamma);

    // Fast-path for identity transformation (gamma == 1.0)
    if (gamma == 1.0f) {
        std::memcpy(dst, src, total_elements);
        return;
    }

    constexpr float inv255 = 1.0f / 255.0f;

    for (size_t i = 0; i < total_elements; ++i) {
        const float norm = static_cast<float>(src[i]) * inv255;
        const float val = 255.0f * std::pow(norm, gamma);
        dst[i] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
    }
}

void gammaCorrectionOpenMPKernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma, int num_threads) {
    validateGamma(gamma);

#if !defined(_OPENMP)
    (void)num_threads;
    gammaCorrectionScalarKernel(src, dst, total_elements, gamma);
#else
    if (gamma == 1.0f) {
        std::memcpy(dst, src, total_elements);
        return;
    }

    constexpr float inv255 = 1.0f / 255.0f;
    const int threads = (num_threads > 0) ? num_threads : getNumThreads();

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < total_elements; ++i) {
        const float norm = static_cast<float>(src[i]) * inv255;
        const float val = 255.0f * std::pow(norm, gamma);
        dst[i] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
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
static void gammaCorrectionAVX2KernelImpl(
    const uint8_t* src,
    uint8_t* dst,
    size_t total_elements,
    float gamma
) {
    if (gamma == 1.0f) {
        std::memcpy(dst, src, total_elements);
        return;
    }

    const size_t simd_width = 8;
    const size_t aligned_count = total_elements - (total_elements % simd_width);

    const __m256 v_inv255    = _mm256_set1_ps(1.0f / 255.0f);
    const __m256 v_gamma     = _mm256_set1_ps(gamma);
    const __m256 v_255       = _mm256_set1_ps(255.0f);
    const __m256 v_half      = _mm256_set1_ps(0.5f);
    const __m256 v_zero      = _mm256_setzero_ps();
    const __m256 v_sqrt2     = _mm256_set1_ps(1.414213562373095f);
    const __m256 v_half_flt  = _mm256_set1_ps(0.5f);
    const __m256 v_one_flt   = _mm256_set1_ps(1.0f);
    const __m256 v_ln2_scale = _mm256_set1_ps(1.4426950408889634f); // 1 / ln(2)
    const __m256 v_ln2_hi    = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo    = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 v_ln2       = _mm256_set1_ps(0.69314718056f);

    for (size_t i = 0; i < aligned_count; i += simd_width) {
        // 1. Load 8 bytes (64 bits) directly from memory
        const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));

        // 2. Zero-extend low 8 unsigned bytes to 8 32-bit signed integers
        const __m256i i32 = _mm256_cvtepu8_epi32(raw8);

        // 3. Convert to 32-bit floating point numbers
        const __m256 x_int = _mm256_cvtepi32_ps(i32);

        // Mask elements that are > 0 (x = 0 produces 0^gamma = 0)
        const __m256 zero_mask = _mm256_cmp_ps(x_int, v_zero, _CMP_GT_OQ);

        // Normalize to [0.0, 1.0]
        __m256 x_norm = _mm256_mul_ps(x_int, v_inv255);
        x_norm = _mm256_max_ps(x_norm, _mm256_set1_ps(1e-12f));

        // 4. Vector Logarithm: ln(x) using IEEE 754 mantissa/exponent extraction
        const __m256i bits = _mm256_castps_si256(x_norm);
        const __m256i exp_bits = _mm256_srli_epi32(bits, 23);
        const __m256i e_int = _mm256_sub_epi32(exp_bits, _mm256_set1_epi32(127));
        __m256 e = _mm256_cvtepi32_ps(e_int);

        __m256i m_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff));
        m_bits = _mm256_or_si256(m_bits, _mm256_set1_epi32(0x3f800000));
        __m256 m = _mm256_castsi256_ps(m_bits);

        const __m256 sqrt2_mask = _mm256_cmp_ps(m, v_sqrt2, _CMP_GT_OQ);
        m = _mm256_blendv_ps(m, _mm256_mul_ps(m, v_half_flt), sqrt2_mask);
        e = _mm256_blendv_ps(e, _mm256_add_ps(e, v_one_flt), sqrt2_mask);

        const __m256 z = _mm256_sub_ps(m, v_one_flt);

        // Minimax polynomial approximation for ln(1+z)
        __m256 y = _mm256_set1_ps(0.14285714f);
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.16666667f));
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.20000000f));
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.25000000f));
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.33333331f));
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(-0.49999994f));
        y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(0.99999997f));
        y = _mm256_mul_ps(y, z);
        const __m256 ln_x = _mm256_fmadd_ps(e, v_ln2, y);

        // 5. Multiply by gamma: w = gamma * ln(x)
        const __m256 w = _mm256_mul_ps(ln_x, v_gamma);

        // 6. Vector Exponential: exp(w) with Cody-Waite range reduction
        const __m256 k_flt = _mm256_round_ps(
            _mm256_mul_ps(w, v_ln2_scale),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
        );
        __m256 r = _mm256_fnmadd_ps(k_flt, v_ln2_hi, w);
        r = _mm256_fnmadd_ps(k_flt, v_ln2_lo, r);

        __m256 p = _mm256_set1_ps(0.001388888888888889f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333333333333333f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666666666666664f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666666666666666f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
        p = _mm256_fmadd_ps(p, r, v_one_flt);
        p = _mm256_fmadd_ps(p, r, v_one_flt);

        const __m256i k_int = _mm256_add_epi32(_mm256_cvtps_epi32(k_flt), _mm256_set1_epi32(127));
        const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(k_int, 23));
        const __m256 exp_w = _mm256_mul_ps(p, scale);

        // 7. Scale by 255.0, blend 0 inputs, round, and clamp to [0, 255]
        __m256 out_flt = _mm256_mul_ps(exp_w, v_255);
        out_flt = _mm256_blendv_ps(v_zero, out_flt, zero_mask);
        out_flt = _mm256_add_ps(out_flt, v_half);
        out_flt = _mm256_min_ps(_mm256_max_ps(out_flt, v_zero), v_255);

        // 8. Convert to integer and pack 8 32-bit values into 8 uint8 bytes
        const __m256i out_i32 = _mm256_cvttps_epi32(out_flt);
        const __m128i lo = _mm256_castsi256_si128(out_i32);
        const __m128i hi = _mm256_extracti128_si256(out_i32, 1);
        const __m128i packed16 = _mm_packus_epi32(lo, hi);
        const __m128i packed8  = _mm_packus_epi16(packed16, packed16);

        // 9. Store 8 output bytes directly
        uint64_t out_val;
        _mm_storel_epi64(reinterpret_cast<__m128i*>(&out_val), packed8);
        std::memcpy(dst + i, &out_val, sizeof(out_val));
    }

    // Scalar tail for remainder elements (< 8)
    constexpr float inv255 = 1.0f / 255.0f;
    for (size_t i = aligned_count; i < total_elements; ++i) {
        const float norm = static_cast<float>(src[i]) * inv255;
        const float val = 255.0f * std::pow(norm, gamma);
        dst[i] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::round(val))));
    }
}
#endif

void gammaCorrectionAVX2Kernel(const uint8_t* src, uint8_t* dst, size_t total_elements, float gamma) {
    validateGamma(gamma);

    if (!isAVX2Supported()) {
        gammaCorrectionScalarKernel(src, dst, total_elements, gamma);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    gammaCorrectionAVX2KernelImpl(src, dst, total_elements, gamma);
#else
    gammaCorrectionScalarKernel(src, dst, total_elements, gamma);
#endif
}

// ── Image Object APIs ───────────────────────────────────────────────────────

Image gammaCorrectionScalar(const Image& input, float gamma) {
    validateGamma(gamma);
    input.validateRGB();

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    gammaCorrectionScalarKernel(input.data.data(), output.data.data(), input.data.size(), gamma);
    return output;
}

Image gammaCorrectionOpenMP(const Image& input, float gamma, int num_threads) {
    validateGamma(gamma);
    input.validateRGB();

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    gammaCorrectionOpenMPKernel(input.data.data(), output.data.data(), input.data.size(), gamma, num_threads);
    return output;
}

Image gammaCorrectionAVX2(const Image& input, float gamma) {
    validateGamma(gamma);
    input.validateRGB();

    Image output(input.width, input.height, input.channels, DataType::UINT8);
    gammaCorrectionAVX2Kernel(input.data.data(), output.data.data(), input.data.size(), gamma);
    return output;
}

Image gammaCorrection(const Image& input, float gamma, ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::SCALAR:
            return gammaCorrectionScalar(input, gamma);
        case ExecutionMode::OPENMP:
            return gammaCorrectionOpenMP(input, gamma);
        case ExecutionMode::AVX2:
            return gammaCorrectionAVX2(input, gamma);
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                return gammaCorrectionScalar(input, gamma);
            }
            if (isAVX2Supported()) {
                return gammaCorrectionAVX2(input, gamma);
            }
            if (isOpenMPSupported()) {
                return gammaCorrectionOpenMP(input, gamma);
            }
            return gammaCorrectionScalar(input, gamma);
    }
}

} // namespace pixelforge

