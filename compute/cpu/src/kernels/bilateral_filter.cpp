#include "kernels/bilateral_filter.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <vector>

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

void validateBilateralParameters(
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    if (width <= 0) {
        throw std::invalid_argument("Width must be positive: got " + std::to_string(width));
    }
    if (height <= 0) {
        throw std::invalid_argument("Height must be positive: got " + std::to_string(height));
    }
    if (channels != 1 && channels != 3) {
        throw std::invalid_argument("Channels must be 1 (grayscale) or 3 (RGB): got " + std::to_string(channels));
    }
    if (kernel_size <= 0 || kernel_size % 2 == 0) {
        throw std::invalid_argument(
            "Kernel size must be an odd positive integer: got " + std::to_string(kernel_size)
        );
    }
    if (std::isnan(sigma_spatial) || std::isinf(sigma_spatial) || sigma_spatial <= 0.0f) {
        throw std::invalid_argument(
            "Spatial sigma must be strictly positive: got " + std::to_string(sigma_spatial)
        );
    }
    if (std::isnan(sigma_range) || std::isinf(sigma_range) || sigma_range <= 0.0f) {
        throw std::invalid_argument(
            "Range sigma must be strictly positive: got " + std::to_string(sigma_range)
        );
    }
}

} // namespace

// ── Spatial Weights Precomputation ──────────────────────────────────────────

std::vector<float> computeSpatialWeights(int kernel_size, float sigma_spatial) {
    if (kernel_size <= 0 || kernel_size % 2 == 0) {
        throw std::invalid_argument("Kernel size must be an odd positive integer");
    }
    if (std::isnan(sigma_spatial) || std::isinf(sigma_spatial) || sigma_spatial <= 0.0f) {
        throw std::invalid_argument("Spatial sigma must be strictly positive");
    }

    const int radius = kernel_size / 2;
    const float two_sigma_s_sq = 2.0f * sigma_spatial * sigma_spatial;
    std::vector<float> weights(static_cast<size_t>(kernel_size) * kernel_size);

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const float dist_sq = static_cast<float>(dx * dx + dy * dy);
            weights[(dy + radius) * kernel_size + (dx + radius)] = std::exp(-dist_sq / two_sigma_s_sq);
        }
    }

    return weights;
}

// ── Scalar Reference Implementation ─────────────────────────────────────────

void bilateralFilterScalarKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    if (src == nullptr || dst == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to bilateralFilterScalarKernel");
    }
    validateBilateralParameters(width, height, channels, kernel_size, sigma_spatial, sigma_range);

    const int radius = kernel_size / 2;
    const auto spatial_weights = computeSpatialWeights(kernel_size, sigma_spatial);
    const float two_sigma_r_sq = 2.0f * sigma_range * sigma_range;
    const size_t stride = static_cast<size_t>(width) * channels;

    if (channels == 3) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t center_idx = static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
                const float rc = static_cast<float>(src[center_idx + 0]);
                const float gc = static_cast<float>(src[center_idx + 1]);
                const float bc = static_cast<float>(src[center_idx + 2]);

                float sum_w = 0.0f;
                float sum_r = 0.0f;
                float sum_g = 0.0f;
                float sum_b = 0.0f;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = clampCoord(y + dy, height);
                    const uint8_t* const row_n = src + static_cast<size_t>(ny) * stride;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int nx = clampCoord(x + dx, width);
                        const size_t neighbor_idx = static_cast<size_t>(nx) * 3;

                        const float rn = static_cast<float>(row_n[neighbor_idx + 0]);
                        const float gn = static_cast<float>(row_n[neighbor_idx + 1]);
                        const float bn = static_cast<float>(row_n[neighbor_idx + 2]);

                        const float dR = rn - rc;
                        const float dG = gn - gc;
                        const float dB = bn - bc;
                        const float color_dist_sq = dR * dR + dG * dG + dB * dB;

                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                        const float w = ws * wr;

                        sum_w += w;
                        sum_r += w * rn;
                        sum_g += w * gn;
                        sum_b += w * bn;
                    }
                }

                const float inv_w = 1.0f / sum_w;
                dst[center_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_r * inv_w + 0.5f)));
                dst[center_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_g * inv_w + 0.5f)));
                dst[center_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_b * inv_w + 0.5f)));
            }
        }
    } else { // channels == 1 (Grayscale)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t center_idx = static_cast<size_t>(y) * width + x;
                const float ic = static_cast<float>(src[center_idx]);

                float sum_w = 0.0f;
                float sum_val = 0.0f;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = clampCoord(y + dy, height);
                    const uint8_t* const row_n = src + static_cast<size_t>(ny) * width;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int nx = clampCoord(x + dx, width);
                        const float in = static_cast<float>(row_n[nx]);

                        const float dI = in - ic;
                        const float color_dist_sq = dI * dI;

                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                        const float w = ws * wr;

                        sum_w += w;
                        sum_val += w * in;
                    }
                }

                const float inv_w = 1.0f / sum_w;
                dst[center_idx] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_val * inv_w + 0.5f)));
            }
        }
    }
}

// ── OpenMP Implementation ───────────────────────────────────────────────────

void bilateralFilterOpenMPKernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    int num_threads
) {
#if !defined(_OPENMP)
    (void)num_threads;
    bilateralFilterScalarKernel(src, dst, width, height, channels, kernel_size, sigma_spatial, sigma_range);
#else
    if (src == nullptr || dst == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to bilateralFilterOpenMPKernel");
    }
    validateBilateralParameters(width, height, channels, kernel_size, sigma_spatial, sigma_range);

    const int radius = kernel_size / 2;
    const auto spatial_weights = computeSpatialWeights(kernel_size, sigma_spatial);
    const float two_sigma_r_sq = 2.0f * sigma_range * sigma_range;
    const size_t stride = static_cast<size_t>(width) * channels;
    const int threads = (num_threads > 0) ? num_threads : getNumThreads();

    if (channels == 3) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t center_idx = static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
                const float rc = static_cast<float>(src[center_idx + 0]);
                const float gc = static_cast<float>(src[center_idx + 1]);
                const float bc = static_cast<float>(src[center_idx + 2]);

                float sum_w = 0.0f;
                float sum_r = 0.0f;
                float sum_g = 0.0f;
                float sum_b = 0.0f;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = clampCoord(y + dy, height);
                    const uint8_t* const row_n = src + static_cast<size_t>(ny) * stride;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int nx = clampCoord(x + dx, width);
                        const size_t neighbor_idx = static_cast<size_t>(nx) * 3;

                        const float rn = static_cast<float>(row_n[neighbor_idx + 0]);
                        const float gn = static_cast<float>(row_n[neighbor_idx + 1]);
                        const float bn = static_cast<float>(row_n[neighbor_idx + 2]);

                        const float dR = rn - rc;
                        const float dG = gn - gc;
                        const float dB = bn - bc;
                        const float color_dist_sq = dR * dR + dG * dG + dB * dB;

                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                        const float w = ws * wr;

                        sum_w += w;
                        sum_r += w * rn;
                        sum_g += w * gn;
                        sum_b += w * bn;
                    }
                }

                const float inv_w = 1.0f / sum_w;
                dst[center_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_r * inv_w + 0.5f)));
                dst[center_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_g * inv_w + 0.5f)));
                dst[center_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_b * inv_w + 0.5f)));
            }
        }
    } else { // channels == 1
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t center_idx = static_cast<size_t>(y) * width + x;
                const float ic = static_cast<float>(src[center_idx]);

                float sum_w = 0.0f;
                float sum_val = 0.0f;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = clampCoord(y + dy, height);
                    const uint8_t* const row_n = src + static_cast<size_t>(ny) * width;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int nx = clampCoord(x + dx, width);
                        const float in = static_cast<float>(row_n[nx]);

                        const float dI = in - ic;
                        const float color_dist_sq = dI * dI;

                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                        const float w = ws * wr;

                        sum_w += w;
                        sum_val += w * in;
                    }
                }

                const float inv_w = 1.0f / sum_w;
                dst[center_idx] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_val * inv_w + 0.5f)));
            }
        }
    }
#endif
}

// ── AVX2 SIMD Implementation ────────────────────────────────────────────────

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
  #if defined(__GNUC__) || defined(__clang__)
    #define PF_AVX2_TARGET __attribute__((target("avx2,fma")))
  #else
    #define PF_AVX2_TARGET
  #endif

PF_AVX2_TARGET
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 v_ln2_scale = _mm256_set1_ps(1.4426950408889634f); // 1 / ln(2)
    const __m256 v_ln2_hi    = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo    = _mm256_set1_ps(1.4286068203094172e-6f);
    const __m256 v_one       = _mm256_set1_ps(1.0f);

    // Clamp x to avoid underflow / overflow in IEEE 754 float
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.336544f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.722839f));

    // Cody-Waite range reduction: k = round(x * (1/ln(2)))
    const __m256 k_flt = _mm256_round_ps(
        _mm256_mul_ps(x, v_ln2_scale),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m256 r = _mm256_fnmadd_ps(k_flt, v_ln2_hi, x);
    r = _mm256_fnmadd_ps(k_flt, v_ln2_lo, r);

    // Degree-6 Taylor polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
    __m256 p = _mm256_set1_ps(0.001388888888888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333333333333333f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666666666666664f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666666666666666f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);

    // Scale by 2^k via IEEE 754 exponent field
    const __m256i k_int = _mm256_add_epi32(_mm256_cvtps_epi32(k_flt), _mm256_set1_epi32(127));
    const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(k_int, 23));
    return _mm256_mul_ps(p, scale);
}

PF_AVX2_TARGET
static void bilateralFilterAVX2KernelImpl(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    const int radius = kernel_size / 2;
    const auto spatial_weights = computeSpatialWeights(kernel_size, sigma_spatial);
    const float two_sigma_r_sq = 2.0f * sigma_range * sigma_range;
    const float inv_two_sigma_r_sq_neg = -1.0f / two_sigma_r_sq;
    const __m256 v_range_scale = _mm256_set1_ps(inv_two_sigma_r_sq_neg);
    const size_t stride = static_cast<size_t>(width) * channels;

    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255  = _mm256_set1_ps(255.0f);
    const __m256 v_one  = _mm256_set1_ps(1.0f);

    // If image is too small to accommodate 8 interior SIMD pixels, fall back entirely to scalar
    if (width < (2 * radius + 8) || height < (2 * radius + 1)) {
        bilateralFilterScalarKernel(src, dst, width, height, channels, kernel_size, sigma_spatial, sigma_range);
        return;
    }

    if (channels == 3) {
        // Scalar helper for a single RGB pixel
        auto processPixelScalar = [&](int x, int y) {
            const size_t center_idx = static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
            const float rc = static_cast<float>(src[center_idx + 0]);
            const float gc = static_cast<float>(src[center_idx + 1]);
            const float bc = static_cast<float>(src[center_idx + 2]);

            float sum_w = 0.0f;
            float sum_r = 0.0f;
            float sum_g = 0.0f;
            float sum_b = 0.0f;

            for (int dy = -radius; dy <= radius; ++dy) {
                const int ny = clampCoord(y + dy, height);
                const uint8_t* const row_n = src + static_cast<size_t>(ny) * stride;

                for (int dx = -radius; dx <= radius; ++dx) {
                    const int nx = clampCoord(x + dx, width);
                    const size_t neighbor_idx = static_cast<size_t>(nx) * 3;

                    const float rn = static_cast<float>(row_n[neighbor_idx + 0]);
                    const float gn = static_cast<float>(row_n[neighbor_idx + 1]);
                    const float bn = static_cast<float>(row_n[neighbor_idx + 2]);

                    const float dR = rn - rc;
                    const float dG = gn - gc;
                    const float dB = bn - bc;
                    const float color_dist_sq = dR * dR + dG * dG + dB * dB;

                    const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                    const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                    const float w = ws * wr;

                    sum_w += w;
                    sum_r += w * rn;
                    sum_g += w * gn;
                    sum_b += w * bn;
                }
            }

            const float inv_w = 1.0f / sum_w;
            dst[center_idx + 0] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_r * inv_w + 0.5f)));
            dst[center_idx + 1] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_g * inv_w + 0.5f)));
            dst[center_idx + 2] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_b * inv_w + 0.5f)));
        };

        // 1. Process top border rows
        for (int y = 0; y < radius; ++y) {
            for (int x = 0; x < width; ++x) {
                processPixelScalar(x, y);
            }
        }

        // 2. Process interior rows
        for (int y = radius; y < (height - radius); ++y) {
            // Left border pixels
            for (int x = 0; x < radius; ++x) {
                processPixelScalar(x, y);
            }

            // Interior SIMD horizontal vector loop
            // Since x >= radius and (x + 8 + radius <= width),
            // all neighbor pixels (x + k + dx, y + dy) strictly lie inside the valid image buffer.
            int x = radius;
            const int simd_end = width - radius - 8;

            for (; x <= simd_end; x += 8) {
                const uint8_t* const row_c = src + static_cast<size_t>(y) * stride;

                // Load 8 center pixels and unpack into 3 float vectors (Rc, Gc, Bc)
                float rc[8], gc[8], bc[8];
                for (int k = 0; k < 8; ++k) {
                    const size_t idx = static_cast<size_t>(x + k) * 3;
                    rc[k] = static_cast<float>(row_c[idx + 0]);
                    gc[k] = static_cast<float>(row_c[idx + 1]);
                    bc[k] = static_cast<float>(row_c[idx + 2]);
                }
                const __m256 v_Rc = _mm256_loadu_ps(rc);
                const __m256 v_Gc = _mm256_loadu_ps(gc);
                const __m256 v_Bc = _mm256_loadu_ps(bc);

                __m256 v_sum_w = _mm256_setzero_ps();
                __m256 v_sum_R = _mm256_setzero_ps();
                __m256 v_sum_G = _mm256_setzero_ps();
                __m256 v_sum_B = _mm256_setzero_ps();

                for (int dy = -radius; dy <= radius; ++dy) {
                    const uint8_t* const row_n = src + static_cast<size_t>(y + dy) * stride;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const __m256 v_ws = _mm256_set1_ps(ws);

                        float rn[8], gn[8], bn[8];
                        for (int k = 0; k < 8; ++k) {
                            const size_t idx = static_cast<size_t>(x + k + dx) * 3;
                            rn[k] = static_cast<float>(row_n[idx + 0]);
                            gn[k] = static_cast<float>(row_n[idx + 1]);
                            bn[k] = static_cast<float>(row_n[idx + 2]);
                        }
                        const __m256 v_Rn = _mm256_loadu_ps(rn);
                        const __m256 v_Gn = _mm256_loadu_ps(gn);
                        const __m256 v_Bn = _mm256_loadu_ps(bn);

                        const __m256 dR = _mm256_sub_ps(v_Rn, v_Rc);
                        const __m256 dG = _mm256_sub_ps(v_Gn, v_Gc);
                        const __m256 dB = _mm256_sub_ps(v_Bn, v_Bc);

                        // Joint Euclidean color distance: dR^2 + dG^2 + dB^2
                        const __m256 dist_sq = _mm256_fmadd_ps(dR, dR, _mm256_fmadd_ps(dG, dG, _mm256_mul_ps(dB, dB)));
                        const __m256 arg = _mm256_mul_ps(dist_sq, v_range_scale);
                        const __m256 v_wr = fast_exp_avx2(arg);
                        const __m256 v_w = _mm256_mul_ps(v_ws, v_wr);

                        v_sum_w = _mm256_add_ps(v_sum_w, v_w);
                        v_sum_R = _mm256_fmadd_ps(v_w, v_Rn, v_sum_R);
                        v_sum_G = _mm256_fmadd_ps(v_w, v_Gn, v_sum_G);
                        v_sum_B = _mm256_fmadd_ps(v_w, v_Bn, v_sum_B);
                    }
                }

                // Normalize, round (+0.5f), and clamp to [0, 255]
                const __m256 v_inv_w = _mm256_div_ps(v_one, v_sum_w);
                __m256 out_R = _mm256_fmadd_ps(v_sum_R, v_inv_w, v_half);
                __m256 out_G = _mm256_fmadd_ps(v_sum_G, v_inv_w, v_half);
                __m256 out_B = _mm256_fmadd_ps(v_sum_B, v_inv_w, v_half);

                out_R = _mm256_min_ps(_mm256_max_ps(out_R, v_zero), v_255);
                out_G = _mm256_min_ps(_mm256_max_ps(out_G, v_zero), v_255);
                out_B = _mm256_min_ps(_mm256_max_ps(out_B, v_zero), v_255);

                float out_r_arr[8], out_g_arr[8], out_b_arr[8];
                _mm256_storeu_ps(out_r_arr, out_R);
                _mm256_storeu_ps(out_g_arr, out_G);
                _mm256_storeu_ps(out_b_arr, out_B);

                uint8_t* const dst_row = dst + static_cast<size_t>(y) * stride;
                for (int k = 0; k < 8; ++k) {
                    const size_t idx = static_cast<size_t>(x + k) * 3;
                    dst_row[idx + 0] = static_cast<uint8_t>(out_r_arr[k]);
                    dst_row[idx + 1] = static_cast<uint8_t>(out_g_arr[k]);
                    dst_row[idx + 2] = static_cast<uint8_t>(out_b_arr[k]);
                }
            }

            // Right border tail pixels
            for (; x < width; ++x) {
                processPixelScalar(x, y);
            }
        }

        // 3. Process bottom border rows
        for (int y = height - radius; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                processPixelScalar(x, y);
            }
        }
    } else { // channels == 1 (Grayscale)
        auto processPixelScalar1 = [&](int x, int y) {
            const size_t center_idx = static_cast<size_t>(y) * width + x;
            const float ic = static_cast<float>(src[center_idx]);

            float sum_w = 0.0f;
            float sum_val = 0.0f;

            for (int dy = -radius; dy <= radius; ++dy) {
                const int ny = clampCoord(y + dy, height);
                const uint8_t* const row_n = src + static_cast<size_t>(ny) * width;

                for (int dx = -radius; dx <= radius; ++dx) {
                    const int nx = clampCoord(x + dx, width);
                    const float in = static_cast<float>(row_n[nx]);

                    const float dI = in - ic;
                    const float color_dist_sq = dI * dI;

                    const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                    const float wr = std::exp(-color_dist_sq / two_sigma_r_sq);
                    const float w = ws * wr;

                    sum_w += w;
                    sum_val += w * in;
                }
            }

            const float inv_w = 1.0f / sum_w;
            dst[center_idx] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, sum_val * inv_w + 0.5f)));
        };

        for (int y = 0; y < radius; ++y) {
            for (int x = 0; x < width; ++x) {
                processPixelScalar1(x, y);
            }
        }

        for (int y = radius; y < (height - radius); ++y) {
            for (int x = 0; x < radius; ++x) {
                processPixelScalar1(x, y);
            }

            int x = radius;
            const int simd_end = width - radius - 8;

            for (; x <= simd_end; x += 8) {
                const uint8_t* const row_c = src + static_cast<size_t>(y) * width;

                // Load 8 contiguous grayscale center pixels
                const __m128i r8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_c + x));
                const __m256 v_c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r8));

                __m256 v_sum_w = _mm256_setzero_ps();
                __m256 v_sum_val = _mm256_setzero_ps();

                for (int dy = -radius; dy <= radius; ++dy) {
                    const uint8_t* const row_n = src + static_cast<size_t>(y + dy) * width;

                    for (int dx = -radius; dx <= radius; ++dx) {
                        const float ws = spatial_weights[(dy + radius) * kernel_size + (dx + radius)];
                        const __m256 v_ws = _mm256_set1_ps(ws);

                        const __m128i rn8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_n + x + dx));
                        const __m256 v_n = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(rn8));

                        const __m256 d = _mm256_sub_ps(v_n, v_c);
                        const __m256 dist_sq = _mm256_mul_ps(d, d);
                        const __m256 arg = _mm256_mul_ps(dist_sq, v_range_scale);
                        const __m256 v_wr = fast_exp_avx2(arg);
                        const __m256 v_w = _mm256_mul_ps(v_ws, v_wr);

                        v_sum_w = _mm256_add_ps(v_sum_w, v_w);
                        v_sum_val = _mm256_fmadd_ps(v_w, v_n, v_sum_val);
                    }
                }

                const __m256 v_inv_w = _mm256_div_ps(v_one, v_sum_w);
                __m256 out_val = _mm256_fmadd_ps(v_sum_val, v_inv_w, v_half);
                out_val = _mm256_min_ps(_mm256_max_ps(out_val, v_zero), v_255);

                const __m256i out_i32 = _mm256_cvttps_epi32(out_val);
                const __m128i lo = _mm256_castsi256_si128(out_i32);
                const __m128i hi = _mm256_extracti128_si256(out_i32, 1);
                const __m128i packed16 = _mm_packus_epi32(lo, hi);
                const __m128i packed8  = _mm_packus_epi16(packed16, packed16);

                uint64_t val64;
                _mm_storel_epi64(reinterpret_cast<__m128i*>(&val64), packed8);
                std::memcpy(dst + static_cast<size_t>(y) * width + x, &val64, sizeof(val64));
            }

            for (; x < width; ++x) {
                processPixelScalar1(x, y);
            }
        }

        for (int y = height - radius; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                processPixelScalar1(x, y);
            }
        }
    }
}
#endif

void bilateralFilterAVX2Kernel(
    const uint8_t* src,
    uint8_t* dst,
    int width,
    int height,
    int channels,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    if (src == nullptr || dst == nullptr) {
        throw std::invalid_argument("Null buffer pointer passed to bilateralFilterAVX2Kernel");
    }
    validateBilateralParameters(width, height, channels, kernel_size, sigma_spatial, sigma_range);

    if (isForceScalarRequested() || !isAVX2Supported()) {
        bilateralFilterScalarKernel(src, dst, width, height, channels, kernel_size, sigma_spatial, sigma_range);
        return;
    }

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && \
    (defined(__AVX2__) || defined(__GNUC__) || defined(__clang__))
    bilateralFilterAVX2KernelImpl(src, dst, width, height, channels, kernel_size, sigma_spatial, sigma_range);
#else
    bilateralFilterScalarKernel(src, dst, width, height, channels, kernel_size, sigma_spatial, sigma_range);
#endif
}

// ── High-Level Image APIs ───────────────────────────────────────────────────

Image bilateralFilter(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    ExecutionMode mode
) {
    Image::validateDimensions(input.width, input.height, input.channels);
    validateBilateralParameters(input.width, input.height, input.channels, kernel_size, sigma_spatial, sigma_range);

    Image output(input.width, input.height, input.channels);

    switch (mode) {
        case ExecutionMode::SCALAR:
            bilateralFilterScalarKernel(
                input.data.data(), output.data.data(),
                input.width, input.height, input.channels,
                kernel_size, sigma_spatial, sigma_range
            );
            break;
        case ExecutionMode::OPENMP:
            bilateralFilterOpenMPKernel(
                input.data.data(), output.data.data(),
                input.width, input.height, input.channels,
                kernel_size, sigma_spatial, sigma_range
            );
            break;
        case ExecutionMode::AVX2:
            bilateralFilterAVX2Kernel(
                input.data.data(), output.data.data(),
                input.width, input.height, input.channels,
                kernel_size, sigma_spatial, sigma_range
            );
            break;
        case ExecutionMode::AUTO:
        default:
            if (isForceScalarRequested()) {
                bilateralFilterScalarKernel(
                    input.data.data(), output.data.data(),
                    input.width, input.height, input.channels,
                    kernel_size, sigma_spatial, sigma_range
                );
            } else if (isAVX2Supported()) {
                bilateralFilterAVX2Kernel(
                    input.data.data(), output.data.data(),
                    input.width, input.height, input.channels,
                    kernel_size, sigma_spatial, sigma_range
                );
            } else if (isOpenMPSupported()) {
                bilateralFilterOpenMPKernel(
                    input.data.data(), output.data.data(),
                    input.width, input.height, input.channels,
                    kernel_size, sigma_spatial, sigma_range
                );
            } else {
                bilateralFilterScalarKernel(
                    input.data.data(), output.data.data(),
                    input.width, input.height, input.channels,
                    kernel_size, sigma_spatial, sigma_range
                );
            }
            break;
    }

    return output;
}

Image bilateralFilterScalar(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    return bilateralFilter(input, kernel_size, sigma_spatial, sigma_range, ExecutionMode::SCALAR);
}

Image bilateralFilterOpenMP(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    int num_threads
) {
    Image::validateDimensions(input.width, input.height, input.channels);
    validateBilateralParameters(input.width, input.height, input.channels, kernel_size, sigma_spatial, sigma_range);

    Image output(input.width, input.height, input.channels);
    bilateralFilterOpenMPKernel(
        input.data.data(), output.data.data(),
        input.width, input.height, input.channels,
        kernel_size, sigma_spatial, sigma_range,
        num_threads
    );
    return output;
}

Image bilateralFilterAVX2(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range
) {
    return bilateralFilter(input, kernel_size, sigma_spatial, sigma_range, ExecutionMode::AVX2);
}

} // namespace pixelforge

