#pragma once

#include "image_types.h"
#include "kernels/color_conversion.h"
#include "kernels/gamma_correction.h"
#include "kernels/convolution.h"
#include "kernels/bilateral_filter.h"
#include "kernels/ciede2000.h"
#include "kernels/gamut_mapping.h"

#include <string>

namespace pixelforge {

/**
 * @brief CPU Compute Engine facade providing kernel execution,
 * hardware capability discovery, thread management, and benchmark measurements.
 */
class CPUEngine {
public:
    CPUEngine();

    /**
     * @brief Check if OpenMP parallel backend is available.
     */
    bool hasOpenMP() const;

    /**
     * @brief Check if AVX2 SIMD backend is available on current CPU and build.
     */
    bool hasAVX2() const;

    /**
     * @brief Configure OpenMP thread count.
     */
    void setThreads(int num_threads);

    /**
     * @brief Get currently configured OpenMP thread count.
     */
    int getThreads() const;

    /**
     * @brief Get maximum available logical processor count.
     */
    int getMaxThreads() const;

    /**
     * @brief Execute RGB to Grayscale conversion on input image.
     */
    Image convertRGBToGrayscale(const Image& input, ExecutionMode mode = ExecutionMode::AUTO) const;

    /**
     * @brief Execute Gamma Correction on input image.
     */
    Image applyGammaCorrection(const Image& input, float gamma, ExecutionMode mode = ExecutionMode::AUTO) const;

    /**
     * @brief Execute 2D Separable Gaussian Blur on input image.
     */
    Image applyGaussianBlur(const Image& input, int kernel_size, float sigma, ExecutionMode mode = ExecutionMode::AUTO) const;

    /**
     * @brief Execute 3x3 Image Sharpening on input image.
     */
    Image applySharpen(const Image& input, ExecutionMode mode = ExecutionMode::AUTO) const;

    /**
     * @brief Execute Bilateral Filtering on input image.
     */
    Image applyBilateralFilter(
        const Image& input,
        int kernel_size,
        float sigma_spatial,
        float sigma_range,
        ExecutionMode mode = ExecutionMode::AUTO
    ) const;

    /**
     * @brief Execute CIEDE2000 perceptual color difference between two RGB images,
     * producing a 1-channel difference map.
     */
    Image computeCIEDE2000(
        const Image& image1,
        const Image& image2,
        ExecutionMode mode = ExecutionMode::AUTO
    ) const;

    /**
     * @brief Compute the average CIEDE2000 perceptual color difference across all pixels
     * of two RGB images.
     */
    double computeMeanCIEDE2000(
        const Image& image1,
        const Image& image2,
        ExecutionMode mode = ExecutionMode::AUTO
    ) const;

    /**
     * @brief Apply Gamut Mapping to an RGB image buffer.
     *
     * @param input Input 3-channel RGB image.
     * @param method Algorithm: CLIP or CHROMA_COMPRESSION.
     * @param mode AUTO, SCALAR, or AVX2.
     * @return New 3-channel RGB Image.
     */
    Image gamutMapping(
        const Image& input,
        GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION,
        ExecutionMode mode = ExecutionMode::AUTO
    ) const;

    /**
     * @brief Gamut map an array of CIELAB colors (which may lie outside sRGB) to standard 8-bit sRGB.
     *
     * @param in_lab Pointer to array of LabColor.
     * @param out_rgb Pointer to output 8-bit RGB buffer (num_pixels * 3 bytes).
     * @param num_pixels Number of color samples.
     * @param method Algorithm: CLIP or CHROMA_COMPRESSION.
     * @param mode AUTO, SCALAR, or AVX2.
     * @param out_stats Optional pointer to capture runtime statistics.
     */
    void gamutMappingLabBuffer(
        const LabColor* in_lab,
        uint8_t* out_rgb,
        size_t num_pixels,
        GamutMappingMethod method = GamutMappingMethod::CHROMA_COMPRESSION,
        ExecutionMode mode = ExecutionMode::AUTO,
        GamutMappingStats* out_stats = nullptr
    ) const;

    /**
     * @brief Returns a human-readable summary of CPU hardware and instruction capabilities.
     */
    std::string getCapabilitiesDescription() const;
};

} // namespace pixelforge

// ── C-API for external bindings (Python ctypes / shared library) ─────────────
#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(PIXELFORGE_CPU_EXPORTS)
    #define PF_CPU_API __declspec(dllexport)
  #else
    #define PF_CPU_API
  #endif
#else
  #define PF_CPU_API __attribute__((visibility("default")))
#endif

/**
 * @brief Returns 1 if AVX2 is available, 0 otherwise.
 */
PF_CPU_API int pf_cpu_has_avx2(void);

/**
 * @brief Returns 1 if OpenMP is available, 0 otherwise.
 */
PF_CPU_API int pf_cpu_has_openmp(void);

/**
 * @brief Configure OpenMP thread pool size.
 */
PF_CPU_API void pf_cpu_set_num_threads(int num_threads);

/**
 * @brief Get active OpenMP thread pool size.
 */
PF_CPU_API int pf_cpu_get_num_threads(void);

/**
 * @brief Get maximum available CPU thread count.
 */
PF_CPU_API int pf_cpu_get_max_threads(void);

/**
 * @brief Convert RGB image buffer to Grayscale.
 */
PF_CPU_API int pf_cpu_rgb_to_gray(
    int width,
    int height,
    const unsigned char* rgb_data,
    unsigned char* gray_data,
    int mode
);

/**
 * @brief Apply Gamma Correction to an image buffer.
 */
PF_CPU_API int pf_cpu_gamma_correction(
    int width,
    int height,
    int channels,
    const unsigned char* src_data,
    unsigned char* dst_data,
    float gamma,
    int mode
);

/**
 * @brief Apply 2D Gaussian blur to an RGB image buffer.
 *
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param src_data Pointer to input RGB buffer (width * height * 3).
 * @param dst_data Pointer to output RGB buffer (width * height * 3).
 * @param kernel_size Odd integer >= 3 (e.g. 3, 5, 7, 11).
 * @param sigma Gaussian standard deviation (> 0.0f).
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_gaussian_blur(
    int width,
    int height,
    const unsigned char* src_data,
    unsigned char* dst_data,
    int kernel_size,
    float sigma,
    int mode
);

/**
 * @brief Apply 3x3 sharpening convolution to an RGB image buffer.
 *
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param src_data Pointer to input RGB buffer (width * height * 3).
 * @param dst_data Pointer to output RGB buffer (width * height * 3).
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_sharpen(
    int width,
    int height,
    const unsigned char* src_data,
    unsigned char* dst_data,
    int mode
);

/**
 * @brief Apply Bilateral Filtering to an image buffer (RGB or Grayscale).
 *
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param channels Channel count (1 or 3).
 * @param src_data Pointer to input buffer (width * height * channels).
 * @param dst_data Pointer to output buffer (width * height * channels).
 * @param kernel_size Odd integer >= 1.
 * @param sigma_spatial Spatial standard deviation (> 0.0f).
 * @param sigma_range Range / color standard deviation (> 0.0f).
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_bilateral_filter(
    int width,
    int height,
    int channels,
    const unsigned char* src_data,
    unsigned char* dst_data,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    int mode
);

/**
 * @brief Calculate CIEDE2000 color difference between two single RGB colors.
 *
 * @param r1, g1, b1 First RGB color (0-255).
 * @param r2, g2, b2 Second RGB color (0-255).
 * @param out_delta_e Pointer to output double storing delta E 2000.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_ciede2000_color(
    unsigned char r1, unsigned char g1, unsigned char b1,
    unsigned char r2, unsigned char g2, unsigned char b2,
    double* out_delta_e
);

/**
 * @brief Calculate CIEDE2000 perceptual difference between two RGB images.
 *
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param img1_rgb Pointer to first RGB image buffer (width * height * 3).
 * @param img2_rgb Pointer to second RGB image buffer (width * height * 3).
 * @param out_delta_e_map Pointer to output buffer for per-pixel delta E map (width * height floats). Can be NULL.
 * @param out_mean_delta_e Pointer to output double storing mean delta E across all pixels. Can be NULL.
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_ciede2000_image(
    int width,
    int height,
    const unsigned char* img1_rgb,
    const unsigned char* img2_rgb,
    float* out_delta_e_map,
    double* out_mean_delta_e,
    int mode
);

/**
 * @brief Apply Gamut Mapping to an RGB image buffer.
 *
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param in_rgb Pointer to input buffer (width * height * 3).
 * @param out_rgb Pointer to output buffer (width * height * 3).
 * @param method 0: CLIP, 1: CHROMA_COMPRESSION.
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_gamut_mapping(
    int width,
    int height,
    const unsigned char* in_rgb,
    unsigned char* out_rgb,
    int method,
    int mode
);

/**
 * @brief Gamut map an arbitrary CIELCh color into sRGB.
 *
 * @param L Lightness [0, 100].
 * @param C Chroma [0, ~180].
 * @param h Hue angle in degrees [0, 360).
 * @param out_r, out_g, out_b Output 8-bit sRGB channels.
 * @param method 0: CLIP, 1: CHROMA_COMPRESSION.
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_gamut_mapping_color(
    double L,
    double C,
    double h,
    unsigned char* out_r,
    unsigned char* out_g,
    unsigned char* out_b,
    int method
);

/**
 * @brief Map a buffer of CIELAB colors (floats: L, a, b contiguous) into 8-bit sRGB.
 *
 * @param num_pixels Number of pixels/colors.
 * @param in_lab_floats Pointer to array of floats [L0, a0, b0, L1, a1, b1, ...] (3 * num_pixels).
 * @param out_rgb Pointer to output buffer (num_pixels * 3 bytes).
 * @param method 0: CLIP, 1: CHROMA_COMPRESSION.
 * @param mode 0: Auto, 1: Scalar, 2: OpenMP, 3: AVX2.
 * @param out_oog_count Pointer to size_t to receive out-of-gamut pixel count (can be NULL).
 * @return 0 on success, negative error code on failure.
 */
PF_CPU_API int pf_cpu_gamut_mapping_lab_buffer(
    size_t num_pixels,
    const float* in_lab_floats,
    unsigned char* out_rgb,
    int method,
    int mode,
    size_t* out_oog_count
);

#ifdef __cplusplus
}
#endif
