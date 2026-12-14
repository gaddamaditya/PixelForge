#include "cpu_engine.h"

#include <cstring>
#include <sstream>
#include <vector>

namespace pixelforge {

CPUEngine::CPUEngine() = default;

bool CPUEngine::hasOpenMP() const {
    return isOpenMPSupported();
}

bool CPUEngine::hasAVX2() const {
    return isAVX2Supported();
}

void CPUEngine::setThreads(int num_threads) {
    setNumThreads(num_threads);
}

int CPUEngine::getThreads() const {
    return getNumThreads();
}

int CPUEngine::getMaxThreads() const {
    return getMaxThreads();
}

Image CPUEngine::convertRGBToGrayscale(const Image& input, ExecutionMode mode) const {
    return rgbToGrayscale(input, mode);
}

Image CPUEngine::applyGammaCorrection(const Image& input, float gamma, ExecutionMode mode) const {
    return gammaCorrection(input, gamma, mode);
}

Image CPUEngine::applyGaussianBlur(const Image& input, int kernel_size, float sigma, ExecutionMode mode) const {
    return gaussianBlur(input, kernel_size, sigma, mode);
}

Image CPUEngine::applySharpen(const Image& input, ExecutionMode mode) const {
    return sharpen(input, mode);
}

Image CPUEngine::applyBilateralFilter(
    const Image& input,
    int kernel_size,
    float sigma_spatial,
    float sigma_range,
    ExecutionMode mode
) const {
    return bilateralFilter(input, kernel_size, sigma_spatial, sigma_range, mode);
}

Image CPUEngine::computeCIEDE2000(
    const Image& image1,
    const Image& image2,
    ExecutionMode mode
) const {
    return ciede2000(image1, image2, mode);
}

double CPUEngine::computeMeanCIEDE2000(
    const Image& image1,
    const Image& image2,
    ExecutionMode mode
) const {
    return ciede2000Mean(image1, image2, mode);
}

Image CPUEngine::gamutMapping(
    const Image& input,
    GamutMappingMethod method,
    ExecutionMode mode
) const {
    return pixelforge::gamutMapping(input, method, mode);
}

void CPUEngine::gamutMappingLabBuffer(
    const LabColor* in_lab,
    uint8_t* out_rgb,
    size_t num_pixels,
    GamutMappingMethod method,
    ExecutionMode mode,
    GamutMappingStats* out_stats
) const {
    pixelforge::mapLabBufferToSrgb(in_lab, out_rgb, num_pixels, method, mode, out_stats);
}

std::string CPUEngine::getCapabilitiesDescription() const {
    std::ostringstream oss;
    oss << "PixelForge CPU Engine (C++17)\n";
    oss << "  - OpenMP multithreading: " << (hasOpenMP() ? "AVAILABLE" : "DISABLED");
    if (hasOpenMP()) {
        oss << " (Max threads: " << getMaxThreads() << ", Active: " << getThreads() << ")";
    }
    oss << "\n";
    oss << "  - AVX2 256-bit SIMD:    " << (hasAVX2() ? "AVAILABLE" : "DISABLED") << "\n";
    oss << "  - Fallback:             Scalar reference engine active";
    return oss.str();
}

} // namespace pixelforge

// ── C-API Implementation for Python ctypes ──────────────────────────────────

extern "C" {

PF_CPU_API int pf_cpu_has_avx2(void) {
    return pixelforge::isAVX2Supported() ? 1 : 0;
}

PF_CPU_API int pf_cpu_has_openmp(void) {
    return pixelforge::isOpenMPSupported() ? 1 : 0;
}

PF_CPU_API void pf_cpu_set_num_threads(int num_threads) {
    pixelforge::setNumThreads(num_threads);
}

PF_CPU_API int pf_cpu_get_num_threads(void) {
    return pixelforge::getNumThreads();
}

PF_CPU_API int pf_cpu_get_max_threads(void) {
    return pixelforge::getMaxThreads();
}

PF_CPU_API int pf_cpu_rgb_to_gray(
    int width,
    int height,
    const unsigned char* rgb_data,
    unsigned char* gray_data,
    int mode
) {
    if (width <= 0 || height <= 0 || rgb_data == nullptr || gray_data == nullptr) {
        return -1; // Invalid argument
    }

    try {
        const size_t total_pixels = static_cast<size_t>(width) * height;

        switch (mode) {
            case 1:  // Scalar
                pixelforge::rgbToGrayscaleScalarKernel(rgb_data, gray_data, total_pixels);
                break;
            case 2:  // OpenMP
                pixelforge::rgbToGrayscaleOpenMPKernel(rgb_data, gray_data, total_pixels);
                break;
            case 3:  // AVX2
                pixelforge::rgbToGrayscaleAVX2Kernel(rgb_data, gray_data, total_pixels);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::rgbToGrayscaleScalarKernel(rgb_data, gray_data, total_pixels);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::rgbToGrayscaleAVX2Kernel(rgb_data, gray_data, total_pixels);
                } else if (pixelforge::isOpenMPSupported()) {
                    pixelforge::rgbToGrayscaleOpenMPKernel(rgb_data, gray_data, total_pixels);
                } else {
                    pixelforge::rgbToGrayscaleScalarKernel(rgb_data, gray_data, total_pixels);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_gamma_correction(
    int width,
    int height,
    int channels,
    const unsigned char* src_data,
    unsigned char* dst_data,
    float gamma,
    int mode
) {
    if (width <= 0 || height <= 0 || channels <= 0 ||
        src_data == nullptr || dst_data == nullptr ||
        gamma <= 0.0f) {
        return -1; // Invalid argument
    }

    try {
        const size_t total_elements = static_cast<size_t>(width) * height * channels;

        switch (mode) {
            case 1:  // Scalar
                pixelforge::gammaCorrectionScalarKernel(src_data, dst_data, total_elements, gamma);
                break;
            case 2:  // OpenMP
                pixelforge::gammaCorrectionOpenMPKernel(src_data, dst_data, total_elements, gamma);
                break;
            case 3:  // AVX2
                pixelforge::gammaCorrectionAVX2Kernel(src_data, dst_data, total_elements, gamma);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::gammaCorrectionScalarKernel(src_data, dst_data, total_elements, gamma);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::gammaCorrectionAVX2Kernel(src_data, dst_data, total_elements, gamma);
                } else if (pixelforge::isOpenMPSupported()) {
                    pixelforge::gammaCorrectionOpenMPKernel(src_data, dst_data, total_elements, gamma);
                } else {
                    pixelforge::gammaCorrectionScalarKernel(src_data, dst_data, total_elements, gamma);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_gaussian_blur(
    int width,
    int height,
    const unsigned char* src_data,
    unsigned char* dst_data,
    int kernel_size,
    float sigma,
    int mode
) {
    if (width <= 0 || height <= 0 || src_data == nullptr || dst_data == nullptr ||
        kernel_size <= 0 || kernel_size % 2 == 0 || sigma <= 0.0f) {
        return -1; // Invalid argument
    }

    try {
        const auto kernel = pixelforge::generateGaussianKernel1D(kernel_size, sigma);
        std::vector<float> intermediate(static_cast<size_t>(width) * height * 3);

        switch (mode) {
            case 1:  // Scalar
                pixelforge::gaussianBlurScalarKernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                break;
            case 2:  // OpenMP
                pixelforge::gaussianBlurOpenMPKernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                break;
            case 3:  // AVX2
                pixelforge::gaussianBlurAVX2Kernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::gaussianBlurScalarKernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::gaussianBlurAVX2Kernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                } else if (pixelforge::isOpenMPSupported()) {
                    pixelforge::gaussianBlurOpenMPKernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                } else {
                    pixelforge::gaussianBlurScalarKernel(src_data, dst_data, intermediate.data(), width, height, kernel);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_sharpen(
    int width,
    int height,
    const unsigned char* src_data,
    unsigned char* dst_data,
    int mode
) {
    if (width <= 0 || height <= 0 || src_data == nullptr || dst_data == nullptr) {
        return -1; // Invalid argument
    }

    try {
        switch (mode) {
            case 1:  // Scalar
                pixelforge::sharpenScalarKernel(src_data, dst_data, width, height);
                break;
            case 2:  // OpenMP
                pixelforge::sharpenOpenMPKernel(src_data, dst_data, width, height);
                break;
            case 3:  // AVX2
                pixelforge::sharpenAVX2Kernel(src_data, dst_data, width, height);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::sharpenScalarKernel(src_data, dst_data, width, height);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::sharpenAVX2Kernel(src_data, dst_data, width, height);
                } else if (pixelforge::isOpenMPSupported()) {
                    pixelforge::sharpenOpenMPKernel(src_data, dst_data, width, height);
                } else {
                    pixelforge::sharpenScalarKernel(src_data, dst_data, width, height);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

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
) {
    if (width <= 0 || height <= 0 || (channels != 1 && channels != 3) ||
        src_data == nullptr || dst_data == nullptr ||
        kernel_size <= 0 || kernel_size % 2 == 0 ||
        sigma_spatial <= 0.0f || sigma_range <= 0.0f) {
        return -1; // Invalid argument
    }

    try {
        switch (mode) {
            case 1:  // Scalar
                pixelforge::bilateralFilterScalarKernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                break;
            case 2:  // OpenMP
                pixelforge::bilateralFilterOpenMPKernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                break;
            case 3:  // AVX2
                pixelforge::bilateralFilterAVX2Kernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::bilateralFilterScalarKernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::bilateralFilterAVX2Kernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                } else if (pixelforge::isOpenMPSupported()) {
                    pixelforge::bilateralFilterOpenMPKernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                } else {
                    pixelforge::bilateralFilterScalarKernel(src_data, dst_data, width, height, channels, kernel_size, sigma_spatial, sigma_range);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_ciede2000_color(
    unsigned char r1, unsigned char g1, unsigned char b1,
    unsigned char r2, unsigned char g2, unsigned char b2,
    double* out_delta_e
) {
    if (out_delta_e == nullptr) {
        return -1; // Invalid argument
    }

    try {
        *out_delta_e = pixelforge::ciede2000RGB(r1, g1, b1, r2, g2, b2);
        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_ciede2000_image(
    int width,
    int height,
    const unsigned char* img1_rgb,
    const unsigned char* img2_rgb,
    float* out_delta_e_map,
    double* out_mean_delta_e,
    int mode
) {
    if (width <= 0 || height <= 0 || img1_rgb == nullptr || img2_rgb == nullptr) {
        return -1; // Invalid argument
    }
    if (out_delta_e_map == nullptr && out_mean_delta_e == nullptr) {
        return -1; // At least one output destination required
    }

    try {
        switch (mode) {
            case 1:  // Scalar
                pixelforge::ciede2000ImageScalarKernel(img1_rgb, img2_rgb, out_delta_e_map, width, height, out_mean_delta_e);
                break;
            case 3:  // AVX2
                pixelforge::ciede2000ImageAVX2Kernel(img1_rgb, img2_rgb, out_delta_e_map, width, height, out_mean_delta_e);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::ciede2000ImageScalarKernel(img1_rgb, img2_rgb, out_delta_e_map, width, height, out_mean_delta_e);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::ciede2000ImageAVX2Kernel(img1_rgb, img2_rgb, out_delta_e_map, width, height, out_mean_delta_e);
                } else {
                    pixelforge::ciede2000ImageScalarKernel(img1_rgb, img2_rgb, out_delta_e_map, width, height, out_mean_delta_e);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_gamut_mapping(
    int width,
    int height,
    const unsigned char* in_rgb,
    unsigned char* out_rgb,
    int method,
    int mode
) {
    if (width <= 0 || height <= 0 || in_rgb == nullptr || out_rgb == nullptr) {
        return -1; // Invalid argument
    }
    if (method != 0 && method != 1) {
        return -1; // Invalid method
    }

    try {
        const pixelforge::GamutMappingMethod gm_method = (method == 0)
            ? pixelforge::GamutMappingMethod::CLIP
            : pixelforge::GamutMappingMethod::CHROMA_COMPRESSION;

        switch (mode) {
            case 1:  // Scalar
                pixelforge::gamutMappingScalarKernel(in_rgb, out_rgb, width, height, gm_method);
                break;
            case 3:  // AVX2
                pixelforge::gamutMappingAVX2Kernel(in_rgb, out_rgb, width, height, gm_method);
                break;
            default: // AUTO
                if (pixelforge::isForceScalarRequested()) {
                    pixelforge::gamutMappingScalarKernel(in_rgb, out_rgb, width, height, gm_method);
                } else if (pixelforge::isAVX2Supported()) {
                    pixelforge::gamutMappingAVX2Kernel(in_rgb, out_rgb, width, height, gm_method);
                } else {
                    pixelforge::gamutMappingScalarKernel(in_rgb, out_rgb, width, height, gm_method);
                }
                break;
        }

        return 0; // Success
    } catch (...) {
        return -2; // Execution exception
    }
}

PF_CPU_API int pf_cpu_gamut_mapping_color(
    double L,
    double C,
    double h,
    unsigned char* out_r,
    unsigned char* out_g,
    unsigned char* out_b,
    int method
) {
    if (out_r == nullptr || out_g == nullptr || out_b == nullptr) {
        return -1; // Null output pointers
    }
    if (method != 0 && method != 1) {
        return -1; // Invalid method
    }

    try {
        const pixelforge::LChColor lch{ L, C, h };
        pixelforge::RGBColor rgb;
        if (method == 0) {
            const pixelforge::LabColor lab = pixelforge::lchToLab(lch);
            rgb = pixelforge::mapColorClip(lab);
        } else {
            rgb = pixelforge::mapColorChromaCompression(lch);
        }

        *out_r = rgb.r;
        *out_g = rgb.g;
        *out_b = rgb.b;
        return 0; // Success
    } catch (...) {
        return -2;
    }
}

PF_CPU_API int pf_cpu_gamut_mapping_lab_buffer(
    size_t num_pixels,
    const float* in_lab_floats,
    unsigned char* out_rgb,
    int method,
    int mode,
    size_t* out_oog_count
) {
    if (num_pixels == 0 || in_lab_floats == nullptr || out_rgb == nullptr) {
        return -1;
    }
    if (method != 0 && method != 1) {
        return -1;
    }

    try {
        const pixelforge::GamutMappingMethod gm_method = (method == 0)
            ? pixelforge::GamutMappingMethod::CLIP
            : pixelforge::GamutMappingMethod::CHROMA_COMPRESSION;

        const pixelforge::ExecutionMode exec_mode = static_cast<pixelforge::ExecutionMode>(mode);

        std::vector<pixelforge::LabColor> lab_vec(num_pixels);
        for (size_t i = 0; i < num_pixels; ++i) {
            lab_vec[i].L = static_cast<double>(in_lab_floats[i * 3 + 0]);
            lab_vec[i].a = static_cast<double>(in_lab_floats[i * 3 + 1]);
            lab_vec[i].b = static_cast<double>(in_lab_floats[i * 3 + 2]);
        }

        pixelforge::GamutMappingStats stats;
        pixelforge::mapLabBufferToSrgb(lab_vec.data(), out_rgb, num_pixels, gm_method, exec_mode, &stats);

        if (out_oog_count != nullptr) {
            *out_oog_count = stats.out_of_gamut_pixels;
        }

        return 0;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
