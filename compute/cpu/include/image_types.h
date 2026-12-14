#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstddef>

namespace pixelforge {

enum class DataType {
    UINT8
};

/**
 * @brief Represents an in-memory 2D image buffer.
 */
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    DataType dtype = DataType::UINT8;
    std::vector<uint8_t> data;

    Image() = default;

    Image(int w, int h, int c, DataType dt = DataType::UINT8)
        : width(w), height(h), channels(c), dtype(dt) {
        validateDimensions(w, h, c);
        data.resize(static_cast<size_t>(w) * h * c, 0);
    }

    Image(int w, int h, int c, std::vector<uint8_t> buffer, DataType dt = DataType::UINT8)
        : width(w), height(h), channels(c), dtype(dt), data(std::move(buffer)) {
        validateDimensions(w, h, c);
        const size_t expected_size = static_cast<size_t>(w) * h * c;
        if (data.size() != expected_size) {
            throw std::invalid_argument(
                "Pixel buffer size (" + std::to_string(data.size()) +
                ") does not match expected width * height * channels (" +
                std::to_string(expected_size) + ")."
            );
        }
    }

    static void validateDimensions(int w, int h, int c) {
        if (w <= 0) {
            throw std::invalid_argument("Image width must be strictly positive: got " + std::to_string(w));
        }
        if (h <= 0) {
            throw std::invalid_argument("Image height must be strictly positive: got " + std::to_string(h));
        }
        if (c <= 0) {
            throw std::invalid_argument("Channel count must be strictly positive: got " + std::to_string(c));
        }
    }

    void validateRGB() const {
        validateDimensions(width, height, channels);
        if (channels != 3) {
            throw std::invalid_argument("RGB image must have exactly 3 channels: got " + std::to_string(channels));
        }
        const size_t expected_size = static_cast<size_t>(width) * height * 3;
        if (data.size() != expected_size) {
            throw std::invalid_argument("RGB pixel buffer size mismatch.");
        }
    }

    void validateGrayscale() const {
        validateDimensions(width, height, channels);
        if (channels != 1) {
            throw std::invalid_argument("Grayscale image must have exactly 1 channel: got " + std::to_string(channels));
        }
        const size_t expected_size = static_cast<size_t>(width) * height;
        if (data.size() != expected_size) {
            throw std::invalid_argument("Grayscale pixel buffer size mismatch.");
        }
    }

    size_t totalPixels() const {
        return static_cast<size_t>(width) * height;
    }
};

} // namespace pixelforge

