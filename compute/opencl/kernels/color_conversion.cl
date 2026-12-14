/**
 * PixelForge OpenCL Kernel: Color Space Conversion
 * Converts 8-bit RGB interleaved pixels to 8-bit Grayscale luminance
 * using ITU-R BT.601 coefficients:
 *   Y = 0.299 * R + 0.587 * G + 0.114 * B + 0.5f (with integer truncation)
 */

__kernel void rgb_to_gray(
    __global const uchar* src_rgb,
    __global uchar* dst_gray,
    const int width,
    const int height
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int pixel_idx = y * width + x;
    const int rgb_idx = pixel_idx * 3;

    const float r = (float)src_rgb[rgb_idx + 0];
    const float g = (float)src_rgb[rgb_idx + 1];
    const float b = (float)src_rgb[rgb_idx + 2];

    const float y_val = 0.299f * r + 0.587f * g + 0.114f * b + 0.5f;
    dst_gray[pixel_idx] = (uchar)clamp(y_val, 0.0f, 255.0f);
}
