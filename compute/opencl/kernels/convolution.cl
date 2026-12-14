/**
 * PixelForge OpenCL Kernel: Spatial Convolution
 *
 * 1. gaussian_blur_horizontal:
 *    Horizontal 1D convolution with coordinate clamping. Outputs float intermediate.
 * 2. gaussian_blur_vertical:
 *    Vertical 1D convolution from float intermediate to uint8 destination.
 * 3. sharpen:
 *    3x3 5-point discrete Laplacian sharpening:
 *      val = 5 * center - up - down - left - right
 *      dst = clamp(round(val), 0.0f, 255.0f)
 */

inline int clamp_coord(int c, int max_val) {
    return (c < 0) ? 0 : ((c >= max_val) ? (max_val - 1) : c);
}

__kernel void gaussian_blur_horizontal(
    __global const uchar* src,
    __global float* intermediate,
    __constant const float* weights,
    const int width,
    const int height,
    const int kernel_size
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int radius = kernel_size / 2;
    const int stride = width * 3;
    const int row_offset = y * stride;

    float r_acc = 0.0f;
    float g_acc = 0.0f;
    float b_acc = 0.0f;

    for (int k = -radius; k <= radius; ++k) {
        const int clamped_x = clamp_coord(x + k, width);
        const float w = weights[k + radius];
        const int in_idx = row_offset + clamped_x * 3;

        r_acc += w * (float)src[in_idx + 0];
        g_acc += w * (float)src[in_idx + 1];
        b_acc += w * (float)src[in_idx + 2];
    }

    const int out_idx = row_offset + x * 3;
    intermediate[out_idx + 0] = r_acc;
    intermediate[out_idx + 1] = g_acc;
    intermediate[out_idx + 2] = b_acc;
}

__kernel void gaussian_blur_vertical(
    __global const float* intermediate,
    __global uchar* dst,
    __constant const float* weights,
    const int width,
    const int height,
    const int kernel_size
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int radius = kernel_size / 2;
    const int stride = width * 3;

    float r_acc = 0.0f;
    float g_acc = 0.0f;
    float b_acc = 0.0f;

    for (int k = -radius; k <= radius; ++k) {
        const int clamped_y = clamp_coord(y + k, height);
        const float w = weights[k + radius];
        const int in_idx = clamped_y * stride + x * 3;

        r_acc += w * intermediate[in_idx + 0];
        g_acc += w * intermediate[in_idx + 1];
        b_acc += w * intermediate[in_idx + 2];
    }

    const int out_idx = y * stride + x * 3;
    dst[out_idx + 0] = (uchar)clamp(round(r_acc), 0.0f, 255.0f);
    dst[out_idx + 1] = (uchar)clamp(round(g_acc), 0.0f, 255.0f);
    dst[out_idx + 2] = (uchar)clamp(round(b_acc), 0.0f, 255.0f);
}

__kernel void sharpen(
    __global const uchar* src,
    __global uchar* dst,
    const int width,
    const int height
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int stride = width * 3;
    const int y_prev = clamp_coord(y - 1, height);
    const int y_next = clamp_coord(y + 1, height);
    const int x_prev = clamp_coord(x - 1, width);
    const int x_next = clamp_coord(x + 1, width);

    const int idx_c = y * stride + x * 3;
    const int idx_u = y_prev * stride + x * 3;
    const int idx_d = y_next * stride + x * 3;
    const int idx_l = y * stride + x_prev * 3;
    const int idx_r = y * stride + x_next * 3;

    for (int c = 0; c < 3; ++c) {
        const float center = (float)src[idx_c + c];
        const float up     = (float)src[idx_u + c];
        const float down   = (float)src[idx_d + c];
        const float left   = (float)src[idx_l + c];
        const float right  = (float)src[idx_r + c];

        const float val = 5.0f * center - up - down - left - right;
        dst[idx_c + c] = (uchar)clamp(round(val), 0.0f, 255.0f);
    }
}
