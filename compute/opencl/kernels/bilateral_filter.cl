/**
 * PixelForge OpenCL Kernel: Bilateral Filtering
 * Edge-preserving non-linear noise reduction combining spatial and radiometric
 * Gaussian weight distributions with clamped boundary handling.
 */

inline int clamp_coord(int c, int max_val) {
    return (c < 0) ? 0 : ((c >= max_val) ? (max_val - 1) : c);
}

__kernel void bilateral_filter(
    __global const uchar* src,
    __global uchar* dst,
    __constant const float* spatial_weights,
    const int width,
    const int height,
    const int kernel_size,
    const float two_sigma_r_sq
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height) {
        return;
    }

    const int radius = kernel_size / 2;
    const int stride = width * 3;
    const int center_idx = y * stride + x * 3;

    const float rc = (float)src[center_idx + 0];
    const float gc = (float)src[center_idx + 1];
    const float bc = (float)src[center_idx + 2];

    float sum_w = 0.0f;
    float sum_r = 0.0f;
    float sum_g = 0.0f;
    float sum_b = 0.0f;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int ny = clamp_coord(y + dy, height);
        const int row_offset = ny * stride;
        const int weight_row = (dy + radius) * kernel_size;

        for (int dx = -radius; dx <= radius; ++dx) {
            const int nx = clamp_coord(x + dx, width);
            const int neighbor_idx = row_offset + nx * 3;

            const float rn = (float)src[neighbor_idx + 0];
            const float gn = (float)src[neighbor_idx + 1];
            const float bn = (float)src[neighbor_idx + 2];

            const float dR = rn - rc;
            const float dG = gn - gc;
            const float dB = bn - bc;
            const float color_dist_sq = dR * dR + dG * dG + dB * dB;

            const float ws = spatial_weights[weight_row + (dx + radius)];
            const float wr = exp(-color_dist_sq / two_sigma_r_sq);
            const float w = ws * wr;

            sum_w += w;
            sum_r += w * rn;
            sum_g += w * gn;
            sum_b += w * bn;
        }
    }

    const float inv_w = 1.0f / sum_w;
    dst[center_idx + 0] = (uchar)clamp(sum_r * inv_w + 0.5f, 0.0f, 255.0f);
    dst[center_idx + 1] = (uchar)clamp(sum_g * inv_w + 0.5f, 0.0f, 255.0f);
    dst[center_idx + 2] = (uchar)clamp(sum_b * inv_w + 0.5f, 0.0f, 255.0f);
}
