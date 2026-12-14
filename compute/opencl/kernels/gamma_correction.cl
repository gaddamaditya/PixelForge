/**
 * PixelForge OpenCL Kernel: Gamma Correction
 * Power-law luminance correction:
 *   V_norm = V_in / 255.0
 *   V_out = 255.0 * (V_norm)^gamma
 *   dst = clamp(round(V_out), 0.0f, 255.0f)
 */

__kernel void gamma_correction(
    __global const uchar* src,
    __global uchar* dst,
    const int total_elements,
    const float gamma
) {
    const int gid = get_global_id(0);
    if (gid >= total_elements) {
        return;
    }

    if (gamma == 1.0f) {
        dst[gid] = src[gid];
        return;
    }

    const float norm = (float)src[gid] * (1.0f / 255.0f);
    const float val = 255.0f * pow(norm, gamma);
    dst[gid] = (uchar)clamp(round(val), 0.0f, 255.0f);
}
