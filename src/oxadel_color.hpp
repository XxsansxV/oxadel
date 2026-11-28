/*
 * Oxadel Perceptual Color Engine
 *
 * Implements:
 * 1. Reversible YCoCg-R (Exact lossless integer lifting)
 * 2. YCbCr 4:2:0 Subsampling & Bilinear Reconstruction (for Q < 85)
 * 3. Chroma-from-Luma (CfL) Linear Correlation (for 4:4:4)
 */

#ifndef OXADEL_COLOR_HPP
#define OXADEL_COLOR_HPP

#include <stddef.h>
#include <stdint.h>
#include <vector>

namespace oxadel::color {

// ============================================================================
// 1. Reversible YCoCg-R (Exact Lossless & High-Q 4:4:4)
// ============================================================================

void rgb_to_ycocg_r(const uint8_t* rgb, size_t num_pixels, uint8_t channels,
                    int16_t* y_plane, int16_t* co_plane, int16_t* cg_plane, uint8_t* alpha_plane = nullptr);

void ycocg_r_to_rgb(const int16_t* y_plane, const int16_t* co_plane, const int16_t* cg_plane,
                    const uint8_t* alpha_plane, size_t num_pixels, uint8_t channels, uint8_t* rgb);

// ============================================================================
// 2. YCbCr 4:2:0 Subsampling & Reconstruction (Lossy Q < 85)
// ============================================================================

void rgb_to_ycbcr420(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride, uint8_t channels,
                     uint8_t* y_plane, uint8_t* cb_sub, uint8_t* cr_sub, uint8_t* alpha_plane = nullptr);

void rgb_to_ycbcr420_f32(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride, uint8_t channels,
                         float* y_plane, float* cb_sub, float* cr_sub, uint8_t* alpha_plane = nullptr);

void ycbcr420_to_rgb(const uint8_t* y_plane, const uint8_t* cb_sub, const uint8_t* cr_sub,
                     const uint8_t* alpha_plane, uint32_t width, uint32_t height, uint8_t channels,
                     uint8_t* rgb, size_t row_stride);

// ============================================================================
// 3. Chroma-from-Luma (CfL) (Lossy 4:4:4)
// ============================================================================

int16_t compute_cfl_alpha(const uint8_t* y_plane, const uint8_t* c_plane, size_t count);
void cfl_forward(const uint8_t* y_plane, const uint8_t* c_plane, int16_t alpha, int16_t* residual, size_t count);
void cfl_inverse(const uint8_t* y_plane, const int16_t* residual, int16_t alpha, uint8_t* c_plane, size_t count);

} // namespace oxadel::color

namespace oxif {
    namespace color = ::oxadel::color;
}

#endif // OXADEL_COLOR_HPP
