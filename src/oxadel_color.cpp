/*
 * Oxadel Perceptual Color Engine Implementation
 */

#include "oxadel_color.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace oxadel::color {

// ============================================================================
// 1. Reversible YCoCg-R Lifting
// ============================================================================

void rgb_to_ycocg_r(const uint8_t* rgb, size_t num_pixels, uint8_t channels,
                    int16_t* y_plane, int16_t* co_plane, int16_t* cg_plane, uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !co_plane || !cg_plane) return;

    for (size_t i = 0; i < num_pixels; ++i) {
        const size_t src_idx = i * channels;
        const int16_t r = rgb[src_idx];
        const int16_t g = rgb[src_idx + 1];
        const int16_t b = rgb[src_idx + 2];

        // Forward lifting:
        // Co = R - B
        // tmp = B + (Co >> 1)
        // Cg = G - tmp
        // Y  = tmp + (Cg >> 1)
        const int16_t co = r - b;
        const int16_t tmp = b + (co >> 1);
        const int16_t cg = g - tmp;
        const int16_t y = tmp + (cg >> 1);

        y_plane[i]  = y;
        co_plane[i] = co;
        cg_plane[i] = cg;

        if (alpha_plane && channels == 4) {
            alpha_plane[i] = rgb[src_idx + 3];
        }
    }
}

void ycocg_r_to_rgb(const int16_t* y_plane, const int16_t* co_plane, const int16_t* cg_plane,
                    const uint8_t* alpha_plane, size_t num_pixels, uint8_t channels, uint8_t* rgb) {
    if (!rgb || !y_plane || !co_plane || !cg_plane) return;

    for (size_t i = 0; i < num_pixels; ++i) {
        const int16_t y  = y_plane[i];
        const int16_t co = co_plane[i];
        const int16_t cg = cg_plane[i];

        // Inverse lifting:
        // tmp = Y - (Cg >> 1)
        // G   = Cg + tmp
        // B   = tmp - (Co >> 1)
        // R   = B + Co
        const int16_t tmp = y - (cg >> 1);
        const int16_t g   = cg + tmp;
        const int16_t b   = tmp - (co >> 1);
        const int16_t r   = b + co;

        const size_t dst_idx = i * channels;
        rgb[dst_idx]     = static_cast<uint8_t>(std::clamp<int16_t>(r, 0, 255));
        rgb[dst_idx + 1] = static_cast<uint8_t>(std::clamp<int16_t>(g, 0, 255));
        rgb[dst_idx + 2] = static_cast<uint8_t>(std::clamp<int16_t>(b, 0, 255));

        if (alpha_plane && channels == 4) {
            rgb[dst_idx + 3] = alpha_plane[i];
        }
    }
}

// ============================================================================
// 2. YCbCr 4:2:0 Subsampling & Bilinear Upsampling
// ============================================================================

namespace {

inline void rgb_pixel_to_ycbcr(uint8_t r, uint8_t g, uint8_t b,
                               uint8_t& y, uint8_t& cb, uint8_t& cr) {
    // ITU-R BT.601 integer fixed-point approximation (Q16)
    const int32_t iy  =  (19595 * r + 38470 * g +  7471 * b + 32768) >> 16;
    const int32_t icb = ((-11059 * r - 21709 * g + 32768 * b + 32768) >> 16) + 128;
    const int32_t icr = (( 32768 * r - 27439 * g -  5329 * b + 32768) >> 16) + 128;

    y  = static_cast<uint8_t>(std::clamp<int32_t>(iy, 0, 255));
    cb = static_cast<uint8_t>(std::clamp<int32_t>(icb, 0, 255));
    cr = static_cast<uint8_t>(std::clamp<int32_t>(icr, 0, 255));
}

inline void ycbcr_pixel_to_rgb(uint8_t y, uint8_t cb, uint8_t cr,
                               uint8_t& r, uint8_t& g, uint8_t& b) {
    const int32_t c = static_cast<int32_t>(y);
    const int32_t d = static_cast<int32_t>(cb) - 128;
    const int32_t e = static_cast<int32_t>(cr) - 128;

    const int32_t ir = (65536 * c + 91881 * e + 32768) >> 16;
    const int32_t ig = (65536 * c - 22554 * d - 46802 * e + 32768) >> 16;
    const int32_t ib = (65536 * c + 116130 * d + 32768) >> 16;

    r = static_cast<uint8_t>(std::clamp<int32_t>(ir, 0, 255));
    g = static_cast<uint8_t>(std::clamp<int32_t>(ig, 0, 255));
    b = static_cast<uint8_t>(std::clamp<int32_t>(ib, 0, 255));
}

} // namespace

void rgb_to_ycbcr420(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride, uint8_t channels,
                     uint8_t* y_plane, uint8_t* cb_sub, uint8_t* cr_sub, uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !cb_sub || !cr_sub || width == 0 || height == 0) return;

    const uint32_t cw = (width + 1) / 2;
    const uint32_t ch = (height + 1) / 2;

    std::vector<uint8_t> cb_full(static_cast<size_t>(width) * height);
    std::vector<uint8_t> cr_full(static_cast<size_t>(width) * height);

    for (uint32_t r = 0; r < height; ++r) {
        const uint8_t* row_src = rgb + static_cast<size_t>(r) * row_stride;
        const size_t row_dst = static_cast<size_t>(r) * width;

        for (uint32_t c = 0; c < width; ++c) {
            const size_t px_idx = static_cast<size_t>(c) * channels;
            uint8_t y, cb, cr;
            rgb_pixel_to_ycbcr(row_src[px_idx], row_src[px_idx + 1], row_src[px_idx + 2], y, cb, cr);

            y_plane[row_dst + c] = y;
            cb_full[row_dst + c] = cb;
            cr_full[row_dst + c] = cr;

            if (alpha_plane && channels == 4) {
                alpha_plane[row_dst + c] = row_src[px_idx + 3];
            }
        }
    }

    // Anti-aliased 2x2 box filtering decimation
    for (uint32_t cy = 0; cy < ch; ++cy) {
        const uint32_t y0 = cy * 2;
        const uint32_t y1 = std::min(y0 + 1, height - 1);

        for (uint32_t cx = 0; cx < cw; ++cx) {
            const uint32_t x0 = cx * 2;
            const uint32_t x1 = std::min(x0 + 1, width - 1);

            const uint32_t sum_cb = static_cast<uint32_t>(cb_full[y0 * width + x0]) +
                                    static_cast<uint32_t>(cb_full[y0 * width + x1]) +
                                    static_cast<uint32_t>(cb_full[y1 * width + x0]) +
                                    static_cast<uint32_t>(cb_full[y1 * width + x1]);

            const uint32_t sum_cr = static_cast<uint32_t>(cr_full[y0 * width + x0]) +
                                    static_cast<uint32_t>(cr_full[y0 * width + x1]) +
                                    static_cast<uint32_t>(cr_full[y1 * width + x0]) +
                                    static_cast<uint32_t>(cr_full[y1 * width + x1]);

            cb_sub[cy * cw + cx] = static_cast<uint8_t>((sum_cb + 2) >> 2);
            cr_sub[cy * cw + cx] = static_cast<uint8_t>((sum_cr + 2) >> 2);
        }
    }
}

void rgb_to_ycbcr420_f32(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride, uint8_t channels,
                         float* y_plane, float* cb_sub, float* cr_sub, uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !cb_sub || !cr_sub || width == 0 || height == 0) return;

    const uint32_t cw = (width + 1) / 2;
    const uint32_t ch = (height + 1) / 2;

    std::vector<float> cb_full(static_cast<size_t>(width) * height);
    std::vector<float> cr_full(static_cast<size_t>(width) * height);

    for (uint32_t r = 0; r < height; ++r) {
        const uint8_t* row_src = rgb + static_cast<size_t>(r) * row_stride;
        const size_t row_dst = static_cast<size_t>(r) * width;

        for (uint32_t c = 0; c < width; ++c) {
            const size_t px_idx = static_cast<size_t>(c) * channels;
            const float rf = static_cast<float>(row_src[px_idx]);
            const float gf = static_cast<float>(row_src[px_idx + 1]);
            const float bf = static_cast<float>(row_src[px_idx + 2]);

            // Exact BT.601 centered around 0 ([-128, 127])
            y_plane[row_dst + c]  =  0.299000f * rf + 0.587000f * gf + 0.114000f * bf - 128.0f;
            cb_full[row_dst + c]  = -0.168736f * rf - 0.331264f * gf + 0.500000f * bf;
            cr_full[row_dst + c]  =  0.500000f * rf - 0.418688f * gf - 0.081312f * bf;

            if (alpha_plane && channels == 4) {
                alpha_plane[row_dst + c] = row_src[px_idx + 3];
            }
        }
    }

    for (uint32_t cy = 0; cy < ch; ++cy) {
        const uint32_t y0 = cy * 2;
        const uint32_t y1 = std::min(y0 + 1, height - 1);
        const float* cb_r0 = cb_full.data() + static_cast<size_t>(y0) * width;
        const float* cb_r1 = cb_full.data() + static_cast<size_t>(y1) * width;
        const float* cr_r0 = cr_full.data() + static_cast<size_t>(y0) * width;
        const float* cr_r1 = cr_full.data() + static_cast<size_t>(y1) * width;

        for (uint32_t cx = 0; cx < cw; ++cx) {
            const uint32_t x0 = cx * 2;
            const uint32_t x1 = std::min(x0 + 1, width - 1);

            cb_sub[static_cast<size_t>(cy) * cw + cx] =
                0.25f * (cb_r0[x0] + cb_r0[x1] + cb_r1[x0] + cb_r1[x1]);
            cr_sub[static_cast<size_t>(cy) * cw + cx] =
                0.25f * (cr_r0[x0] + cr_r0[x1] + cr_r1[x0] + cr_r1[x1]);
        }
    }
}

void ycbcr420_to_rgb(const uint8_t* y_plane, const uint8_t* cb_sub, const uint8_t* cr_sub,
                     const uint8_t* alpha_plane, uint32_t width, uint32_t height, uint8_t channels,
                     uint8_t* rgb, size_t row_stride) {
    if (!y_plane || !cb_sub || !cr_sub || !rgb || width == 0 || height == 0) return;

    const uint32_t cw = (width + 1) / 2;
    const uint32_t ch = (height + 1) / 2;

    // Fast exact integer 9-3-3-1 triangle upsampling (matched to 2x2 centered chroma)
    for (uint32_t r = 0; r < height; ++r) {
        uint8_t* row_dst = rgb + static_cast<size_t>(r) * row_stride;
        const size_t row_src = static_cast<size_t>(r) * width;

        const uint32_t cy_near = r >> 1;
        const uint32_t cy_far = (r & 1u)
            ? std::min(cy_near + 1, ch - 1)
            : (cy_near > 0 ? cy_near - 1 : 0);

        const uint8_t* cb_near_row = cb_sub + static_cast<size_t>(cy_near) * cw;
        const uint8_t* cb_far_row  = cb_sub + static_cast<size_t>(cy_far) * cw;
        const uint8_t* cr_near_row = cr_sub + static_cast<size_t>(cy_near) * cw;
        const uint8_t* cr_far_row  = cr_sub + static_cast<size_t>(cy_far) * cw;

        for (uint32_t c = 0; c < width; ++c) {
            const uint32_t cx_near = c >> 1;
            const uint32_t cx_far = (c & 1u)
                ? std::min(cx_near + 1, cw - 1)
                : (cx_near > 0 ? cx_near - 1 : 0);

            const uint32_t cb_val = (9u * cb_near_row[cx_near] + 3u * cb_near_row[cx_far] +
                                     3u * cb_far_row[cx_near]  + 1u * cb_far_row[cx_far] + 8u) >> 4;
            const uint32_t cr_val = (9u * cr_near_row[cx_near] + 3u * cr_near_row[cx_far] +
                                     3u * cr_far_row[cx_near]  + 1u * cr_far_row[cx_far] + 8u) >> 4;

            const size_t px_dst = static_cast<size_t>(c) * channels;
            ycbcr_pixel_to_rgb(y_plane[row_src + c], static_cast<uint8_t>(cb_val), static_cast<uint8_t>(cr_val),
                               row_dst[px_dst], row_dst[px_dst + 1], row_dst[px_dst + 2]);

            if (alpha_plane && channels == 4) {
                row_dst[px_dst + 3] = alpha_plane[row_src + c];
            }
        }
    }
}

// ============================================================================
// 3. Chroma-from-Luma (CfL) Linear Correlation
// ============================================================================

int16_t compute_cfl_alpha(const uint8_t* y_plane, const uint8_t* c_plane, size_t count) {
    if (!y_plane || !c_plane || count == 0) return 0;

    int64_t sum_y = 0;
    int64_t sum_c = 0;
    for (size_t i = 0; i < count; ++i) {
        sum_y += y_plane[i];
        sum_c += c_plane[i];
    }
    const double mean_y = static_cast<double>(sum_y) / count;
    const double mean_c = static_cast<double>(sum_c) / count;

    double cov = 0.0;
    double var_y = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double dy = y_plane[i] - mean_y;
        const double dc = c_plane[i] - mean_c;
        cov += dy * dc;
        var_y += dy * dy;
    }

    if (var_y < 1e-4) return 0;

    const double alpha = (cov / var_y) * 256.0;
    return static_cast<int16_t>(std::clamp<int32_t>(static_cast<int32_t>(std::round(alpha)), -512, 512));
}

void cfl_forward(const uint8_t* y_plane, const uint8_t* c_plane, int16_t alpha, int16_t* residual, size_t count) {
    if (!y_plane || !c_plane || !residual) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t pred = (static_cast<int32_t>(alpha) * (static_cast<int32_t>(y_plane[i]) - 128)) >> 8;
        residual[i] = static_cast<int16_t>(c_plane[i]) - static_cast<int16_t>(pred);
    }
}

void cfl_inverse(const uint8_t* y_plane, const int16_t* residual, int16_t alpha, uint8_t* c_plane, size_t count) {
    if (!y_plane || !residual || !c_plane) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t pred = (static_cast<int32_t>(alpha) * (static_cast<int32_t>(y_plane[i]) - 128)) >> 8;
        const int32_t c = static_cast<int32_t>(residual[i]) + pred;
        c_plane[i] = static_cast<uint8_t>(std::clamp<int32_t>(c, 0, 255));
    }
}

} // namespace oxadel::color
