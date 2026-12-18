/*
 * Oxadel Perceptual Color Engine Implementation
 */

#include "oxadel_color.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "oxadel_simd_avx2.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OXADEL_NEON 1
#endif

namespace oxadel::color {

// ============================================================================
// 1. Reversible YCoCg-R Lifting
// ============================================================================

void rgb_to_ycocg_r(const uint8_t* rgb, size_t num_pixels, uint8_t channels, int16_t* y_plane,
                    int16_t* co_plane, int16_t* cg_plane, uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !co_plane || !cg_plane) return;

    size_t i = 0;
#if defined(OXADEL_ENABLE_AVX2)
    if ((channels == 3 || channels == 4) && num_pixels >= 16 && oxadel::simd::has_avx2()) {
        i = oxadel::simd::rgb_to_ycocg_r_avx2(rgb, num_pixels, channels, y_plane, co_plane,
                                              cg_plane, alpha_plane);
    }
#elif defined(OXADEL_NEON)
    if (channels == 3 || channels == 4) {
        auto lift8 = [](uint8x8_t r8, uint8x8_t g8, uint8x8_t b8, int16_t* yd, int16_t* cod,
                        int16_t* cgd) {
            const int16x8_t r = vreinterpretq_s16_u16(vmovl_u8(r8));
            const int16x8_t g = vreinterpretq_s16_u16(vmovl_u8(g8));
            const int16x8_t b = vreinterpretq_s16_u16(vmovl_u8(b8));
            const int16x8_t co = vsubq_s16(r, b);
            const int16x8_t tmp = vaddq_s16(b, vshrq_n_s16(co, 1));
            const int16x8_t cg = vsubq_s16(g, tmp);
            const int16x8_t y = vaddq_s16(tmp, vshrq_n_s16(cg, 1));
            vst1q_s16(yd, y);
            vst1q_s16(cod, co);
            vst1q_s16(cgd, cg);
        };
        if (channels == 3) {
            for (; i + 16 <= num_pixels; i += 16) {
                const uint8x16x3_t px = vld3q_u8(rgb + i * 3);
                lift8(vget_low_u8(px.val[0]), vget_low_u8(px.val[1]), vget_low_u8(px.val[2]),
                      y_plane + i, co_plane + i, cg_plane + i);
                lift8(vget_high_u8(px.val[0]), vget_high_u8(px.val[1]), vget_high_u8(px.val[2]),
                      y_plane + i + 8, co_plane + i + 8, cg_plane + i + 8);
            }
        } else {
            for (; i + 16 <= num_pixels; i += 16) {
                const uint8x16x4_t px = vld4q_u8(rgb + i * 4);
                lift8(vget_low_u8(px.val[0]), vget_low_u8(px.val[1]), vget_low_u8(px.val[2]),
                      y_plane + i, co_plane + i, cg_plane + i);
                lift8(vget_high_u8(px.val[0]), vget_high_u8(px.val[1]), vget_high_u8(px.val[2]),
                      y_plane + i + 8, co_plane + i + 8, cg_plane + i + 8);
                if (alpha_plane) vst1q_u8(alpha_plane + i, px.val[3]);
            }
        }
    }
#endif

    for (; i < num_pixels; ++i) {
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

        y_plane[i] = y;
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

    size_t i = 0;
#if defined(OXADEL_ENABLE_AVX2)
    if ((channels == 3 || (channels == 4 && alpha_plane != nullptr)) && num_pixels >= 16 &&
        oxadel::simd::has_avx2()) {
        i = oxadel::simd::ycocg_r_to_rgb_avx2(y_plane, co_plane, cg_plane, alpha_plane, num_pixels,
                                              channels, rgb);
    }
#elif defined(OXADEL_NEON)
    if (channels == 3 || (channels == 4 && alpha_plane != nullptr)) {
        auto inv8 = [](const int16_t* ys, const int16_t* cos, const int16_t* cgs, uint8x8_t& r8,
                       uint8x8_t& g8, uint8x8_t& b8) {
            const int16x8_t y = vld1q_s16(ys);
            const int16x8_t co = vld1q_s16(cos);
            const int16x8_t cg = vld1q_s16(cgs);
            const int16x8_t tmp = vsubq_s16(y, vshrq_n_s16(cg, 1));
            const int16x8_t g = vaddq_s16(cg, tmp);
            const int16x8_t b = vsubq_s16(tmp, vshrq_n_s16(co, 1));
            const int16x8_t r = vaddq_s16(b, co);
            r8 = vqmovun_s16(r);
            g8 = vqmovun_s16(g);
            b8 = vqmovun_s16(b);
        };
        if (channels == 3) {
            for (; i + 16 <= num_pixels; i += 16) {
                uint8x8_t r0, g0, b0, r1, g1, b1;
                inv8(y_plane + i, co_plane + i, cg_plane + i, r0, g0, b0);
                inv8(y_plane + i + 8, co_plane + i + 8, cg_plane + i + 8, r1, g1, b1);
                uint8x16x3_t out;
                out.val[0] = vcombine_u8(r0, r1);
                out.val[1] = vcombine_u8(g0, g1);
                out.val[2] = vcombine_u8(b0, b1);
                vst3q_u8(rgb + i * 3, out);
            }
        } else {
            for (; i + 16 <= num_pixels; i += 16) {
                uint8x8_t r0, g0, b0, r1, g1, b1;
                inv8(y_plane + i, co_plane + i, cg_plane + i, r0, g0, b0);
                inv8(y_plane + i + 8, co_plane + i + 8, cg_plane + i + 8, r1, g1, b1);
                uint8x16x4_t out;
                out.val[0] = vcombine_u8(r0, r1);
                out.val[1] = vcombine_u8(g0, g1);
                out.val[2] = vcombine_u8(b0, b1);
                out.val[3] = vld1q_u8(alpha_plane + i);
                vst4q_u8(rgb + i * 4, out);
            }
        }
    }
#endif

    for (; i < num_pixels; ++i) {
        const int16_t y = y_plane[i];
        const int16_t co = co_plane[i];
        const int16_t cg = cg_plane[i];

        // Inverse lifting:
        // tmp = Y - (Cg >> 1)
        // G   = Cg + tmp
        // B   = tmp - (Co >> 1)
        // R   = B + Co
        const int16_t tmp = y - (cg >> 1);
        const int16_t g = cg + tmp;
        const int16_t b = tmp - (co >> 1);
        const int16_t r = b + co;

        const size_t dst_idx = i * channels;
        rgb[dst_idx] = static_cast<uint8_t>(std::clamp<int16_t>(r, 0, 255));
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

inline void rgb_pixel_to_ycbcr(uint8_t r, uint8_t g, uint8_t b, uint8_t& y, uint8_t& cb,
                               uint8_t& cr) {
    // ITU-R BT.601 integer fixed-point approximation (Q16)
    const int32_t iy = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
    const int32_t icb = ((-11059 * r - 21709 * g + 32768 * b + 32768) >> 16) + 128;
    const int32_t icr = ((32768 * r - 27439 * g - 5329 * b + 32768) >> 16) + 128;

    y = static_cast<uint8_t>(std::clamp<int32_t>(iy, 0, 255));
    cb = static_cast<uint8_t>(std::clamp<int32_t>(icb, 0, 255));
    cr = static_cast<uint8_t>(std::clamp<int32_t>(icr, 0, 255));
}

inline void ycbcr_pixel_to_rgb(uint8_t y, uint8_t cb, uint8_t cr, uint8_t& r, uint8_t& g,
                               uint8_t& b) {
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

}  // namespace

void rgb_to_ycbcr420(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride,
                     uint8_t channels, uint8_t* y_plane, uint8_t* cb_sub, uint8_t* cr_sub,
                     uint8_t* alpha_plane) {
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
            rgb_pixel_to_ycbcr(row_src[px_idx], row_src[px_idx + 1], row_src[px_idx + 2], y, cb,
                               cr);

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

void rgb_to_ycbcr420_f32(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride,
                         uint8_t channels, float* y_plane, float* cb_sub, float* cr_sub,
                         uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !cb_sub || !cr_sub || width == 0 || height == 0) return;

    const uint32_t cw = (width + 1) / 2;
    const uint32_t ch = (height + 1) / 2;

    // Fused single-pass 2x2 RGB -> YCbCr 4:2:0 (eliminates full-frame temporary buffers)
    for (uint32_t cy = 0; cy < ch; ++cy) {
        const uint32_t y0 = cy * 2;
        const uint32_t y1 = std::min(y0 + 1, height - 1);
        const bool has_y1 = (y0 + 1 < height);

        const uint8_t* src0 = rgb + static_cast<size_t>(y0) * row_stride;
        const uint8_t* src1 = rgb + static_cast<size_t>(y1) * row_stride;
        float* yd0 = y_plane + static_cast<size_t>(y0) * width;
        float* yd1 = y_plane + static_cast<size_t>(y1) * width;
        uint8_t* ad0 = (alpha_plane && channels == 4)
                           ? (alpha_plane + static_cast<size_t>(y0) * width)
                           : nullptr;
        uint8_t* ad1 = (alpha_plane && channels == 4)
                           ? (alpha_plane + static_cast<size_t>(y1) * width)
                           : nullptr;
        float* cbd = cb_sub + static_cast<size_t>(cy) * cw;
        float* crd = cr_sub + static_cast<size_t>(cy) * cw;

        const uint32_t full_cx = width / 2;
        uint32_t cx = 0;
#if defined(OXADEL_ENABLE_AVX2)
        if ((channels == 3 || channels == 4) && full_cx >= 8 && oxadel::simd::has_avx2()) {
            cx = oxadel::simd::rgb_to_ycbcr420_f32_rowpair_avx2(
                src0, src1, has_y1, channels, full_cx, yd0, yd1, ad0, ad1, cbd, crd);
        }
#elif defined(OXADEL_NEON)
        if (channels == 3 || channels == 4) {
            const float32x4_t v_yr = vdupq_n_f32(0.299000f);
            const float32x4_t v_yg = vdupq_n_f32(0.587000f);
            const float32x4_t v_yb = vdupq_n_f32(0.114000f);
            const float32x4_t v_128 = vdupq_n_f32(128.0f);
            const float32x4_t v_qtr = vdupq_n_f32(0.25f);
            const float32x4_t v_cbr = vdupq_n_f32(-0.168736f);
            const float32x4_t v_cbg = vdupq_n_f32(-0.331264f);
            const float32x4_t v_cbb = vdupq_n_f32(0.500000f);
            const float32x4_t v_crr = vdupq_n_f32(0.500000f);
            const float32x4_t v_crg = vdupq_n_f32(-0.418688f);
            const float32x4_t v_crb = vdupq_n_f32(-0.081312f);

            auto emit_y16 = [&](uint8x16_t r8, uint8x16_t g8, uint8x16_t b8, float* dst) {
                const uint16x8_t r_lo = vmovl_u8(vget_low_u8(r8));
                const uint16x8_t g_lo = vmovl_u8(vget_low_u8(g8));
                const uint16x8_t b_lo = vmovl_u8(vget_low_u8(b8));
                const uint16x8_t r_hi = vmovl_u8(vget_high_u8(r8));
                const uint16x8_t g_hi = vmovl_u8(vget_high_u8(g8));
                const uint16x8_t b_hi = vmovl_u8(vget_high_u8(b8));

                auto emit4 = [&](uint16x4_t rv, uint16x4_t gv, uint16x4_t bv, float* out) {
                    const float32x4_t rf = vcvtq_f32_u32(vmovl_u16(rv));
                    const float32x4_t gf = vcvtq_f32_u32(vmovl_u16(gv));
                    const float32x4_t bf = vcvtq_f32_u32(vmovl_u16(bv));
                    float32x4_t yv = vaddq_f32(vmulq_f32(v_yr, rf), vmulq_f32(v_yg, gf));
                    yv = vsubq_f32(vaddq_f32(yv, vmulq_f32(v_yb, bf)), v_128);
                    vst1q_f32(out, yv);
                };
                emit4(vget_low_u16(r_lo), vget_low_u16(g_lo), vget_low_u16(b_lo), dst);
                emit4(vget_high_u16(r_lo), vget_high_u16(g_lo), vget_high_u16(b_lo), dst + 4);
                emit4(vget_low_u16(r_hi), vget_low_u16(g_hi), vget_low_u16(b_hi), dst + 8);
                emit4(vget_high_u16(r_hi), vget_high_u16(g_hi), vget_high_u16(b_hi), dst + 12);
            };

            auto emit_c4 = [&](uint16x4_t rs, uint16x4_t gs, uint16x4_t bs, float* cb_out,
                               float* cr_out) {
                const float32x4_t rf = vmulq_f32(v_qtr, vcvtq_f32_u32(vmovl_u16(rs)));
                const float32x4_t gf = vmulq_f32(v_qtr, vcvtq_f32_u32(vmovl_u16(gs)));
                const float32x4_t bf = vmulq_f32(v_qtr, vcvtq_f32_u32(vmovl_u16(bs)));
                const float32x4_t cbv = vaddq_f32(
                    vaddq_f32(vmulq_f32(v_cbr, rf), vmulq_f32(v_cbg, gf)), vmulq_f32(v_cbb, bf));
                const float32x4_t crv = vaddq_f32(
                    vaddq_f32(vmulq_f32(v_crr, rf), vmulq_f32(v_crg, gf)), vmulq_f32(v_crb, bf));
                vst1q_f32(cb_out, cbv);
                vst1q_f32(cr_out, crv);
            };

            for (; cx + 8 <= full_cx; cx += 8) {
                const uint32_t x0 = cx * 2;
                const size_t p0 = static_cast<size_t>(x0) * channels;
                uint8x16_t r0, g0, b0, r1, g1, b1;
                if (channels == 3) {
                    const uint8x16x3_t px0 = vld3q_u8(src0 + p0);
                    const uint8x16x3_t px1 = vld3q_u8(src1 + p0);
                    r0 = px0.val[0];
                    g0 = px0.val[1];
                    b0 = px0.val[2];
                    r1 = px1.val[0];
                    g1 = px1.val[1];
                    b1 = px1.val[2];
                } else {
                    const uint8x16x4_t px0 = vld4q_u8(src0 + p0);
                    const uint8x16x4_t px1 = vld4q_u8(src1 + p0);
                    r0 = px0.val[0];
                    g0 = px0.val[1];
                    b0 = px0.val[2];
                    r1 = px1.val[0];
                    g1 = px1.val[1];
                    b1 = px1.val[2];
                    if (ad0) {
                        vst1q_u8(ad0 + x0, px0.val[3]);
                        if (has_y1) vst1q_u8(ad1 + x0, px1.val[3]);
                    }
                }
                emit_y16(r0, g0, b0, yd0 + x0);
                if (has_y1) emit_y16(r1, g1, b1, yd1 + x0);

                const uint16x8_t rsum = vaddq_u16(vpaddlq_u8(r0), vpaddlq_u8(r1));
                const uint16x8_t gsum = vaddq_u16(vpaddlq_u8(g0), vpaddlq_u8(g1));
                const uint16x8_t bsum = vaddq_u16(vpaddlq_u8(b0), vpaddlq_u8(b1));
                emit_c4(vget_low_u16(rsum), vget_low_u16(gsum), vget_low_u16(bsum), cbd + cx,
                        crd + cx);
                emit_c4(vget_high_u16(rsum), vget_high_u16(gsum), vget_high_u16(bsum), cbd + cx + 4,
                        crd + cx + 4);
            }
        }
#endif
        for (; cx < full_cx; ++cx) {
            const uint32_t x0 = cx * 2;
            const size_t p0 = static_cast<size_t>(x0) * channels;
            const size_t p1 = p0 + channels;

            const float r00 = src0[p0], g00 = src0[p0 + 1], b00 = src0[p0 + 2];
            const float r01 = src0[p1], g01 = src0[p1 + 1], b01 = src0[p1 + 2];
            const float r10 = src1[p0], g10 = src1[p0 + 1], b10 = src1[p0 + 2];
            const float r11 = src1[p1], g11 = src1[p1 + 1], b11 = src1[p1 + 2];

            yd0[x0] = 0.299000f * r00 + 0.587000f * g00 + 0.114000f * b00 - 128.0f;
            yd0[x0 + 1] = 0.299000f * r01 + 0.587000f * g01 + 0.114000f * b01 - 128.0f;
            if (has_y1) {
                yd1[x0] = 0.299000f * r10 + 0.587000f * g10 + 0.114000f * b10 - 128.0f;
                yd1[x0 + 1] = 0.299000f * r11 + 0.587000f * g11 + 0.114000f * b11 - 128.0f;
            }
            if (ad0) {
                ad0[x0] = src0[p0 + 3];
                ad0[x0 + 1] = src0[p1 + 3];
                if (has_y1) {
                    ad1[x0] = src1[p0 + 3];
                    ad1[x0 + 1] = src1[p1 + 3];
                }
            }

            const float r_avg = 0.25f * (r00 + r01 + r10 + r11);
            const float g_avg = 0.25f * (g00 + g01 + g10 + g11);
            const float b_avg = 0.25f * (b00 + b01 + b10 + b11);
            cbd[cx] = -0.168736f * r_avg - 0.331264f * g_avg + 0.500000f * b_avg;
            crd[cx] = 0.500000f * r_avg - 0.418688f * g_avg - 0.081312f * b_avg;
        }

        if (full_cx < cw) {
            const uint32_t x0 = full_cx * 2;
            const size_t p0 = static_cast<size_t>(x0) * channels;
            const float r00 = src0[p0], g00 = src0[p0 + 1], b00 = src0[p0 + 2];
            const float r10 = src1[p0], g10 = src1[p0 + 1], b10 = src1[p0 + 2];
            yd0[x0] = 0.299000f * r00 + 0.587000f * g00 + 0.114000f * b00 - 128.0f;
            if (has_y1) {
                yd1[x0] = 0.299000f * r10 + 0.587000f * g10 + 0.114000f * b10 - 128.0f;
            }
            if (ad0) {
                ad0[x0] = src0[p0 + 3];
                if (has_y1) ad1[x0] = src1[p0 + 3];
            }
            const float r_avg = 0.5f * (r00 + r10);
            const float g_avg = 0.5f * (g00 + g10);
            const float b_avg = 0.5f * (b00 + b10);
            cbd[full_cx] = -0.168736f * r_avg - 0.331264f * g_avg + 0.500000f * b_avg;
            crd[full_cx] = 0.500000f * r_avg - 0.418688f * g_avg - 0.081312f * b_avg;
        }
    }
}

void ycbcr420_to_rgb(const uint8_t* y_plane, const uint8_t* cb_sub, const uint8_t* cr_sub,
                     const uint8_t* alpha_plane, uint32_t width, uint32_t height, uint8_t channels,
                     uint8_t* rgb, size_t row_stride) {
    if (!y_plane || !cb_sub || !cr_sub || !rgb || width == 0 || height == 0) return;

    const uint32_t cw = (width + 1) / 2;
    const uint32_t ch = (height + 1) / 2;

    // Fast exact integer 9-3-3-1 triangle upsampling (branchless paired interior loop)
    for (uint32_t r = 0; r < height; ++r) {
        uint8_t* row_dst = rgb + static_cast<size_t>(r) * row_stride;
        const uint8_t* y_row = y_plane + static_cast<size_t>(r) * width;
        const uint8_t* a_row = (alpha_plane && channels == 4)
                                   ? (alpha_plane + static_cast<size_t>(r) * width)
                                   : nullptr;

        const uint32_t cy_near = r >> 1;
        const uint32_t cy_far =
            (r & 1u) ? std::min(cy_near + 1, ch - 1) : (cy_near > 0 ? cy_near - 1 : 0);

        const uint8_t* cb_nr = cb_sub + static_cast<size_t>(cy_near) * cw;
        const uint8_t* cb_fr = cb_sub + static_cast<size_t>(cy_far) * cw;
        const uint8_t* cr_nr = cr_sub + static_cast<size_t>(cy_near) * cw;
        const uint8_t* cr_fr = cr_sub + static_cast<size_t>(cy_far) * cw;

        // First pixel (c = 0)
        {
            const uint32_t cb_v = (12u * cb_nr[0] + 4u * cb_fr[0] + 8u) >> 4;
            const uint32_t cr_v = (12u * cr_nr[0] + 4u * cr_fr[0] + 8u) >> 4;
            ycbcr_pixel_to_rgb(y_row[0], static_cast<uint8_t>(cb_v), static_cast<uint8_t>(cr_v),
                               row_dst[0], row_dst[1], row_dst[2]);
            if (a_row) row_dst[3] = a_row[0];
        }

        // Branchless paired interior: (c = 2*cx + 1, c + 1 = 2*cx + 2)
        const uint32_t max_cx = (width >= 3) ? ((width - 1) / 2) : 0;
        uint32_t cx = 0;
#if defined(OXADEL_ENABLE_AVX2)
        if ((channels == 3 || (channels == 4 && a_row != nullptr)) && cw > 1 &&
            oxadel::simd::has_avx2()) {
            const uint32_t avx_cx_end = std::min(max_cx, cw - 1);
            if (avx_cx_end >= 8) {
                cx = oxadel::simd::ycbcr420_to_rgb_row_avx2(y_row, cb_nr, cb_fr, cr_nr, cr_fr,
                                                            a_row, channels, avx_cx_end, row_dst);
            }
        }
#elif defined(OXADEL_NEON)
        if ((channels == 3 || (channels == 4 && a_row != nullptr)) && cw > 1) {
            const uint32_t neon_cx_end = std::min(max_cx, cw - 1);
            const uint16x8_t v_three = vdupq_n_u16(3);
            const uint16x8_t v_eight = vdupq_n_u16(8);
            const int32x4_t v_128 = vdupq_n_s32(128);
            const int32x4_t v_half = vdupq_n_s32(32768);
            const int32x4_t v_cr_r = vdupq_n_s32(91881);
            const int32x4_t v_cb_g = vdupq_n_s32(-22554);
            const int32x4_t v_cr_g = vdupq_n_s32(-46802);
            const int32x4_t v_cb_b = vdupq_n_s32(116130);

            auto upsample16 = [&](const uint8_t* nr, const uint8_t* fr) -> uint8x16_t {
                const uint16x8_t nr0 = vmovl_u8(vld1_u8(nr));
                const uint16x8_t nr1 = vmovl_u8(vld1_u8(nr + 1));
                const uint16x8_t fr0 = vmovl_u8(vld1_u8(fr));
                const uint16x8_t fr1 = vmovl_u8(vld1_u8(fr + 1));
                const uint16x8_t v0 = vmlaq_u16(fr0, nr0, v_three);
                const uint16x8_t v1 = vmlaq_u16(fr1, nr1, v_three);
                const uint8x8_t odd =
                    vmovn_u16(vshrq_n_u16(vaddq_u16(vmlaq_u16(v1, v0, v_three), v_eight), 4));
                const uint8x8_t even =
                    vmovn_u16(vshrq_n_u16(vaddq_u16(vmlaq_u16(v0, v1, v_three), v_eight), 4));
                const uint8x8x2_t zipped = vzip_u8(odd, even);
                return vcombine_u8(zipped.val[0], zipped.val[1]);
            };

            auto convert8 = [&](uint8x8_t y8, uint8x8_t cb8, uint8x8_t cr8, uint8x8_t& r8,
                                uint8x8_t& g8, uint8x8_t& b8) {
                const uint16x8_t y16 = vmovl_u8(y8);
                const uint16x8_t cb16 = vmovl_u8(cb8);
                const uint16x8_t cr16 = vmovl_u8(cr8);

                auto cvt4 = [&](uint16x4_t y4, uint16x4_t cb4, uint16x4_t cr4, int16x4_t& r4,
                                int16x4_t& g4, int16x4_t& b4) {
                    const int32x4_t c = vshlq_n_s32(vreinterpretq_s32_u32(vmovl_u16(y4)), 16);
                    const int32x4_t d = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(cb4)), v_128);
                    const int32x4_t e = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(cr4)), v_128);
                    const int32x4_t base = vaddq_s32(c, v_half);
                    const int32x4_t ir = vshrq_n_s32(vmlaq_s32(base, v_cr_r, e), 16);
                    const int32x4_t ig =
                        vshrq_n_s32(vmlaq_s32(vmlaq_s32(base, v_cb_g, d), v_cr_g, e), 16);
                    const int32x4_t ib = vshrq_n_s32(vmlaq_s32(base, v_cb_b, d), 16);
                    r4 = vqmovn_s32(ir);
                    g4 = vqmovn_s32(ig);
                    b4 = vqmovn_s32(ib);
                };

                int16x4_t rlo, glo, blo, rhi, ghi, bhi;
                cvt4(vget_low_u16(y16), vget_low_u16(cb16), vget_low_u16(cr16), rlo, glo, blo);
                cvt4(vget_high_u16(y16), vget_high_u16(cb16), vget_high_u16(cr16), rhi, ghi, bhi);
                r8 = vqmovun_s16(vcombine_s16(rlo, rhi));
                g8 = vqmovun_s16(vcombine_s16(glo, ghi));
                b8 = vqmovun_s16(vcombine_s16(blo, bhi));
            };

            for (; cx + 8 <= neon_cx_end; cx += 8) {
                const uint32_t c1 = cx * 2 + 1;
                const uint8x16_t cb16 = upsample16(cb_nr + cx, cb_fr + cx);
                const uint8x16_t cr16 = upsample16(cr_nr + cx, cr_fr + cx);
                const uint8x16_t y16 = vld1q_u8(y_row + c1);

                uint8x8_t r0, g0, b0, r1, g1, b1;
                convert8(vget_low_u8(y16), vget_low_u8(cb16), vget_low_u8(cr16), r0, g0, b0);
                convert8(vget_high_u8(y16), vget_high_u8(cb16), vget_high_u8(cr16), r1, g1, b1);

                if (channels == 3) {
                    uint8x16x3_t out;
                    out.val[0] = vcombine_u8(r0, r1);
                    out.val[1] = vcombine_u8(g0, g1);
                    out.val[2] = vcombine_u8(b0, b1);
                    vst3q_u8(row_dst + static_cast<size_t>(c1) * 3, out);
                } else {
                    uint8x16x4_t out;
                    out.val[0] = vcombine_u8(r0, r1);
                    out.val[1] = vcombine_u8(g0, g1);
                    out.val[2] = vcombine_u8(b0, b1);
                    out.val[3] = vld1q_u8(a_row + c1);
                    vst4q_u8(row_dst + static_cast<size_t>(c1) * 4, out);
                }
            }
        }
#endif
        for (; cx < max_cx; ++cx) {
            const uint32_t c1 = cx * 2 + 1;
            const uint32_t c2 = c1 + 1;
            const uint32_t cx_next = (cx + 1 < cw) ? (cx + 1) : cx;

            const uint32_t cb_v0 = 3u * cb_nr[cx] + cb_fr[cx];
            const uint32_t cb_v1 = 3u * cb_nr[cx_next] + cb_fr[cx_next];
            const uint32_t cr_v0 = 3u * cr_nr[cx] + cr_fr[cx];
            const uint32_t cr_v1 = 3u * cr_nr[cx_next] + cr_fr[cx_next];

            const uint8_t cb_odd = static_cast<uint8_t>((3u * cb_v0 + cb_v1 + 8u) >> 4);
            const uint8_t cr_odd = static_cast<uint8_t>((3u * cr_v0 + cr_v1 + 8u) >> 4);
            const uint8_t cb_even = static_cast<uint8_t>((cb_v0 + 3u * cb_v1 + 8u) >> 4);
            const uint8_t cr_even = static_cast<uint8_t>((cr_v0 + 3u * cr_v1 + 8u) >> 4);

            uint8_t* p1 = row_dst + static_cast<size_t>(c1) * channels;
            ycbcr_pixel_to_rgb(y_row[c1], cb_odd, cr_odd, p1[0], p1[1], p1[2]);
            if (a_row) p1[3] = a_row[c1];

            uint8_t* p2 = p1 + channels;
            ycbcr_pixel_to_rgb(y_row[c2], cb_even, cr_even, p2[0], p2[1], p2[2]);
            if (a_row) p2[3] = a_row[c2];
        }

        // Last pixel if width is even (c = width - 1)
        const uint32_t last_c = max_cx * 2 + 1;
        if (last_c < width) {
            const uint32_t cx_near = last_c >> 1;
            const uint32_t cb_v = (12u * cb_nr[cx_near] + 4u * cb_fr[cx_near] + 8u) >> 4;
            const uint32_t cr_v = (12u * cr_nr[cx_near] + 4u * cr_fr[cx_near] + 8u) >> 4;
            uint8_t* pl = row_dst + static_cast<size_t>(last_c) * channels;
            ycbcr_pixel_to_rgb(y_row[last_c], static_cast<uint8_t>(cb_v),
                               static_cast<uint8_t>(cr_v), pl[0], pl[1], pl[2]);
            if (a_row) pl[3] = a_row[last_c];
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
    return static_cast<int16_t>(
        std::clamp<int32_t>(static_cast<int32_t>(std::round(alpha)), -512, 512));
}

void cfl_forward(const uint8_t* y_plane, const uint8_t* c_plane, int16_t alpha, int16_t* residual,
                 size_t count) {
    if (!y_plane || !c_plane || !residual) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t pred =
            (static_cast<int32_t>(alpha) * (static_cast<int32_t>(y_plane[i]) - 128)) >> 8;
        residual[i] = static_cast<int16_t>(c_plane[i]) - static_cast<int16_t>(pred);
    }
}

void cfl_inverse(const uint8_t* y_plane, const int16_t* residual, int16_t alpha, uint8_t* c_plane,
                 size_t count) {
    if (!y_plane || !residual || !c_plane) return;
    for (size_t i = 0; i < count; ++i) {
        const int32_t pred =
            (static_cast<int32_t>(alpha) * (static_cast<int32_t>(y_plane[i]) - 128)) >> 8;
        const int32_t c = static_cast<int32_t>(residual[i]) + pred;
        c_plane[i] = static_cast<uint8_t>(std::clamp<int32_t>(c, 0, 255));
    }
}

// ============================================================================
// 4. Perceptual Cube-Root Opsin XYB Color Space (4:4:4 Lossy)
// ============================================================================

namespace {

struct XybLuts {
    float srgb_to_lin[256];
    uint8_t lin_to_srgb[8192];

    XybLuts() {
        for (int i = 0; i < 256; ++i) {
            const double u = static_cast<double>(i) / 255.0;
            const double lin = (u <= 0.04045) ? (u / 12.92) : std::pow((u + 0.055) / 1.055, 2.4);
            srgb_to_lin[i] = static_cast<float>(lin);
        }
        for (int i = 0; i < 8192; ++i) {
            const double lin = static_cast<double>(i) / 8191.0;
            const double s =
                (lin <= 0.0031308) ? (lin * 12.92) : (1.055 * std::pow(lin, 1.0 / 2.4) - 0.055);
            const long v = std::lround(s * 255.0);
            lin_to_srgb[i] = static_cast<uint8_t>(std::clamp<long>(v, 0L, 255L));
        }
    }
};

const XybLuts& xyb_luts() {
    static const XybLuts kLuts;
    return kLuts;
}

static constexpr float kXybBias = 0.0037930732552754493f;
static constexpr float kXybBiasCbrt = 0.155954201f;
static constexpr float kXybYOffset = 0.42265f;
static constexpr float kXybYScale = 300.0f;
static constexpr float kXybXScale = 1200.0f;
static constexpr float kXybBScale = 180.0f;

}  // namespace

void rgb_to_xyb_f32(const uint8_t* rgb, uint32_t width, uint32_t height, size_t row_stride,
                    uint8_t channels, float* y_plane, float* x_plane, float* b_plane,
                    uint8_t* alpha_plane) {
    if (!rgb || !y_plane || !x_plane || !b_plane || channels < 3) return;
    const float* to_lin = xyb_luts().srgb_to_lin;

    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * row_stride;
        const size_t dst_row = static_cast<size_t>(y) * width;
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * channels;
            const float r = to_lin[px[0]];
            const float g = to_lin[px[1]];
            const float b = to_lin[px[2]];

            const float ops_l = 0.30f * r + 0.622f * g + 0.078f * b + kXybBias;
            const float ops_m = 0.23f * r + 0.692f * g + 0.078f * b + kXybBias;
            const float ops_s = 0.24342268924547819f * r + 0.20476744424496821f * g +
                                0.55180986650955360f * b + kXybBias;

            const float lc = std::cbrtf(ops_l) - kXybBiasCbrt;
            const float mc = std::cbrtf(ops_m) - kXybBiasCbrt;
            const float sc = std::cbrtf(ops_s) - kXybBiasCbrt;

            const float yv = 0.5f * (lc + mc);
            const float xv = 0.5f * (lc - mc);
            const float bv = sc - yv;

            y_plane[dst_row + x] = (yv - kXybYOffset) * kXybYScale;
            x_plane[dst_row + x] = xv * kXybXScale;
            b_plane[dst_row + x] = bv * kXybBScale;
            if (alpha_plane && channels == 4) {
                alpha_plane[dst_row + x] = px[3];
            }
        }
    }
}

void xyb_to_rgb_f32(const float* y_plane, const float* x_plane, const float* b_plane,
                    const uint8_t* alpha_plane, uint32_t width, uint32_t height, uint8_t channels,
                    uint8_t* rgb, size_t row_stride) {
    if (!y_plane || !x_plane || !b_plane || !rgb || channels < 3) return;
    const uint8_t* to_srgb = xyb_luts().lin_to_srgb;
    constexpr float kInvY = 1.0f / kXybYScale;
    constexpr float kInvX = 1.0f / kXybXScale;
    constexpr float kInvB = 1.0f / kXybBScale;

    for (uint32_t y = 0; y < height; ++y) {
        const size_t src_row = static_cast<size_t>(y) * width;
        uint8_t* dst = rgb + static_cast<size_t>(y) * row_stride;
        for (uint32_t x = 0; x < width; ++x) {
            const float yv = y_plane[src_row + x] * kInvY + kXybYOffset;
            const float xv = x_plane[src_row + x] * kInvX;
            const float bv = b_plane[src_row + x] * kInvB;

            const float lp = std::max(0.0f, yv + xv + kXybBiasCbrt);
            const float mp = std::max(0.0f, yv - xv + kXybBiasCbrt);
            const float sp = std::max(0.0f, bv + yv + kXybBiasCbrt);

            const float ops_l = lp * lp * lp - kXybBias;
            const float ops_m = mp * mp * mp - kXybBias;
            const float ops_s = sp * sp * sp - kXybBias;

            const float r = 11.031566905f * ops_l - 9.866943908f * ops_m - 0.164622997f * ops_s;
            const float g = -3.254147381f * ops_l + 4.418770378f * ops_m - 0.164622997f * ops_s;
            const float b = -3.658851287f * ops_l + 2.712923046f * ops_m + 1.945928241f * ops_s;

            const int ir = std::clamp<int>(static_cast<int>(r * 8191.0f + 0.5f), 0, 8191);
            const int ig = std::clamp<int>(static_cast<int>(g * 8191.0f + 0.5f), 0, 8191);
            const int ib = std::clamp<int>(static_cast<int>(b * 8191.0f + 0.5f), 0, 8191);

            uint8_t* px = dst + static_cast<size_t>(x) * channels;
            px[0] = to_srgb[ir];
            px[1] = to_srgb[ig];
            px[2] = to_srgb[ib];
            if (channels == 4) {
                px[3] = alpha_plane ? alpha_plane[src_row + x] : 255;
            }
        }
    }
}

}  // namespace oxadel::color
