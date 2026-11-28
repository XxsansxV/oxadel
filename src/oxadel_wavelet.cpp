/*
 * Oxadel Wavelet & CSF Quantization Engine Implementation
 */

#include "oxadel_wavelet.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OXADEL_NEON 1
#endif

namespace oxadel::wavelet {

namespace {

// Exact IEEE-754 unitary CDF 9/7 lifting constants (Daubechies-Sweldens 1998)
constexpr float kAlphaF = -1.586134342059924f;
constexpr float kBetaF  = -0.052980118572961f;
constexpr float kGammaF =  0.882911075530934f;
constexpr float kDeltaF =  0.443506852043971f;
constexpr float kKF     =  1.1496043988602418f;
constexpr float kIKF    =  0.8698644516247808f;

// ----------------------------------------------------------------------------
// 1D CDF 5/3 Lifting (Reversible Integer Lossless)
// ----------------------------------------------------------------------------

void lift53_forward_1d(int32_t* line, size_t len, int32_t* scratch_s, int32_t* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[2 * n];
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[2 * n + 1];

    // Predict: d[n] -= (s[n] + s[n+1]) >> 1
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) - ((s0 + s1) >> 1));
    }

    // Update: s[n] += (d[n-1] + d[n] + 2) >> 2
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) + ((d0 + d1 + 2) >> 2));
    }

    // Pack: low subband first, then high subband
    for (size_t n = 0; n < n_even; ++n) line[n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[n_even + n] = scratch_d[n];
}

void lift53_inverse_1d(int32_t* line, size_t len, int32_t* scratch_s, int32_t* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[n];
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[n_even + n];

    // Inv Update: s[n] -= (d[n-1] + d[n] + 2) >> 2
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) - ((d0 + d1 + 2) >> 2));
    }

    // Inv Predict: d[n] += (s[n] + s[n+1]) >> 1
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) + ((s0 + s1) >> 1));
    }

    // Recombine into original line
    for (size_t n = 0; n < n_even; ++n) line[2 * n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[2 * n + 1] = scratch_d[n];
}

// ----------------------------------------------------------------------------
// 1D CDF 9/7 Lifting (IEEE-754 Single-Precision Float, Lossy)
// ----------------------------------------------------------------------------

void lift97_forward_1d_f32(float* line, size_t len, float* scratch_s, float* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    size_t n = 0;
#if defined(OXADEL_NEON)
    for (; n + 4 <= n_odd; n += 4) {
        const float32x4x2_t pair = vld2q_f32(line + 2 * n);
        vst1q_f32(scratch_s + n, pair.val[0]);
        vst1q_f32(scratch_d + n, pair.val[1]);
    }
#endif
    for (size_t i = n; i < n_even; ++i) scratch_s[i] = line[2 * i];
    for (size_t i = n; i < n_odd; ++i)  scratch_d[i] = line[2 * i + 1];

    auto pred_1d = [&](float coeff) {
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        size_t i = 0;
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        for (; i + 4 <= limit; i += 4) {
            const float32x4_t d  = vld1q_f32(scratch_d + i);
            const float32x4_t s0 = vld1q_f32(scratch_s + i);
            const float32x4_t s1 = vld1q_f32(scratch_s + i + 1);
            vst1q_f32(scratch_d + i, vaddq_f32(d, vmulq_f32(vc, vaddq_f32(s0, s1))));
        }
#endif
        for (; i < limit; ++i) {
            scratch_d[i] += coeff * (scratch_s[i] + scratch_s[i + 1]);
        }
        if (n_odd > 0 && n_odd == n_even) {
            scratch_d[n_odd - 1] += coeff * (2.0f * scratch_s[n_even - 1]);
        }
    };

    auto upd_1d = [&](float coeff) {
        if (n_odd == 0) return;
        scratch_s[0] += coeff * (2.0f * scratch_d[0]);
        size_t i = 1;
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        for (; i + 4 <= n_odd; i += 4) {
            const float32x4_t s  = vld1q_f32(scratch_s + i);
            const float32x4_t d0 = vld1q_f32(scratch_d + i - 1);
            const float32x4_t d1 = vld1q_f32(scratch_d + i);
            vst1q_f32(scratch_s + i, vaddq_f32(s, vmulq_f32(vc, vaddq_f32(d0, d1))));
        }
#endif
        for (; i < n_odd; ++i) {
            scratch_s[i] += coeff * (scratch_d[i - 1] + scratch_d[i]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] += coeff * (2.0f * scratch_d[n_odd - 1]);
        }
    };

    // 1..4. Predict/Update lifting steps
    pred_1d(kAlphaF);
    upd_1d(kBetaF);
    pred_1d(kGammaF);
    upd_1d(kDeltaF);

    // 5. Scale & pack
    size_t i = 0;
#if defined(OXADEL_NEON)
    const float32x4_t vk = vdupq_n_f32(kKF);
    for (; i + 4 <= n_even; i += 4) {
        vst1q_f32(line + i, vmulq_f32(vld1q_f32(scratch_s + i), vk));
    }
#endif
    for (; i < n_even; ++i) line[i] = scratch_s[i] * kKF;

    i = 0;
#if defined(OXADEL_NEON)
    const float32x4_t vik = vdupq_n_f32(kIKF);
    for (; i + 4 <= n_odd; i += 4) {
        vst1q_f32(line + n_even + i, vmulq_f32(vld1q_f32(scratch_d + i), vik));
    }
#endif
    for (; i < n_odd; ++i) line[n_even + i] = scratch_d[i] * kIKF;
}

void lift97_inverse_1d_f32(float* line, size_t len, float* scratch_s, float* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    // 1. Unscale
    size_t i = 0;
#if defined(OXADEL_NEON)
    const float32x4_t vik = vdupq_n_f32(kIKF);
    for (; i + 4 <= n_even; i += 4) {
        vst1q_f32(scratch_s + i, vmulq_f32(vld1q_f32(line + i), vik));
    }
#endif
    for (; i < n_even; ++i) scratch_s[i] = line[i] * kIKF;

    i = 0;
#if defined(OXADEL_NEON)
    const float32x4_t vk = vdupq_n_f32(kKF);
    for (; i + 4 <= n_odd; i += 4) {
        vst1q_f32(scratch_d + i, vmulq_f32(vld1q_f32(line + n_even + i), vk));
    }
#endif
    for (; i < n_odd; ++i) scratch_d[i] = line[n_even + i] * kKF;

    auto inv_upd_1d = [&](float coeff) {
        if (n_odd == 0) return;
        scratch_s[0] -= coeff * (2.0f * scratch_d[0]);
        size_t j = 1;
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        for (; j + 4 <= n_odd; j += 4) {
            const float32x4_t s  = vld1q_f32(scratch_s + j);
            const float32x4_t d0 = vld1q_f32(scratch_d + j - 1);
            const float32x4_t d1 = vld1q_f32(scratch_d + j);
            vst1q_f32(scratch_s + j, vsubq_f32(s, vmulq_f32(vc, vaddq_f32(d0, d1))));
        }
#endif
        for (; j < n_odd; ++j) {
            scratch_s[j] -= coeff * (scratch_d[j - 1] + scratch_d[j]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] -= coeff * (2.0f * scratch_d[n_odd - 1]);
        }
    };

    auto inv_pred_1d = [&](float coeff) {
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        size_t j = 0;
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        for (; j + 4 <= limit; j += 4) {
            const float32x4_t d  = vld1q_f32(scratch_d + j);
            const float32x4_t s0 = vld1q_f32(scratch_s + j);
            const float32x4_t s1 = vld1q_f32(scratch_s + j + 1);
            vst1q_f32(scratch_d + j, vsubq_f32(d, vmulq_f32(vc, vaddq_f32(s0, s1))));
        }
#endif
        for (; j < limit; ++j) {
            scratch_d[j] -= coeff * (scratch_s[j] + scratch_s[j + 1]);
        }
        if (n_odd > 0 && n_odd == n_even) {
            scratch_d[n_odd - 1] -= coeff * (2.0f * scratch_s[n_even - 1]);
        }
    };

    // 2..5. Inverse lifting steps
    inv_upd_1d(kDeltaF);
    inv_pred_1d(kGammaF);
    inv_upd_1d(kBetaF);
    inv_pred_1d(kAlphaF);

    // Recombine
    size_t n = 0;
#if defined(OXADEL_NEON)
    for (; n + 4 <= n_odd; n += 4) {
        float32x4x2_t pair;
        pair.val[0] = vld1q_f32(scratch_s + n);
        pair.val[1] = vld1q_f32(scratch_d + n);
        vst2q_f32(line + 2 * n, pair);
    }
#endif
    for (size_t j = n; j < n_even; ++j) line[2 * j] = scratch_s[j];
    for (size_t j = n; j < n_odd; ++j)  line[2 * j + 1] = scratch_d[j];
}

// 8-column SIMD-friendly vertical CDF 9/7 lifting (explicit NEON on AArch64; auto-vectorizes on AVX2/SSE)
void lift97_forward_8col_f32(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                             float* scratch_s8, float* scratch_d8) {
    if (cur_h <= 1) return;
    const size_t n_even = (cur_h + 1) / 2;
    const size_t n_odd  = cur_h / 2;

    for (size_t n = 0; n < n_even; ++n) {
        std::memcpy(scratch_s8 + n * 8, coefs + static_cast<size_t>(2 * n) * width + x0, 8 * sizeof(float));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        std::memcpy(scratch_d8 + n * 8, coefs + static_cast<size_t>(2 * n + 1) * width + x0, 8 * sizeof(float));
    }

    auto add_mul_pair8 = [](float* dst, const float* a, const float* b, float coeff) {
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        vst1q_f32(dst,     vaddq_f32(vld1q_f32(dst),     vmulq_f32(vc, vaddq_f32(vld1q_f32(a),     vld1q_f32(b)))));
        vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vmulq_f32(vc, vaddq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4)))));
#else
        for (int k = 0; k < 8; ++k) dst[k] += coeff * (a[k] + b[k]);
#endif
    };
    auto add_mul_single8 = [](float* dst, const float* a, float coeff) {
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        vst1q_f32(dst,     vaddq_f32(vld1q_f32(dst),     vmulq_f32(vc, vld1q_f32(a))));
        vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vmulq_f32(vc, vld1q_f32(a + 4))));
#else
        for (int k = 0; k < 8; ++k) dst[k] += coeff * a[k];
#endif
    };

    auto pred_step = [&](float coeff) {
        for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
            add_mul_pair8(scratch_d8 + n * 8, scratch_s8 + n * 8, scratch_s8 + (n + 1) * 8, coeff);
        }
        if (n_odd > 0 && n_odd == n_even) {
            add_mul_single8(scratch_d8 + (n_odd - 1) * 8, scratch_s8 + (n_even - 1) * 8, 2.0f * coeff);
        }
    };

    auto upd_step = [&](float coeff) {
        if (n_odd == 0) return;
        const float c2 = 2.0f * coeff;
        add_mul_single8(scratch_s8, scratch_d8, c2);
        for (size_t n = 1; n < n_odd; ++n) {
            add_mul_pair8(scratch_s8 + n * 8, scratch_d8 + (n - 1) * 8, scratch_d8 + n * 8, coeff);
        }
        if (n_even > n_odd) {
            add_mul_single8(scratch_s8 + (n_even - 1) * 8, scratch_d8 + (n_odd - 1) * 8, c2);
        }
    };

    pred_step(kAlphaF);
    upd_step(kBetaF);
    pred_step(kGammaF);
    upd_step(kDeltaF);

#if defined(OXADEL_NEON)
    const float32x4_t vk = vdupq_n_f32(kKF);
    const float32x4_t vik = vdupq_n_f32(kIKF);
    for (size_t n = 0; n < n_even; ++n) {
        float* dst = coefs + static_cast<size_t>(n) * width + x0;
        const float* s = scratch_s8 + n * 8;
        vst1q_f32(dst,     vmulq_f32(vld1q_f32(s),     vk));
        vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(s + 4), vk));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        float* dst = coefs + static_cast<size_t>(n_even + n) * width + x0;
        const float* d = scratch_d8 + n * 8;
        vst1q_f32(dst,     vmulq_f32(vld1q_f32(d),     vik));
        vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(d + 4), vik));
    }
#else
    for (size_t n = 0; n < n_even; ++n) {
        float* dst = coefs + static_cast<size_t>(n) * width + x0;
        const float* s = scratch_s8 + n * 8;
        for (int k = 0; k < 8; ++k) dst[k] = s[k] * kKF;
    }
    for (size_t n = 0; n < n_odd; ++n) {
        float* dst = coefs + static_cast<size_t>(n_even + n) * width + x0;
        const float* d = scratch_d8 + n * 8;
        for (int k = 0; k < 8; ++k) dst[k] = d[k] * kIKF;
    }
#endif
}

void lift97_inverse_8col_f32(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                             float* scratch_s8, float* scratch_d8) {
    if (cur_h <= 1) return;
    const size_t n_even = (cur_h + 1) / 2;
    const size_t n_odd  = cur_h / 2;

#if defined(OXADEL_NEON)
    const float32x4_t vik = vdupq_n_f32(kIKF);
    const float32x4_t vk = vdupq_n_f32(kKF);
    for (size_t n = 0; n < n_even; ++n) {
        const float* src = coefs + static_cast<size_t>(n) * width + x0;
        float* s = scratch_s8 + n * 8;
        vst1q_f32(s,     vmulq_f32(vld1q_f32(src),     vik));
        vst1q_f32(s + 4, vmulq_f32(vld1q_f32(src + 4), vik));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        const float* src = coefs + static_cast<size_t>(n_even + n) * width + x0;
        float* d = scratch_d8 + n * 8;
        vst1q_f32(d,     vmulq_f32(vld1q_f32(src),     vk));
        vst1q_f32(d + 4, vmulq_f32(vld1q_f32(src + 4), vk));
    }
#else
    for (size_t n = 0; n < n_even; ++n) {
        const float* src = coefs + static_cast<size_t>(n) * width + x0;
        float* s = scratch_s8 + n * 8;
        for (int k = 0; k < 8; ++k) s[k] = src[k] * kIKF;
    }
    for (size_t n = 0; n < n_odd; ++n) {
        const float* src = coefs + static_cast<size_t>(n_even + n) * width + x0;
        float* d = scratch_d8 + n * 8;
        for (int k = 0; k < 8; ++k) d[k] = src[k] * kKF;
    }
#endif

    auto sub_mul_pair8 = [](float* dst, const float* a, const float* b, float coeff) {
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        vst1q_f32(dst,     vsubq_f32(vld1q_f32(dst),     vmulq_f32(vc, vaddq_f32(vld1q_f32(a),     vld1q_f32(b)))));
        vst1q_f32(dst + 4, vsubq_f32(vld1q_f32(dst + 4), vmulq_f32(vc, vaddq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4)))));
#else
        for (int k = 0; k < 8; ++k) dst[k] -= coeff * (a[k] + b[k]);
#endif
    };
    auto sub_mul_single8 = [](float* dst, const float* a, float coeff) {
#if defined(OXADEL_NEON)
        const float32x4_t vc = vdupq_n_f32(coeff);
        vst1q_f32(dst,     vsubq_f32(vld1q_f32(dst),     vmulq_f32(vc, vld1q_f32(a))));
        vst1q_f32(dst + 4, vsubq_f32(vld1q_f32(dst + 4), vmulq_f32(vc, vld1q_f32(a + 4))));
#else
        for (int k = 0; k < 8; ++k) dst[k] -= coeff * a[k];
#endif
    };

    auto inv_upd = [&](float coeff) {
        if (n_odd == 0) return;
        const float c2 = 2.0f * coeff;
        sub_mul_single8(scratch_s8, scratch_d8, c2);
        for (size_t n = 1; n < n_odd; ++n) {
            sub_mul_pair8(scratch_s8 + n * 8, scratch_d8 + (n - 1) * 8, scratch_d8 + n * 8, coeff);
        }
        if (n_even > n_odd) {
            sub_mul_single8(scratch_s8 + (n_even - 1) * 8, scratch_d8 + (n_odd - 1) * 8, c2);
        }
    };

    auto inv_pred = [&](float coeff) {
        for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
            sub_mul_pair8(scratch_d8 + n * 8, scratch_s8 + n * 8, scratch_s8 + (n + 1) * 8, coeff);
        }
        if (n_odd > 0 && n_odd == n_even) {
            sub_mul_single8(scratch_d8 + (n_odd - 1) * 8, scratch_s8 + (n_even - 1) * 8, 2.0f * coeff);
        }
    };

    inv_upd(kDeltaF);
    inv_pred(kGammaF);
    inv_upd(kBetaF);
    inv_pred(kAlphaF);

    for (size_t n = 0; n < n_even; ++n) {
        std::memcpy(coefs + static_cast<size_t>(2 * n) * width + x0, scratch_s8 + n * 8, 8 * sizeof(float));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        std::memcpy(coefs + static_cast<size_t>(2 * n + 1) * width + x0, scratch_d8 + n * 8, 8 * sizeof(float));
    }
}

} // namespace

// ============================================================================
// High-Precision Float 2D CDF 9/7 Wavelet Transforms
// ============================================================================

std::vector<float> forward_2d_f32(const float* input, uint32_t width, uint32_t height, unsigned levels) {
    if (!input || !width || !height) return {};

    const size_t total_pixels = static_cast<size_t>(width) * height;
    std::vector<float> coefs(input, input + total_pixels);

    const size_t max_dim = std::max(width, height);
    float stack_line[1024];
    float stack_s[512 * 8];
    float stack_d[512 * 8];
    std::vector<float> heap_line, heap_s, heap_d;

    float* scratch_line = stack_line;
    float* scratch_s = stack_s;
    float* scratch_d = stack_d;
    if (max_dim > 1024) {
        heap_line.resize(max_dim);
        heap_s.resize(((max_dim + 1) / 2) * 8);
        heap_d.resize(((max_dim + 1) / 2) * 8);
        scratch_line = heap_line.data();
        scratch_s = heap_s.data();
        scratch_d = heap_d.data();
    }

    uint32_t cur_w = width;
    uint32_t cur_h = height;

    for (unsigned lvl = 0; lvl < levels; ++lvl) {
        if (cur_w <= 1 && cur_h <= 1) break;

        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                float* row_ptr = coefs.data() + static_cast<size_t>(y) * width;
                lift97_forward_1d_f32(row_ptr, cur_w, scratch_s, scratch_d);
            }
        }

        if (cur_h > 1) {
            uint32_t x = 0;
            for (; x + 8 <= cur_w; x += 8) {
                lift97_forward_8col_f32(coefs.data(), width, cur_h, x, scratch_s, scratch_d);
            }
            for (; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = coefs[static_cast<size_t>(y) * width + x];
                }
                lift97_forward_1d_f32(scratch_line, cur_h, scratch_s, scratch_d);
                for (uint32_t y = 0; y < cur_h; ++y) {
                    coefs[static_cast<size_t>(y) * width + x] = scratch_line[y];
                }
            }
        }

        cur_w = (cur_w + 1) / 2;
        cur_h = (cur_h + 1) / 2;
    }

    return coefs;
}

void inverse_2d_f32(const float* coefficients, uint32_t width, uint32_t height,
                    float* output, unsigned levels) {
    if (!coefficients || !output || !width || !height) return;

    const size_t total_pixels = static_cast<size_t>(width) * height;
    if (output != coefficients) {
        std::memcpy(output, coefficients, total_pixels * sizeof(float));
    }

    const size_t max_dim = std::max(width, height);
    float stack_line[1024];
    float stack_s[512 * 8];
    float stack_d[512 * 8];
    std::vector<float> heap_line, heap_s, heap_d;

    float* scratch_line = stack_line;
    float* scratch_s = stack_s;
    float* scratch_d = stack_d;
    if (max_dim > 1024) {
        heap_line.resize(max_dim);
        heap_s.resize(((max_dim + 1) / 2) * 8);
        heap_d.resize(((max_dim + 1) / 2) * 8);
        scratch_line = heap_line.data();
        scratch_s = heap_s.data();
        scratch_d = heap_d.data();
    }

    uint32_t stack_lw[16], stack_lh[16];
    std::vector<uint32_t> heap_lw, heap_lh;
    uint32_t* level_w = stack_lw;
    uint32_t* level_h = stack_lh;
    if (levels + 1 > 16) {
        heap_lw.resize(levels + 1);
        heap_lh.resize(levels + 1);
        level_w = heap_lw.data();
        level_h = heap_lh.data();
    }

    level_w[0] = width;
    level_h[0] = height;
    for (unsigned lvl = 0; lvl < levels; ++lvl) {
        level_w[lvl + 1] = (level_w[lvl] + 1) / 2;
        level_h[lvl + 1] = (level_h[lvl] + 1) / 2;
    }

    for (int lvl = static_cast<int>(levels) - 1; lvl >= 0; --lvl) {
        const uint32_t cur_w = level_w[lvl];
        const uint32_t cur_h = level_h[lvl];
        if (cur_w <= 1 && cur_h <= 1) continue;

        if (cur_h > 1) {
            uint32_t x = 0;
            for (; x + 8 <= cur_w; x += 8) {
                lift97_inverse_8col_f32(output, width, cur_h, x, scratch_s, scratch_d);
            }
            for (; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = output[static_cast<size_t>(y) * width + x];
                }
                lift97_inverse_1d_f32(scratch_line, cur_h, scratch_s, scratch_d);
                for (uint32_t y = 0; y < cur_h; ++y) {
                    output[static_cast<size_t>(y) * width + x] = scratch_line[y];
                }
            }
        }

        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                float* row_ptr = output + static_cast<size_t>(y) * width;
                lift97_inverse_1d_f32(row_ptr, cur_w, scratch_s, scratch_d);
            }
        }
    }
}

// ============================================================================
// Integer 2D Wavelet Forward & Inverse Transforms (CDF 5/3 lossless)
// ============================================================================

std::vector<int32_t> forward_2d(const int16_t* input, uint32_t width, uint32_t height,
                                bool reversible, unsigned levels) {
    if (!input || !width || !height) return {};
    const size_t total_pixels = static_cast<size_t>(width) * height;

    if (!reversible) {
        std::vector<float> fin(total_pixels);
        for (size_t i = 0; i < total_pixels; ++i) fin[i] = static_cast<float>(input[i]);
        auto fcoefs = forward_2d_f32(fin.data(), width, height, levels);
        std::vector<int32_t> out(total_pixels);
        for (size_t i = 0; i < total_pixels; ++i) out[i] = static_cast<int32_t>(std::lround(fcoefs[i]));
        return out;
    }

    std::vector<int32_t> coefs(total_pixels);
    for (size_t i = 0; i < total_pixels; ++i) coefs[i] = input[i];

    const size_t max_dim = std::max(width, height);
    int32_t stack_scratch_line[1024];
    int32_t stack_scratch_s[512];
    int32_t stack_scratch_d[512];
    std::vector<int32_t> heap_scratch_line, heap_scratch_s, heap_scratch_d;

    int32_t* scratch_line = stack_scratch_line;
    int32_t* scratch_s = stack_scratch_s;
    int32_t* scratch_d = stack_scratch_d;

    if (max_dim > 1024) {
        heap_scratch_line.resize(max_dim);
        heap_scratch_s.resize((max_dim + 1) / 2);
        heap_scratch_d.resize((max_dim + 1) / 2);
        scratch_line = heap_scratch_line.data();
        scratch_s = heap_scratch_s.data();
        scratch_d = heap_scratch_d.data();
    }

    uint32_t cur_w = width;
    uint32_t cur_h = height;

    for (unsigned lvl = 0; lvl < levels; ++lvl) {
        if (cur_w <= 1 && cur_h <= 1) break;

        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                int32_t* row_ptr = coefs.data() + static_cast<size_t>(y) * width;
                lift53_forward_1d(row_ptr, cur_w, scratch_s, scratch_d);
            }
        }

        if (cur_h > 1) {
            for (uint32_t x = 0; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = coefs[static_cast<size_t>(y) * width + x];
                }
                lift53_forward_1d(scratch_line, cur_h, scratch_s, scratch_d);
                for (uint32_t y = 0; y < cur_h; ++y) {
                    coefs[static_cast<size_t>(y) * width + x] = scratch_line[y];
                }
            }
        }

        cur_w = (cur_w + 1) / 2;
        cur_h = (cur_h + 1) / 2;
    }

    return coefs;
}

void inverse_2d(const int32_t* coefficients, uint32_t width, uint32_t height,
                bool reversible, int16_t* output, unsigned levels) {
    if (!coefficients || !output || !width || !height) return;
    const size_t total_pixels = static_cast<size_t>(width) * height;

    if (!reversible) {
        std::vector<float> fin(total_pixels), fout(total_pixels);
        for (size_t i = 0; i < total_pixels; ++i) fin[i] = static_cast<float>(coefficients[i]);
        inverse_2d_f32(fin.data(), width, height, fout.data(), levels);
        for (size_t i = 0; i < total_pixels; ++i) {
            output[i] = static_cast<int16_t>(std::clamp<long>(std::lround(fout[i]), -32768L, 32767L));
        }
        return;
    }

    std::vector<int32_t> coefs(coefficients, coefficients + total_pixels);

    const size_t max_dim = std::max(width, height);
    int32_t stack_scratch_line[1024];
    int32_t stack_scratch_s[512];
    int32_t stack_scratch_d[512];
    std::vector<int32_t> heap_scratch_line, heap_scratch_s, heap_scratch_d;

    int32_t* scratch_line = stack_scratch_line;
    int32_t* scratch_s = stack_scratch_s;
    int32_t* scratch_d = stack_scratch_d;

    if (max_dim > 1024) {
        heap_scratch_line.resize(max_dim);
        heap_scratch_s.resize((max_dim + 1) / 2);
        heap_scratch_d.resize((max_dim + 1) / 2);
        scratch_line = heap_scratch_line.data();
        scratch_s = heap_scratch_s.data();
        scratch_d = heap_scratch_d.data();
    }

    uint32_t stack_level_w[16], stack_level_h[16];
    std::vector<uint32_t> heap_level_w, heap_level_h;
    uint32_t* level_w = stack_level_w;
    uint32_t* level_h = stack_level_h;

    if (levels + 1 > 16) {
        heap_level_w.resize(levels + 1);
        heap_level_h.resize(levels + 1);
        level_w = heap_level_w.data();
        level_h = heap_level_h.data();
    }

    level_w[0] = width;
    level_h[0] = height;
    for (unsigned lvl = 0; lvl < levels; ++lvl) {
        level_w[lvl + 1] = (level_w[lvl] + 1) / 2;
        level_h[lvl + 1] = (level_h[lvl] + 1) / 2;
    }

    for (int lvl = static_cast<int>(levels) - 1; lvl >= 0; --lvl) {
        const uint32_t cur_w = level_w[lvl];
        const uint32_t cur_h = level_h[lvl];
        if (cur_w <= 1 && cur_h <= 1) continue;

        if (cur_h > 1) {
            for (uint32_t x = 0; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = coefs[static_cast<size_t>(y) * width + x];
                }
                lift53_inverse_1d(scratch_line, cur_h, scratch_s, scratch_d);
                for (uint32_t y = 0; y < cur_h; ++y) {
                    coefs[static_cast<size_t>(y) * width + x] = scratch_line[y];
                }
            }
        }

        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                int32_t* row_ptr = coefs.data() + static_cast<size_t>(y) * width;
                lift53_inverse_1d(row_ptr, cur_w, scratch_s, scratch_d);
            }
        }
    }

    for (size_t i = 0; i < total_pixels; ++i) {
        output[i] = static_cast<int16_t>(std::clamp<int32_t>(coefs[i], -32768, 32767));
    }
}

// ============================================================================
// Subband Layout & Continuous Float CSF Quantizer
// ============================================================================

std::vector<SubbandRect> compute_subband_layout(uint32_t width, uint32_t height, unsigned levels) {
    std::vector<SubbandRect> bands;
    bands.reserve(1 + levels * 3);

    std::vector<uint32_t> lw(levels + 1), lh(levels + 1);
    lw[0] = width;
    lh[0] = height;
    for (unsigned l = 0; l < levels; ++l) {
        lw[l + 1] = (lw[l] + 1) / 2;
        lh[l + 1] = (lh[l] + 1) / 2;
    }

    bands.push_back({0, 0, 0, lw[levels], lh[levels], width, static_cast<uint8_t>(levels), 0});

    for (int lvl = static_cast<int>(levels); lvl >= 1; --lvl) {
        const uint32_t w_low  = lw[lvl];
        const uint32_t h_low  = lh[lvl];
        const uint32_t w_high = lw[lvl - 1] - w_low;
        const uint32_t h_high = lh[lvl - 1] - h_low;

        bands.push_back({0, w_low, 0,     w_high, h_low,  width, static_cast<uint8_t>(lvl), 1});
        bands.push_back({0, 0,     h_low, w_low,  h_high, width, static_cast<uint8_t>(lvl), 2});
        bands.push_back({0, w_low, h_low, w_high, h_high, width, static_cast<uint8_t>(lvl), 3});
    }

    return bands;
}

float compute_step_size_f(const SubbandRect& b, uint8_t quality, bool is_chroma, bool is_subsampled) {
    if (quality >= 100) return 1.0f;

    // Smooth, strictly monotonic continuous quantization step from Q1..Q97
    // Floor >= 1.35 ensures lossy CDF 9/7 at Q97 stays strictly smaller than lossless CDF 5/3.
    const double t = (100.0 - static_cast<double>(quality)) / 100.0;
    const double base_step = 1.35 + 56.0 * std::pow(t, 1.85);

    if (b.orientation == 0) {
        // LL band: protect smooth gradients against banding while keeping step >= 1.0
        const double mult = is_chroma ? (is_subsampled ? 0.55 : 0.75) : 0.55;
        return static_cast<float>(std::max(1.0, base_step * mult));
    }

    // Gentle CSF frequency weighting (unitary CDF 9/7 already has ~1.0 L2 norm across levels)
    const double high_q_blend = (quality > 75) ? std::min(1.0, (quality - 75.0) / 23.0) : 0.0;
    const double lvl_excess = (b.level < 3) ? static_cast<double>(3 - b.level) : 0.0;
    const double csf_scale = 1.0 + (0.14 * (1.0 - high_q_blend)) * lvl_excess;
    double mult = (b.orientation == 3) ? (1.22 * csf_scale) : csf_scale;

    if (is_chroma) {
        // 4:2:0 chroma already has 4x fewer samples and higher RGB sensitivity per sample;
        // 4:4:4 YCoCg-R/YCbCr chroma tolerates slightly coarser steps.
        mult *= is_subsampled ? 0.90 : 1.30;
    }

    return static_cast<float>(std::max(1.35, base_step * mult));
}

int32_t compute_step_size(const SubbandRect& b, uint8_t quality, bool is_chroma) {
    return std::max(1, static_cast<int32_t>(std::lround(compute_step_size_f(b, quality, is_chroma, false))));
}

namespace {

// Zero-bit causal visual masking multiplier for L1 luma detail subbands,
// derived strictly from already-dequantized L2 parent subbands (identical on encode & decode).
void build_l1_mask_map(const float* deq_coefs, const std::vector<SubbandRect>& bands,
                       uint8_t quality, std::vector<float>& out_mask,
                       uint32_t& out_mw, uint32_t& out_mh) {
    out_mask.clear();
    out_mw = 0;
    out_mh = 0;
    if (!deq_coefs || quality >= 88) return;

    const SubbandRect* hl2 = nullptr;
    const SubbandRect* lh2 = nullptr;
    const SubbandRect* hh2 = nullptr;
    for (const auto& b : bands) {
        if (b.level == 2) {
            if (b.orientation == 1) hl2 = &b;
            else if (b.orientation == 2) lh2 = &b;
            else if (b.orientation == 3) hh2 = &b;
        }
    }
    if (!hl2 || !lh2 || !hh2 || hl2->w == 0 || hl2->h == 0) return;

    const uint32_t mw = std::min({hl2->w, lh2->w, hh2->w});
    const uint32_t mh = std::min({hl2->h, lh2->h, hh2->h});
    if (mw == 0 || mh == 0) return;

    const float strength = std::min(1.0f, (88.0f - static_cast<float>(quality)) / 42.0f);
    out_mw = mw;
    out_mh = mh;
    out_mask.resize(static_cast<size_t>(mw) * mh);

    for (uint32_t py = 0; py < mh; ++py) {
        const float* r_hl = deq_coefs + static_cast<size_t>(hl2->y + py) * hl2->total_stride + hl2->x;
        const float* r_lh = deq_coefs + static_cast<size_t>(lh2->y + py) * lh2->total_stride + lh2->x;
        const float* r_hh = deq_coefs + static_cast<size_t>(hh2->y + py) * hh2->total_stride + hh2->x;
        float* mrow = out_mask.data() + static_cast<size_t>(py) * mw;
        for (uint32_t px = 0; px < mw; ++px) {
            // Local mid-frequency texture energy (Weber-Fechner contrast masking):
            // - Smooth regions (low E): slightly finer step (protects gradients/bokeh -> higher SSIM)
            // - Heavy isotropic texture (high E): coarser step (masks high-freq noise -> saves bits)
            const float e = std::fabs(r_hl[px]) + std::fabs(r_lh[px]) + std::fabs(r_hh[px]);
            float mult = 1.0f;
            if (e < 8.0f) {
                const float smooth_t = (8.0f - e) * (1.0f / 8.0f);
                mult = 1.0f - 0.12f * strength * smooth_t;
            } else if (e > 28.0f) {
                const float tex_t = std::min(1.0f, (e - 28.0f) * (1.0f / 70.0f));
                mult = 1.0f + 0.30f * strength * tex_t;
            }
            mrow[px] = mult;
        }
    }
}

} // namespace

double quantize_subbands_f32(const float* coefficients, int32_t* out_quantized,
                             const std::vector<SubbandRect>& bands,
                             uint8_t quality, bool is_chroma, bool is_subsampled,
                             float* out_dequantized) {
    if (!coefficients || !out_quantized) return 0.0;
    double total_sse = 0.0;

    // Need a local dequantized buffer if visual masking is active on L1 luma and caller didn't supply one
    std::vector<float> local_deq;
    float* deq_buf = out_dequantized;
    const bool use_masking = (!is_chroma && quality < 88);
    if (use_masking && !deq_buf && !bands.empty()) {
        // Compute full buffer size from band layout
        uint32_t max_w = 0, max_h = 0;
        for (const auto& b : bands) {
            max_w = std::max(max_w, b.x + b.w);
            max_h = std::max(max_h, b.y + b.h);
        }
        local_deq.resize(static_cast<size_t>(max_w) * max_h, 0.0f);
        deq_buf = local_deq.data();
    }

    std::vector<float> l1_mask;
    uint32_t mask_w = 0, mask_h = 0;
    bool mask_built = false;

    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, is_subsampled);

        if (b.orientation == 0) {
            const float inv_step = 1.0f / step;
            for (uint32_t y = 0; y < b.h; ++y) {
                const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const float* src_row = coefficients + off;
                int32_t* dst_row = out_quantized + off;
                float* deq_row = deq_buf ? (deq_buf + off) : nullptr;
                for (uint32_t x = 0; x < b.w; ++x) {
                    const float v = src_row[x];
                    const int32_t q = static_cast<int32_t>(std::lround(v * inv_step));
                    dst_row[x] = q;
                    const float recon = static_cast<float>(q) * step;
                    if (deq_row) deq_row[x] = recon;
                    const double err = static_cast<double>(v) - static_cast<double>(recon);
                    total_sse += err * err;
                }
            }
        } else if (use_masking && b.level == 1) {
            if (!mask_built) {
                build_l1_mask_map(deq_buf, bands, quality, l1_mask, mask_w, mask_h);
                mask_built = true;
            }
            if (!l1_mask.empty()) {
                for (uint32_t y = 0; y < b.h; ++y) {
                    const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                    const float* src_row = coefficients + off;
                    int32_t* dst_row = out_quantized + off;
                    float* deq_row = deq_buf ? (deq_buf + off) : nullptr;
                    const uint32_t py = std::min(y >> 1, mask_h - 1);
                    const float* mrow = l1_mask.data() + static_cast<size_t>(py) * mask_w;
                    for (uint32_t x = 0; x < b.w; ++x) {
                        const uint32_t px = std::min(x >> 1, mask_w - 1);
                        const float lstep = std::max(1.35f, step * mrow[px]);
                        const float inv_lstep = 1.0f / lstep;
                        const float dz = 0.625f * lstep;
                        const float v = src_row[x];
                        const float av = std::fabs(v);
                        int32_t q = 0;
                        if (av > dz) {
                            const int32_t mag = static_cast<int32_t>((av - dz) * inv_lstep) + 1;
                            q = (v < 0.0f) ? -mag : mag;
                        }
                        dst_row[x] = q;
                        const float recon = static_cast<float>(q) * lstep;
                        if (deq_row) deq_row[x] = recon;
                        const double err = static_cast<double>(v) - static_cast<double>(recon);
                        total_sse += err * err;
                    }
                }
                continue;
            }
            // Fallthrough if no L2 parent exists (tiny tile)
            const float inv_step = 1.0f / step;
            const float dz = 0.625f * step;
            for (uint32_t y = 0; y < b.h; ++y) {
                const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const float* src_row = coefficients + off;
                int32_t* dst_row = out_quantized + off;
                float* deq_row = deq_buf ? (deq_buf + off) : nullptr;
                for (uint32_t x = 0; x < b.w; ++x) {
                    const float v = src_row[x];
                    const float av = std::fabs(v);
                    int32_t q = 0;
                    if (av > dz) {
                        const int32_t mag = static_cast<int32_t>((av - dz) * inv_step) + 1;
                        q = (v < 0.0f) ? -mag : mag;
                    }
                    dst_row[x] = q;
                    const float recon = static_cast<float>(q) * step;
                    if (deq_row) deq_row[x] = recon;
                    const double err = static_cast<double>(v) - static_cast<double>(recon);
                    total_sse += err * err;
                }
            }
        } else {
            const float inv_step = 1.0f / step;
            const float dz = 0.625f * step;
            for (uint32_t y = 0; y < b.h; ++y) {
                const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const float* src_row = coefficients + off;
                int32_t* dst_row = out_quantized + off;
                float* deq_row = deq_buf ? (deq_buf + off) : nullptr;
                for (uint32_t x = 0; x < b.w; ++x) {
                    const float v = src_row[x];
                    const float av = std::fabs(v);
                    int32_t q = 0;
                    if (av > dz) {
                        const int32_t mag = static_cast<int32_t>((av - dz) * inv_step) + 1;
                        q = (v < 0.0f) ? -mag : mag;
                    }
                    dst_row[x] = q;
                    const float recon = static_cast<float>(q) * step;
                    if (deq_row) deq_row[x] = recon;
                    const double err = static_cast<double>(v) - static_cast<double>(recon);
                    total_sse += err * err;
                }
            }
        }
    }

    return total_sse;
}

void dequantize_subbands_f32(const int32_t* quantized, float* out_coefficients,
                             const std::vector<SubbandRect>& bands,
                             uint8_t quality, bool is_chroma, bool is_subsampled) {
    if (!quantized || !out_coefficients) return;

    const bool use_masking = (!is_chroma && quality < 88);
    std::vector<float> l1_mask;
    uint32_t mask_w = 0, mask_h = 0;
    bool mask_built = false;

    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, is_subsampled);
        if (use_masking && b.level == 1) {
            if (!mask_built) {
                build_l1_mask_map(out_coefficients, bands, quality, l1_mask, mask_w, mask_h);
                mask_built = true;
            }
            if (!l1_mask.empty()) {
                for (uint32_t y = 0; y < b.h; ++y) {
                    const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                    const int32_t* src_row = quantized + off;
                    float* dst_row = out_coefficients + off;
                    const uint32_t py = std::min(y >> 1, mask_h - 1);
                    const float* mrow = l1_mask.data() + static_cast<size_t>(py) * mask_w;
                    for (uint32_t x = 0; x < b.w; ++x) {
                        const uint32_t px = std::min(x >> 1, mask_w - 1);
                        const float lstep = std::max(1.35f, step * mrow[px]);
                        dst_row[x] = static_cast<float>(src_row[x]) * lstep;
                    }
                }
                continue;
            }
        }
        for (uint32_t y = 0; y < b.h; ++y) {
            const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            const int32_t* src_row = quantized + off;
            float* dst_row = out_coefficients + off;
            for (uint32_t x = 0; x < b.w; ++x) {
                dst_row[x] = static_cast<float>(src_row[x]) * step;
            }
        }
    }
}

void quantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                       uint8_t quality, bool is_chroma) {
    if (!coefficients || quality >= 100) return;
    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, false);
        const float inv_step = 1.0f / step;
        const float dz = (b.orientation == 0) ? (0.5f * step) : (0.625f * step);
        for (uint32_t y = 0; y < b.h; ++y) {
            int32_t* row = coefficients + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                const float v = static_cast<float>(row[x]);
                const float av = std::fabs(v);
                if (av <= dz) {
                    row[x] = 0;
                } else {
                    const int32_t mag = static_cast<int32_t>((av - dz) * inv_step) + 1;
                    row[x] = (v < 0.0f) ? -mag : mag;
                }
            }
        }
    }
}

void dequantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                         uint8_t quality, bool is_chroma) {
    if (!coefficients || quality >= 100) return;
    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, false);
        for (uint32_t y = 0; y < b.h; ++y) {
            int32_t* row = coefficients + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                row[x] = static_cast<int32_t>(std::lround(static_cast<float>(row[x]) * step));
            }
        }
    }
}

// ============================================================================
// Wavelet-Domain Chroma-from-Luma (CfL)
// ============================================================================

namespace {

const SubbandRect* find_matching_y_band(const std::vector<SubbandRect>& bands_y,
                                        const SubbandRect& bc) {
    if (bc.orientation == 0 || bc.w == 0 || bc.h == 0) return nullptr;
    for (const auto& by : bands_y) {
        if (by.orientation == bc.orientation && by.w == bc.w && by.h == bc.h) {
            return &by;
        }
    }
    return nullptr;
}

} // namespace

int8_t compute_wavelet_cfl_alpha(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                                 const float* c_orig, const std::vector<SubbandRect>& bands_c) {
    if (!y_deq || !c_orig) return 0;

    double num = 0.0;
    double den = 0.0;
    for (const auto& bc : bands_c) {
        const SubbandRect* by = find_matching_y_band(bands_y, bc);
        if (!by) continue;
        for (uint32_t y = 0; y < bc.h; ++y) {
            const float* y_row = y_deq + static_cast<size_t>(by->y + y) * by->total_stride + by->x;
            const float* c_row = c_orig + static_cast<size_t>(bc.y + y) * bc.total_stride + bc.x;
            for (uint32_t x = 0; x < bc.w; ++x) {
                const double yv = y_row[x];
                const double cv = c_row[x];
                num += yv * cv;
                den += yv * yv;
            }
        }
    }

    if (den < 100.0) return 0;
    const double alpha = num / den;
    // Shrink slightly toward zero if correlation is weak (prevents overfitting)
    const int32_t q6 = static_cast<int32_t>(std::lround(alpha * 64.0));
    if (std::abs(q6) < 3) return 0;
    return static_cast<int8_t>(std::clamp<int32_t>(q6, -127, 127));
}

void apply_wavelet_cfl_forward(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                               float* c_coefs, const std::vector<SubbandRect>& bands_c,
                               int8_t alpha_q6) {
    if (!y_deq || !c_coefs || alpha_q6 == 0) return;
    const float alpha = static_cast<float>(alpha_q6) * (1.0f / 64.0f);

    for (const auto& bc : bands_c) {
        const SubbandRect* by = find_matching_y_band(bands_y, bc);
        if (!by) continue;
        for (uint32_t y = 0; y < bc.h; ++y) {
            const float* y_row = y_deq + static_cast<size_t>(by->y + y) * by->total_stride + by->x;
            float* c_row = c_coefs + static_cast<size_t>(bc.y + y) * bc.total_stride + bc.x;
            for (uint32_t x = 0; x < bc.w; ++x) {
                c_row[x] -= alpha * y_row[x];
            }
        }
    }
}

void apply_wavelet_cfl_inverse(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                               float* c_coefs, const std::vector<SubbandRect>& bands_c,
                               int8_t alpha_q6) {
    if (!y_deq || !c_coefs || alpha_q6 == 0) return;
    const float alpha = static_cast<float>(alpha_q6) * (1.0f / 64.0f);

    for (const auto& bc : bands_c) {
        const SubbandRect* by = find_matching_y_band(bands_y, bc);
        if (!by) continue;
        for (uint32_t y = 0; y < bc.h; ++y) {
            const float* y_row = y_deq + static_cast<size_t>(by->y + y) * by->total_stride + by->x;
            float* c_row = c_coefs + static_cast<size_t>(bc.y + y) * bc.total_stride + bc.x;
            for (uint32_t x = 0; x < bc.w; ++x) {
                c_row[x] += alpha * y_row[x];
            }
        }
    }
}

} // namespace oxadel::wavelet
