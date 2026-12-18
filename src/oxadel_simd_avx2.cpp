/*
 * Oxadel Runtime-Dispatched x86-64 AVX2 SIMD Kernels Implementation
 *
 * Compiled with -mavx2 -ffp-contract=off (GCC/Clang) or /arch:AVX2 (MSVC).
 * NEVER call functions in this file without checking oxadel::simd::has_avx2().
 */

#include "oxadel_simd_avx2.hpp"

#if defined(OXADEL_ENABLE_AVX2)

#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace oxadel::simd {

namespace {

// Exact IEEE-754 unitary CDF 9/7 lifting constants (matching src/oxadel_wavelet.cpp)
constexpr float kAlphaF = -1.586134342059924f;
constexpr float kBetaF = -0.052980118572961f;
constexpr float kGammaF = 0.882911075530934f;
constexpr float kDeltaF = 0.443506852043971f;
constexpr float kKF = 1.1496043988602418f;
constexpr float kIKF = 0.8698644516247808f;

inline void load_rgb16(const uint8_t* src, __m128i& r, __m128i& g, __m128i& b) {
    const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0));
    const __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
    const __m128i c2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));

    const __m128i mr0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mr1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    const __m128i mr2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

    const __m128i mg0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mg1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
    const __m128i mg2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

    const __m128i mb0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i mb1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
    const __m128i mb2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

    r = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(c0, mr0), _mm_shuffle_epi8(c1, mr1)),
                     _mm_shuffle_epi8(c2, mr2));
    g = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(c0, mg0), _mm_shuffle_epi8(c1, mg1)),
                     _mm_shuffle_epi8(c2, mg2));
    b = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(c0, mb0), _mm_shuffle_epi8(c1, mb1)),
                     _mm_shuffle_epi8(c2, mb2));
}

inline void store_rgb16(__m128i r, __m128i g, __m128i b, uint8_t* dst) {
    const __m128i m0r = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i m0g = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i m0b = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);

    const __m128i m1r = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
    const __m128i m1g = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
    const __m128i m1b = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);

    const __m128i m2r =
        _mm_setr_epi8(-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1);
    const __m128i m2g =
        _mm_setr_epi8(-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1);
    const __m128i m2b =
        _mm_setr_epi8(10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15);

    const __m128i o0 = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(r, m0r), _mm_shuffle_epi8(g, m0g)), _mm_shuffle_epi8(b, m0b));
    const __m128i o1 = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(r, m1r), _mm_shuffle_epi8(g, m1g)), _mm_shuffle_epi8(b, m1b));
    const __m128i o2 = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(r, m2r), _mm_shuffle_epi8(g, m2g)), _mm_shuffle_epi8(b, m2b));

    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), o0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), o1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), o2);
}

inline void load_rgba16(const uint8_t* src, __m128i& r, __m128i& g, __m128i& b, __m128i& a) {
    const __m128i sh = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i p0 =
        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0)), sh);
    const __m128i p1 =
        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16)), sh);
    const __m128i p2 =
        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32)), sh);
    const __m128i p3 =
        _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48)), sh);
    const __m128i rg01 = _mm_unpacklo_epi32(p0, p1);  // [r0..3, r4..7, g0..3, g4..7]
    const __m128i rg23 = _mm_unpacklo_epi32(p2, p3);  // [r8..11, r12..15, g8..11, g12..15]
    const __m128i ba01 = _mm_unpackhi_epi32(p0, p1);  // [b0..3, b4..7, a0..3, a4..7]
    const __m128i ba23 = _mm_unpackhi_epi32(p2, p3);  // [b8..11, b12..15, a8..11, a12..15]
    r = _mm_unpacklo_epi64(rg01, rg23);
    g = _mm_unpackhi_epi64(rg01, rg23);
    b = _mm_unpacklo_epi64(ba01, ba23);
    a = _mm_unpackhi_epi64(ba01, ba23);
}

inline void store_rgba16(__m128i r, __m128i g, __m128i b, __m128i a, uint8_t* dst) {
    const __m128i rg_lo = _mm_unpacklo_epi8(r, g);
    const __m128i rg_hi = _mm_unpackhi_epi8(r, g);
    const __m128i ba_lo = _mm_unpacklo_epi8(b, a);
    const __m128i ba_hi = _mm_unpackhi_epi8(b, a);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), _mm_unpacklo_epi16(rg_lo, ba_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi16(rg_lo, ba_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), _mm_unpacklo_epi16(rg_hi, ba_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48), _mm_unpackhi_epi16(rg_hi, ba_hi));
}

}  // namespace

// ============================================================================
// 1. CDF 9/7 Wavelet Lifting (Strict Non-FMA for Cross-Arch Bit-Exactness)
// ============================================================================

void lift97_forward_1d_avx2(float* line, size_t len, float* scratch_s, float* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd = len / 2;

    size_t n = 0;
    const __m256i perm = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for (; n + 8 <= n_odd; n += 8) {
        const __m256 a = _mm256_loadu_ps(line + 2 * n);
        const __m256 b = _mm256_loadu_ps(line + 2 * n + 8);
        const __m256 ev = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 od = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
        _mm256_storeu_ps(scratch_s + n, _mm256_permutevar8x32_ps(ev, perm));
        _mm256_storeu_ps(scratch_d + n, _mm256_permutevar8x32_ps(od, perm));
    }
    for (size_t i = n; i < n_even; ++i) scratch_s[i] = line[2 * i];
    for (size_t i = n; i < n_odd; ++i) scratch_d[i] = line[2 * i + 1];

    auto pred_1d = [&](float coeff) {
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        const __m256 vc = _mm256_set1_ps(coeff);
        size_t i = 0;
        for (; i + 8 <= limit; i += 8) {
            const __m256 d = _mm256_loadu_ps(scratch_d + i);
            const __m256 s0 = _mm256_loadu_ps(scratch_s + i);
            const __m256 s1 = _mm256_loadu_ps(scratch_s + i + 1);
            const __m256 res = _mm256_add_ps(d, _mm256_mul_ps(vc, _mm256_add_ps(s0, s1)));
            _mm256_storeu_ps(scratch_d + i, res);
        }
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
        const __m256 vc = _mm256_set1_ps(coeff);
        size_t i = 1;
        for (; i + 8 <= n_odd; i += 8) {
            const __m256 s = _mm256_loadu_ps(scratch_s + i);
            const __m256 d0 = _mm256_loadu_ps(scratch_d + i - 1);
            const __m256 d1 = _mm256_loadu_ps(scratch_d + i);
            const __m256 res = _mm256_add_ps(s, _mm256_mul_ps(vc, _mm256_add_ps(d0, d1)));
            _mm256_storeu_ps(scratch_s + i, res);
        }
        for (; i < n_odd; ++i) {
            scratch_s[i] += coeff * (scratch_d[i - 1] + scratch_d[i]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] += coeff * (2.0f * scratch_d[n_odd - 1]);
        }
    };

    pred_1d(kAlphaF);
    upd_1d(kBetaF);
    pred_1d(kGammaF);
    upd_1d(kDeltaF);

    const __m256 vk = _mm256_set1_ps(kKF);
    size_t i = 0;
    for (; i + 8 <= n_even; i += 8) {
        _mm256_storeu_ps(line + i, _mm256_mul_ps(_mm256_loadu_ps(scratch_s + i), vk));
    }
    for (; i < n_even; ++i) line[i] = scratch_s[i] * kKF;

    const __m256 vik = _mm256_set1_ps(kIKF);
    i = 0;
    for (; i + 8 <= n_odd; i += 8) {
        _mm256_storeu_ps(line + n_even + i, _mm256_mul_ps(_mm256_loadu_ps(scratch_d + i), vik));
    }
    for (; i < n_odd; ++i) line[n_even + i] = scratch_d[i] * kIKF;
}

void lift97_inverse_1d_avx2(float* line, size_t len, float* scratch_s, float* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd = len / 2;

    const __m256 vik = _mm256_set1_ps(kIKF);
    size_t i = 0;
    for (; i + 8 <= n_even; i += 8) {
        _mm256_storeu_ps(scratch_s + i, _mm256_mul_ps(_mm256_loadu_ps(line + i), vik));
    }
    for (; i < n_even; ++i) scratch_s[i] = line[i] * kIKF;

    const __m256 vk = _mm256_set1_ps(kKF);
    i = 0;
    for (; i + 8 <= n_odd; i += 8) {
        _mm256_storeu_ps(scratch_d + i, _mm256_mul_ps(_mm256_loadu_ps(line + n_even + i), vk));
    }
    for (; i < n_odd; ++i) scratch_d[i] = line[n_even + i] * kKF;

    auto inv_upd_1d = [&](float coeff) {
        if (n_odd == 0) return;
        scratch_s[0] -= coeff * (2.0f * scratch_d[0]);
        const __m256 vc = _mm256_set1_ps(coeff);
        size_t j = 1;
        for (; j + 8 <= n_odd; j += 8) {
            const __m256 s = _mm256_loadu_ps(scratch_s + j);
            const __m256 d0 = _mm256_loadu_ps(scratch_d + j - 1);
            const __m256 d1 = _mm256_loadu_ps(scratch_d + j);
            const __m256 res = _mm256_sub_ps(s, _mm256_mul_ps(vc, _mm256_add_ps(d0, d1)));
            _mm256_storeu_ps(scratch_s + j, res);
        }
        for (; j < n_odd; ++j) {
            scratch_s[j] -= coeff * (scratch_d[j - 1] + scratch_d[j]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] -= coeff * (2.0f * scratch_d[n_odd - 1]);
        }
    };

    auto inv_pred_1d = [&](float coeff) {
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        const __m256 vc = _mm256_set1_ps(coeff);
        size_t j = 0;
        for (; j + 8 <= limit; j += 8) {
            const __m256 d = _mm256_loadu_ps(scratch_d + j);
            const __m256 s0 = _mm256_loadu_ps(scratch_s + j);
            const __m256 s1 = _mm256_loadu_ps(scratch_s + j + 1);
            const __m256 res = _mm256_sub_ps(d, _mm256_mul_ps(vc, _mm256_add_ps(s0, s1)));
            _mm256_storeu_ps(scratch_d + j, res);
        }
        for (; j < limit; ++j) {
            scratch_d[j] -= coeff * (scratch_s[j] + scratch_s[j + 1]);
        }
        if (n_odd > 0 && n_odd == n_even) {
            scratch_d[n_odd - 1] -= coeff * (2.0f * scratch_s[n_even - 1]);
        }
    };

    inv_upd_1d(kDeltaF);
    inv_pred_1d(kGammaF);
    inv_upd_1d(kBetaF);
    inv_pred_1d(kAlphaF);

    size_t n = 0;
    for (; n + 8 <= n_odd; n += 8) {
        const __m256 ev = _mm256_loadu_ps(scratch_s + n);
        const __m256 od = _mm256_loadu_ps(scratch_d + n);
        const __m256 lo = _mm256_unpacklo_ps(ev, od);
        const __m256 hi = _mm256_unpackhi_ps(ev, od);
        _mm256_storeu_ps(line + 2 * n, _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(line + 2 * n + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
    for (size_t j = n; j < n_even; ++j) line[2 * j] = scratch_s[j];
    for (size_t j = n; j < n_odd; ++j) line[2 * j + 1] = scratch_d[j];
}

void lift97_forward_8col_avx2(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                              float* scratch_s8, float* scratch_d8) {
    if (cur_h <= 1) return;
    const size_t n_even = (cur_h + 1) / 2;
    const size_t n_odd = cur_h / 2;

    for (size_t n = 0; n < n_even; ++n) {
        _mm256_storeu_ps(scratch_s8 + n * 8,
                         _mm256_loadu_ps(coefs + static_cast<size_t>(2 * n) * width + x0));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        _mm256_storeu_ps(scratch_d8 + n * 8,
                         _mm256_loadu_ps(coefs + static_cast<size_t>(2 * n + 1) * width + x0));
    }

    auto pred_step = [&](float coeff) {
        const __m256 vc = _mm256_set1_ps(coeff);
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        for (size_t n = 0; n < limit; ++n) {
            float* dst = scratch_d8 + n * 8;
            const __m256 d = _mm256_loadu_ps(dst);
            const __m256 s0 = _mm256_loadu_ps(scratch_s8 + n * 8);
            const __m256 s1 = _mm256_loadu_ps(scratch_s8 + (n + 1) * 8);
            _mm256_storeu_ps(dst, _mm256_add_ps(d, _mm256_mul_ps(vc, _mm256_add_ps(s0, s1))));
        }
        if (n_odd > 0 && n_odd == n_even) {
            const __m256 vc2 = _mm256_set1_ps(2.0f * coeff);
            float* dst = scratch_d8 + (n_odd - 1) * 8;
            const __m256 d = _mm256_loadu_ps(dst);
            const __m256 s = _mm256_loadu_ps(scratch_s8 + (n_even - 1) * 8);
            _mm256_storeu_ps(dst, _mm256_add_ps(d, _mm256_mul_ps(vc2, s)));
        }
    };

    auto upd_step = [&](float coeff) {
        if (n_odd == 0) return;
        const __m256 vc = _mm256_set1_ps(coeff);
        const __m256 vc2 = _mm256_set1_ps(2.0f * coeff);
        {
            const __m256 s = _mm256_loadu_ps(scratch_s8);
            const __m256 d = _mm256_loadu_ps(scratch_d8);
            _mm256_storeu_ps(scratch_s8, _mm256_add_ps(s, _mm256_mul_ps(vc2, d)));
        }
        for (size_t n = 1; n < n_odd; ++n) {
            float* dst = scratch_s8 + n * 8;
            const __m256 s = _mm256_loadu_ps(dst);
            const __m256 d0 = _mm256_loadu_ps(scratch_d8 + (n - 1) * 8);
            const __m256 d1 = _mm256_loadu_ps(scratch_d8 + n * 8);
            _mm256_storeu_ps(dst, _mm256_add_ps(s, _mm256_mul_ps(vc, _mm256_add_ps(d0, d1))));
        }
        if (n_even > n_odd) {
            float* dst = scratch_s8 + (n_even - 1) * 8;
            const __m256 s = _mm256_loadu_ps(dst);
            const __m256 d = _mm256_loadu_ps(scratch_d8 + (n_odd - 1) * 8);
            _mm256_storeu_ps(dst, _mm256_add_ps(s, _mm256_mul_ps(vc2, d)));
        }
    };

    pred_step(kAlphaF);
    upd_step(kBetaF);
    pred_step(kGammaF);
    upd_step(kDeltaF);

    const __m256 vk = _mm256_set1_ps(kKF);
    const __m256 vik = _mm256_set1_ps(kIKF);
    for (size_t n = 0; n < n_even; ++n) {
        _mm256_storeu_ps(coefs + static_cast<size_t>(n) * width + x0,
                         _mm256_mul_ps(_mm256_loadu_ps(scratch_s8 + n * 8), vk));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        _mm256_storeu_ps(coefs + static_cast<size_t>(n_even + n) * width + x0,
                         _mm256_mul_ps(_mm256_loadu_ps(scratch_d8 + n * 8), vik));
    }
}

void lift97_inverse_8col_avx2(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                              float* scratch_s8, float* scratch_d8) {
    if (cur_h <= 1) return;
    const size_t n_even = (cur_h + 1) / 2;
    const size_t n_odd = cur_h / 2;

    const __m256 vik = _mm256_set1_ps(kIKF);
    const __m256 vk = _mm256_set1_ps(kKF);
    for (size_t n = 0; n < n_even; ++n) {
        _mm256_storeu_ps(
            scratch_s8 + n * 8,
            _mm256_mul_ps(_mm256_loadu_ps(coefs + static_cast<size_t>(n) * width + x0), vik));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        _mm256_storeu_ps(
            scratch_d8 + n * 8,
            _mm256_mul_ps(_mm256_loadu_ps(coefs + static_cast<size_t>(n_even + n) * width + x0),
                          vk));
    }

    auto inv_upd = [&](float coeff) {
        if (n_odd == 0) return;
        const __m256 vc = _mm256_set1_ps(coeff);
        const __m256 vc2 = _mm256_set1_ps(2.0f * coeff);
        {
            const __m256 s = _mm256_loadu_ps(scratch_s8);
            const __m256 d = _mm256_loadu_ps(scratch_d8);
            _mm256_storeu_ps(scratch_s8, _mm256_sub_ps(s, _mm256_mul_ps(vc2, d)));
        }
        for (size_t n = 1; n < n_odd; ++n) {
            float* dst = scratch_s8 + n * 8;
            const __m256 s = _mm256_loadu_ps(dst);
            const __m256 d0 = _mm256_loadu_ps(scratch_d8 + (n - 1) * 8);
            const __m256 d1 = _mm256_loadu_ps(scratch_d8 + n * 8);
            _mm256_storeu_ps(dst, _mm256_sub_ps(s, _mm256_mul_ps(vc, _mm256_add_ps(d0, d1))));
        }
        if (n_even > n_odd) {
            float* dst = scratch_s8 + (n_even - 1) * 8;
            const __m256 s = _mm256_loadu_ps(dst);
            const __m256 d = _mm256_loadu_ps(scratch_d8 + (n_odd - 1) * 8);
            _mm256_storeu_ps(dst, _mm256_sub_ps(s, _mm256_mul_ps(vc2, d)));
        }
    };

    auto inv_pred = [&](float coeff) {
        const __m256 vc = _mm256_set1_ps(coeff);
        const size_t limit = (n_even > 0) ? std::min(n_even - 1, n_odd) : 0;
        for (size_t n = 0; n < limit; ++n) {
            float* dst = scratch_d8 + n * 8;
            const __m256 d = _mm256_loadu_ps(dst);
            const __m256 s0 = _mm256_loadu_ps(scratch_s8 + n * 8);
            const __m256 s1 = _mm256_loadu_ps(scratch_s8 + (n + 1) * 8);
            _mm256_storeu_ps(dst, _mm256_sub_ps(d, _mm256_mul_ps(vc, _mm256_add_ps(s0, s1))));
        }
        if (n_odd > 0 && n_odd == n_even) {
            const __m256 vc2 = _mm256_set1_ps(2.0f * coeff);
            float* dst = scratch_d8 + (n_odd - 1) * 8;
            const __m256 d = _mm256_loadu_ps(dst);
            const __m256 s = _mm256_loadu_ps(scratch_s8 + (n_even - 1) * 8);
            _mm256_storeu_ps(dst, _mm256_sub_ps(d, _mm256_mul_ps(vc2, s)));
        }
    };

    inv_upd(kDeltaF);
    inv_pred(kGammaF);
    inv_upd(kBetaF);
    inv_pred(kAlphaF);

    for (size_t n = 0; n < n_even; ++n) {
        _mm256_storeu_ps(coefs + static_cast<size_t>(2 * n) * width + x0,
                         _mm256_loadu_ps(scratch_s8 + n * 8));
    }
    for (size_t n = 0; n < n_odd; ++n) {
        _mm256_storeu_ps(coefs + static_cast<size_t>(2 * n + 1) * width + x0,
                         _mm256_loadu_ps(scratch_d8 + n * 8));
    }
}

// ============================================================================
// 2. GF(2^8) Anti-Rot Parity Accumulate (32 bytes/iter via vpshufb)
// ============================================================================

size_t gf_accumulate_parity_avx2(uint8_t* p0, uint8_t* p1, const uint8_t* src, size_t len,
                                 const uint8_t lo_tbl[16], const uint8_t hi_tbl[16]) {
    size_t b = 0;
    if (len < 32) return 0;

    const __m256i t_lo =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo_tbl)));
    const __m256i t_hi =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hi_tbl)));
    const __m256i mask = _mm256_set1_epi8(0x0F);

    for (; b + 32 <= len; b += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + b));
        const __m256i cur0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + b));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + b), _mm256_xor_si256(cur0, v));

        const __m256i lo_idx = _mm256_and_si256(v, mask);
        const __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        const __m256i prod =
            _mm256_xor_si256(_mm256_shuffle_epi8(t_lo, lo_idx), _mm256_shuffle_epi8(t_hi, hi_idx));
        const __m256i cur1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + b));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + b), _mm256_xor_si256(cur1, prod));
    }
    return b;
}

// ============================================================================
// 3. Reversible YCoCg-R Lifting (16 pixels/iter)
// ============================================================================

size_t rgb_to_ycocg_r_avx2(const uint8_t* rgb, size_t num_pixels, uint8_t channels,
                           int16_t* y_plane, int16_t* co_plane, int16_t* cg_plane,
                           uint8_t* alpha_plane) {
    if (channels != 3 && channels != 4) return 0;
    size_t i = 0;

    for (; i + 16 <= num_pixels; i += 16) {
        const uint8_t* s = rgb + i * channels;
        __m128i r8, g8, b8;
        if (channels == 3) {
            load_rgb16(s, r8, g8, b8);
        } else {
            __m128i a8;
            load_rgba16(s, r8, g8, b8, a8);
            if (alpha_plane) _mm_storeu_si128(reinterpret_cast<__m128i*>(alpha_plane + i), a8);
        }
        const __m256i r = _mm256_cvtepu8_epi16(r8);
        const __m256i g = _mm256_cvtepu8_epi16(g8);
        const __m256i b = _mm256_cvtepu8_epi16(b8);

        const __m256i co = _mm256_sub_epi16(r, b);
        const __m256i tmp = _mm256_add_epi16(b, _mm256_srai_epi16(co, 1));
        const __m256i cg = _mm256_sub_epi16(g, tmp);
        const __m256i y = _mm256_add_epi16(tmp, _mm256_srai_epi16(cg, 1));

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_plane + i), y);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(co_plane + i), co);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cg_plane + i), cg);
    }
    return i;
}

size_t ycocg_r_to_rgb_avx2(const int16_t* y_plane, const int16_t* co_plane, const int16_t* cg_plane,
                           const uint8_t* alpha_plane, size_t num_pixels, uint8_t channels,
                           uint8_t* rgb) {
    if (channels != 3 && !(channels == 4 && alpha_plane != nullptr)) return 0;
    size_t i = 0;

    for (; i + 16 <= num_pixels; i += 16) {
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_plane + i));
        const __m256i co = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(co_plane + i));
        const __m256i cg = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg_plane + i));

        const __m256i tmp = _mm256_sub_epi16(y, _mm256_srai_epi16(cg, 1));
        const __m256i g = _mm256_add_epi16(cg, tmp);
        const __m256i b = _mm256_sub_epi16(tmp, _mm256_srai_epi16(co, 1));
        const __m256i r = _mm256_add_epi16(b, co);

        const __m128i r8 =
            _mm_packus_epi16(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
        const __m128i g8 =
            _mm_packus_epi16(_mm256_castsi256_si128(g), _mm256_extracti128_si256(g, 1));
        const __m128i b8 =
            _mm_packus_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));

        if (channels == 3) {
            store_rgb16(r8, g8, b8, rgb + i * 3);
        } else {
            const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(alpha_plane + i));
            store_rgba16(r8, g8, b8, a8, rgb + i * 4);
        }
    }
    return i;
}

// ============================================================================
// 4. Fused RGB -> YCbCr 4:2:0 Float32 (8 chroma cols = 16 pixels/iter)
// ============================================================================

uint32_t rgb_to_ycbcr420_f32_rowpair_avx2(const uint8_t* src0, const uint8_t* src1, bool has_y1,
                                          uint8_t channels, uint32_t full_cx, float* yd0,
                                          float* yd1, uint8_t* ad0, uint8_t* ad1, float* cbd,
                                          float* crd) {
    if (channels != 3 && channels != 4) return 0;

    const __m256 v_yr = _mm256_set1_ps(0.299000f);
    const __m256 v_yg = _mm256_set1_ps(0.587000f);
    const __m256 v_yb = _mm256_set1_ps(0.114000f);
    const __m256 v_128 = _mm256_set1_ps(128.0f);
    const __m256 v_qtr = _mm256_set1_ps(0.25f);
    const __m256 v_cbr = _mm256_set1_ps(-0.168736f);
    const __m256 v_cbg = _mm256_set1_ps(-0.331264f);
    const __m256 v_cbb = _mm256_set1_ps(0.500000f);
    const __m256 v_crr = _mm256_set1_ps(0.500000f);
    const __m256 v_crg = _mm256_set1_ps(-0.418688f);
    const __m256 v_crb = _mm256_set1_ps(-0.081312f);
    const __m256i v_ones16 = _mm256_set1_epi16(1);

    auto emit_y16 = [&](__m128i r8, __m128i g8, __m128i b8, float* dst) {
        const __m256 rf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r8));
        const __m256 gf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g8));
        const __m256 bf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
        __m256 y0 = _mm256_add_ps(_mm256_mul_ps(v_yr, rf0), _mm256_mul_ps(v_yg, gf0));
        y0 = _mm256_sub_ps(_mm256_add_ps(y0, _mm256_mul_ps(v_yb, bf0)), v_128);
        _mm256_storeu_ps(dst, y0);

        const __m256 rf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r8, 8)));
        const __m256 gf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(g8, 8)));
        const __m256 bf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b8, 8)));
        __m256 y1 = _mm256_add_ps(_mm256_mul_ps(v_yr, rf1), _mm256_mul_ps(v_yg, gf1));
        y1 = _mm256_sub_ps(_mm256_add_ps(y1, _mm256_mul_ps(v_yb, bf1)), v_128);
        _mm256_storeu_ps(dst + 8, y1);
    };

    uint32_t cx = 0;
    for (; cx + 8 <= full_cx; cx += 8) {
        const uint32_t x0 = cx * 2;
        const uint8_t* p0 = src0 + static_cast<size_t>(x0) * channels;
        const uint8_t* p1 = src1 + static_cast<size_t>(x0) * channels;
        __m128i r0, g0, b0, r1, g1, b1;
        if (channels == 3) {
            load_rgb16(p0, r0, g0, b0);
            load_rgb16(p1, r1, g1, b1);
        } else {
            __m128i a0, a1;
            load_rgba16(p0, r0, g0, b0, a0);
            load_rgba16(p1, r1, g1, b1, a1);
            if (ad0) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(ad0 + x0), a0);
                if (has_y1) _mm_storeu_si128(reinterpret_cast<__m128i*>(ad1 + x0), a1);
            }
        }

        emit_y16(r0, g0, b0, yd0 + x0);
        if (has_y1) emit_y16(r1, g1, b1, yd1 + x0);

        // Pairwise 2x2 sum: _mm256_madd_epi16(cvtepu8_epi16(v), 1) sums adjacent pairs into 8x
        // int32!
        const __m256i rsum =
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(r0), v_ones16),
                             _mm256_madd_epi16(_mm256_cvtepu8_epi16(r1), v_ones16));
        const __m256i gsum =
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(g0), v_ones16),
                             _mm256_madd_epi16(_mm256_cvtepu8_epi16(g1), v_ones16));
        const __m256i bsum =
            _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepu8_epi16(b0), v_ones16),
                             _mm256_madd_epi16(_mm256_cvtepu8_epi16(b1), v_ones16));

        const __m256 rf = _mm256_mul_ps(v_qtr, _mm256_cvtepi32_ps(rsum));
        const __m256 gf = _mm256_mul_ps(v_qtr, _mm256_cvtepi32_ps(gsum));
        const __m256 bf = _mm256_mul_ps(v_qtr, _mm256_cvtepi32_ps(bsum));

        const __m256 cbv =
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(v_cbr, rf), _mm256_mul_ps(v_cbg, gf)),
                          _mm256_mul_ps(v_cbb, bf));
        const __m256 crv =
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(v_crr, rf), _mm256_mul_ps(v_crg, gf)),
                          _mm256_mul_ps(v_crb, bf));
        _mm256_storeu_ps(cbd + cx, cbv);
        _mm256_storeu_ps(crd + cx, crv);
    }
    return cx;
}

// ============================================================================
// 5. Fused YCbCr 4:2:0 9-3-3-1 Upsample + BT.601 -> RGB/RGBA (16 pixels/iter)
// ============================================================================

uint32_t ycbcr420_to_rgb_row_avx2(const uint8_t* y_row, const uint8_t* cb_nr, const uint8_t* cb_fr,
                                  const uint8_t* cr_nr, const uint8_t* cr_fr, const uint8_t* a_row,
                                  uint8_t channels, uint32_t simd_cx_end, uint8_t* row_dst) {
    if (channels != 3 && !(channels == 4 && a_row != nullptr)) return 0;

    const __m128i v_eight = _mm_set1_epi16(8);
    const __m256i v_128 = _mm256_set1_epi32(128);
    const __m256i v_half = _mm256_set1_epi32(32768);
    const __m256i v_cr_r = _mm256_set1_epi32(91881);
    const __m256i v_cb_g = _mm256_set1_epi32(-22554);
    const __m256i v_cr_g = _mm256_set1_epi32(-46802);
    const __m256i v_cb_b = _mm256_set1_epi32(116130);

    auto upsample16_to_s16 = [&](const uint8_t* nr, const uint8_t* fr) -> __m256i {
        const __m128i nr0 =
            _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(nr)));
        const __m128i nr1 =
            _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(nr + 1)));
        const __m128i fr0 =
            _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(fr)));
        const __m128i fr1 =
            _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(fr + 1)));

        // v0 = 3 * nr0 + fr0; v1 = 3 * nr1 + fr1
        const __m128i v0 = _mm_add_epi16(_mm_add_epi16(nr0, _mm_slli_epi16(nr0, 1)), fr0);
        const __m128i v1 = _mm_add_epi16(_mm_add_epi16(nr1, _mm_slli_epi16(nr1, 1)), fr1);

        // odd = (3*v0 + v1 + 8) >> 4; even = (v0 + 3*v1 + 8) >> 4
        const __m128i odd = _mm_srli_epi16(
            _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(v0, _mm_slli_epi16(v0, 1)), v1), v_eight), 4);
        const __m128i even = _mm_srli_epi16(
            _mm_add_epi16(_mm_add_epi16(v0, _mm_add_epi16(v1, _mm_slli_epi16(v1, 1))), v_eight), 4);

        const __m128i lo = _mm_unpacklo_epi16(odd, even);  // pixels 0..7
        const __m128i hi = _mm_unpackhi_epi16(odd, even);  // pixels 8..15
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    };

    auto cvt8 = [&](__m128i y16, __m128i cb16, __m128i cr16, __m256i& r32, __m256i& g32,
                    __m256i& b32) {
        const __m256i c = _mm256_slli_epi32(_mm256_cvtepi16_epi32(y16), 16);
        const __m256i d = _mm256_sub_epi32(_mm256_cvtepi16_epi32(cb16), v_128);
        const __m256i e = _mm256_sub_epi32(_mm256_cvtepi16_epi32(cr16), v_128);
        const __m256i base = _mm256_add_epi32(c, v_half);
        r32 = _mm256_srai_epi32(_mm256_add_epi32(base, _mm256_mullo_epi32(v_cr_r, e)), 16);
        g32 = _mm256_srai_epi32(
            _mm256_add_epi32(_mm256_add_epi32(base, _mm256_mullo_epi32(v_cb_g, d)),
                             _mm256_mullo_epi32(v_cr_g, e)),
            16);
        b32 = _mm256_srai_epi32(_mm256_add_epi32(base, _mm256_mullo_epi32(v_cb_b, d)), 16);
    };

    auto pack16_u8 = [](__m256i lo32, __m256i hi32) -> __m128i {
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo32, hi32), 0xD8);
        return _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
    };

    uint32_t cx = 0;
    for (; cx + 8 <= simd_cx_end; cx += 8) {
        const uint32_t c1 = cx * 2 + 1;
        const __m256i cb16 = upsample16_to_s16(cb_nr + cx, cb_fr + cx);
        const __m256i cr16 = upsample16_to_s16(cr_nr + cx, cr_fr + cx);
        const __m256i y16 =
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y_row + c1)));

        __m256i r0, g0, b0, r1, g1, b1;
        cvt8(_mm256_castsi256_si128(y16), _mm256_castsi256_si128(cb16),
             _mm256_castsi256_si128(cr16), r0, g0, b0);
        cvt8(_mm256_extracti128_si256(y16, 1), _mm256_extracti128_si256(cb16, 1),
             _mm256_extracti128_si256(cr16, 1), r1, g1, b1);

        const __m128i r8 = pack16_u8(r0, r1);
        const __m128i g8 = pack16_u8(g0, g1);
        const __m128i b8 = pack16_u8(b0, b1);

        if (channels == 3) {
            store_rgb16(r8, g8, b8, row_dst + static_cast<size_t>(c1) * 3);
        } else {
            const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_row + c1));
            store_rgba16(r8, g8, b8, a8, row_dst + static_cast<size_t>(c1) * 4);
        }
    }
    return cx;
}

// ============================================================================
// 6. Edge-Preserving Loop Filter (EPF) RGB Span (16 pixels/iter)
// ============================================================================

uint32_t epf_filter_span_rgb_avx2(uint8_t* dst_row, const uint8_t* up_row, const uint8_t* mid_row,
                                  const uint8_t* next_row, uint32_t x_start, uint32_t x_end,
                                  int32_t sigma, int32_t center_w) {
    const __m256i v_sigma = _mm256_set1_epi16(static_cast<int16_t>(sigma));
    const __m256i v_cw = _mm256_set1_epi16(static_cast<int16_t>(center_w));
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256 v_one = _mm256_set1_ps(1.0f);

    auto edge_weight = [&](__m256i nr, __m256i ng, __m256i nb, __m256i cr, __m256i cg,
                           __m256i cb) -> __m256i {
        const __m256i dr = _mm256_abs_epi16(_mm256_sub_epi16(nr, cr));
        const __m256i dg = _mm256_abs_epi16(_mm256_sub_epi16(ng, cg));
        const __m256i db = _mm256_abs_epi16(_mm256_sub_epi16(nb, cb));
        const __m256i sum = _mm256_add_epi16(_mm256_add_epi16(dr, db), _mm256_slli_epi16(dg, 1));
        const __m256i d = _mm256_srai_epi16(sum, 2);
        return _mm256_max_epi16(_mm256_sub_epi16(v_sigma, d), v_zero);
    };

    uint32_t x = x_start;
    for (; x + 16 <= x_end; x += 16) {
        const size_t off = static_cast<size_t>(x) * 3;
        __m128i cr8, cg8, cb8, lr8, lg8, lb8, rr8, rg8, rb8, ur8, ug8, ub8, dr8, dg8, db8;
        load_rgb16(mid_row + off, cr8, cg8, cb8);
        load_rgb16(mid_row + off - 3, lr8, lg8, lb8);
        load_rgb16(mid_row + off + 3, rr8, rg8, rb8);
        load_rgb16(up_row + off, ur8, ug8, ub8);
        load_rgb16(next_row + off, dr8, dg8, db8);

        const __m256i cr = _mm256_cvtepu8_epi16(cr8);
        const __m256i cg = _mm256_cvtepu8_epi16(cg8);
        const __m256i cb = _mm256_cvtepu8_epi16(cb8);
        const __m256i lr = _mm256_cvtepu8_epi16(lr8);
        const __m256i lg = _mm256_cvtepu8_epi16(lg8);
        const __m256i lb = _mm256_cvtepu8_epi16(lb8);
        const __m256i rr = _mm256_cvtepu8_epi16(rr8);
        const __m256i rg = _mm256_cvtepu8_epi16(rg8);
        const __m256i rb = _mm256_cvtepu8_epi16(rb8);
        const __m256i ur = _mm256_cvtepu8_epi16(ur8);
        const __m256i ug = _mm256_cvtepu8_epi16(ug8);
        const __m256i ub = _mm256_cvtepu8_epi16(ub8);
        const __m256i dr = _mm256_cvtepu8_epi16(dr8);
        const __m256i dg = _mm256_cvtepu8_epi16(dg8);
        const __m256i db = _mm256_cvtepu8_epi16(db8);

        const __m256i wl = edge_weight(lr, lg, lb, cr, cg, cb);
        const __m256i wr = edge_weight(rr, rg, rb, cr, cg, cb);
        const __m256i wu = edge_weight(ur, ug, ub, cr, cg, cb);
        const __m256i wd = edge_weight(dr, dg, db, cr, cg, cb);

        const __m256i wsum = _mm256_add_epi16(
            v_cw, _mm256_add_epi16(_mm256_add_epi16(wl, wr), _mm256_add_epi16(wu, wd)));
        const __m256 inv_lo = _mm256_div_ps(
            v_one, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(wsum))));
        const __m256 inv_hi = _mm256_div_ps(
            v_one, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(wsum, 1))));

        auto blend_ch = [&](__m256i vc, __m256i vl, __m256i vr, __m256i vu, __m256i vd) -> __m128i {
            __m256i acc = _mm256_mullo_epi16(v_cw, vc);
            acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(wl, vl));
            acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(wr, vr));
            acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(wu, vu));
            acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(wd, vd));

            const __m256i r_lo = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc))), inv_lo));
            const __m256i r_hi = _mm256_cvtps_epi32(_mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc, 1))),
                inv_hi));
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r_lo, r_hi), 0xD8);
            return _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        };

        const __m128i out_r = blend_ch(cr, lr, rr, ur, dr);
        const __m128i out_g = blend_ch(cg, lg, rg, ug, dg);
        const __m128i out_b = blend_ch(cb, lb, rb, ub, db);
        store_rgb16(out_r, out_g, out_b, dst_row + off);
    }
    return x;
}

}  // namespace oxadel::simd

#endif  // OXADEL_ENABLE_AVX2
