/*
 * Oxadel Wavelet & CSF Quantization Engine Implementation
 */

#include "oxadel_wavelet.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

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

    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[2 * n];
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[2 * n + 1];

    // 1. Predict 1
    for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
        scratch_d[n] += kAlphaF * (scratch_s[n] + scratch_s[n + 1]);
    }
    if (n_odd > 0 && n_odd == n_even) {
        scratch_d[n_odd - 1] += kAlphaF * (2.0f * scratch_s[n_even - 1]);
    }

    // 2. Update 1
    if (n_odd > 0) {
        scratch_s[0] += kBetaF * (2.0f * scratch_d[0]);
        for (size_t n = 1; n < n_odd; ++n) {
            scratch_s[n] += kBetaF * (scratch_d[n - 1] + scratch_d[n]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] += kBetaF * (2.0f * scratch_d[n_odd - 1]);
        }
    }

    // 3. Predict 2
    for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
        scratch_d[n] += kGammaF * (scratch_s[n] + scratch_s[n + 1]);
    }
    if (n_odd > 0 && n_odd == n_even) {
        scratch_d[n_odd - 1] += kGammaF * (2.0f * scratch_s[n_even - 1]);
    }

    // 4. Update 2
    if (n_odd > 0) {
        scratch_s[0] += kDeltaF * (2.0f * scratch_d[0]);
        for (size_t n = 1; n < n_odd; ++n) {
            scratch_s[n] += kDeltaF * (scratch_d[n - 1] + scratch_d[n]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] += kDeltaF * (2.0f * scratch_d[n_odd - 1]);
        }
    }

    // 5. Scale & pack
    for (size_t n = 0; n < n_even; ++n) line[n] = scratch_s[n] * kKF;
    for (size_t n = 0; n < n_odd; ++n)  line[n_even + n] = scratch_d[n] * kIKF;
}

void lift97_inverse_1d_f32(float* line, size_t len, float* scratch_s, float* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    // 1. Unscale
    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[n] * kIKF;
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[n_even + n] * kKF;

    // 2. Inv Update 2
    if (n_odd > 0) {
        scratch_s[0] -= kDeltaF * (2.0f * scratch_d[0]);
        for (size_t n = 1; n < n_odd; ++n) {
            scratch_s[n] -= kDeltaF * (scratch_d[n - 1] + scratch_d[n]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] -= kDeltaF * (2.0f * scratch_d[n_odd - 1]);
        }
    }

    // 3. Inv Predict 2
    for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
        scratch_d[n] -= kGammaF * (scratch_s[n] + scratch_s[n + 1]);
    }
    if (n_odd > 0 && n_odd == n_even) {
        scratch_d[n_odd - 1] -= kGammaF * (2.0f * scratch_s[n_even - 1]);
    }

    // 4. Inv Update 1
    if (n_odd > 0) {
        scratch_s[0] -= kBetaF * (2.0f * scratch_d[0]);
        for (size_t n = 1; n < n_odd; ++n) {
            scratch_s[n] -= kBetaF * (scratch_d[n - 1] + scratch_d[n]);
        }
        if (n_even > n_odd) {
            scratch_s[n_even - 1] -= kBetaF * (2.0f * scratch_d[n_odd - 1]);
        }
    }

    // 5. Inv Predict 1
    for (size_t n = 0; n + 1 < n_even && n < n_odd; ++n) {
        scratch_d[n] -= kAlphaF * (scratch_s[n] + scratch_s[n + 1]);
    }
    if (n_odd > 0 && n_odd == n_even) {
        scratch_d[n_odd - 1] -= kAlphaF * (2.0f * scratch_s[n_even - 1]);
    }

    // Recombine
    for (size_t n = 0; n < n_even; ++n) line[2 * n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[2 * n + 1] = scratch_d[n];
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
    float stack_s[512];
    float stack_d[512];
    std::vector<float> heap_line, heap_s, heap_d;

    float* scratch_line = stack_line;
    float* scratch_s = stack_s;
    float* scratch_d = stack_d;
    if (max_dim > 1024) {
        heap_line.resize(max_dim);
        heap_s.resize((max_dim + 1) / 2);
        heap_d.resize((max_dim + 1) / 2);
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
            for (uint32_t x = 0; x < cur_w; ++x) {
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
    float stack_s[512];
    float stack_d[512];
    std::vector<float> heap_line, heap_s, heap_d;

    float* scratch_line = stack_line;
    float* scratch_s = stack_s;
    float* scratch_d = stack_d;
    if (max_dim > 1024) {
        heap_line.resize(max_dim);
        heap_s.resize((max_dim + 1) / 2);
        heap_d.resize((max_dim + 1) / 2);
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
            for (uint32_t x = 0; x < cur_w; ++x) {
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

double quantize_subbands_f32(const float* coefficients, int32_t* out_quantized,
                             const std::vector<SubbandRect>& bands,
                             uint8_t quality, bool is_chroma, bool is_subsampled) {
    if (!coefficients || !out_quantized) return 0.0;
    double total_sse = 0.0;

    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, is_subsampled);
        const float inv_step = 1.0f / step;

        if (b.orientation == 0) {
            // Uniform scalar quantizer on LL (zero bias)
            for (uint32_t y = 0; y < b.h; ++y) {
                const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const float* src_row = coefficients + off;
                int32_t* dst_row = out_quantized + off;
                for (uint32_t x = 0; x < b.w; ++x) {
                    const float v = src_row[x];
                    const int32_t q = static_cast<int32_t>(std::lround(v * inv_step));
                    dst_row[x] = q;
                    const double err = static_cast<double>(v) - static_cast<double>(q) * step;
                    total_sse += err * err;
                }
            }
        } else {
            // Dead-zone quantizer (T = 0.625 * step -> MMSE Laplacian centroid ~ q * step)
            const float dz = 0.625f * step;
            for (uint32_t y = 0; y < b.h; ++y) {
                const size_t off = static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const float* src_row = coefficients + off;
                int32_t* dst_row = out_quantized + off;
                for (uint32_t x = 0; x < b.w; ++x) {
                    const float v = src_row[x];
                    const float av = std::fabs(v);
                    int32_t q = 0;
                    if (av > dz) {
                        const int32_t mag = static_cast<int32_t>((av - dz) * inv_step) + 1;
                        q = (v < 0.0f) ? -mag : mag;
                    }
                    dst_row[x] = q;
                    const double recon = static_cast<double>(q) * step;
                    const double err = static_cast<double>(v) - recon;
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

    for (const auto& b : bands) {
        const float step = compute_step_size_f(b, quality, is_chroma, is_subsampled);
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
