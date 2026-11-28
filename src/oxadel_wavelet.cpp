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

// Q14 fixed-point coefficients for CDF 9/7 lifting (scale = 16384)
constexpr int32_t kAlpha = -25987; // -1.586134342 * 16384
constexpr int32_t kBeta  = -868;   // -0.052980118 * 16384
constexpr int32_t kGamma = 14465;  //  0.882911076 * 16384
constexpr int32_t kDelta = 7266;   //  0.443506852 * 16384
constexpr int32_t kK     = 18835;  //  1.149604398 * 16384
constexpr int32_t kIK    = 14252;  //  0.869864452 * 16384
constexpr int32_t kRound = 8192;   //  16384 / 2
constexpr int32_t kShift = 14;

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
        const int32_t s0 = scratch_s[n];
        const int32_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] -= (s0 + s1) >> 1;
    }

    // Update: s[n] += (d[n-1] + d[n] + 2) >> 2
    for (size_t n = 0; n < n_even; ++n) {
        const int32_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int32_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] += (d0 + d1 + 2) >> 2;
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
        const int32_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int32_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] -= (d0 + d1 + 2) >> 2;
    }

    // Inv Predict: d[n] += (s[n] + s[n+1]) >> 1
    for (size_t n = 0; n < n_odd; ++n) {
        const int32_t s0 = scratch_s[n];
        const int32_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] += (s0 + s1) >> 1;
    }

    // Recombine into original line
    for (size_t n = 0; n < n_even; ++n) line[2 * n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[2 * n + 1] = scratch_d[n];
}

// ----------------------------------------------------------------------------
// 1D CDF 9/7 Lifting (Fixed-Point Q14 Lossy)
// ----------------------------------------------------------------------------

void lift97_forward_1d(int32_t* line, size_t len, int32_t* scratch_s, int32_t* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[2 * n];
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[2 * n + 1];

    auto mul_shift = [](int32_t coeff, int64_t val) -> int32_t {
        return static_cast<int32_t>((static_cast<int64_t>(coeff) * val + kRound) >> kShift);
    };

    // 1. Predict 1: d[n] += (alpha * (s[n] + s[n+1]) + kRound) >> kShift
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) + mul_shift(kAlpha, s0 + s1));
    }

    // 2. Update 1: s[n] += (beta * (d[n-1] + d[n]) + kRound) >> kShift
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) + mul_shift(kBeta, d0 + d1));
    }

    // 3. Predict 2: d[n] += (gamma * (s[n] + s[n+1]) + kRound) >> kShift
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) + mul_shift(kGamma, s0 + s1));
    }

    // 4. Update 2: s[n] += (delta * (d[n-1] + d[n]) + kRound) >> kShift
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) + mul_shift(kDelta, d0 + d1));
    }

    // 5. Scale: s[n] *= K, d[n] *= 1/K
    for (size_t n = 0; n < n_even; ++n) {
        scratch_s[n] = mul_shift(kK, scratch_s[n]);
    }
    for (size_t n = 0; n < n_odd; ++n) {
        scratch_d[n] = mul_shift(kIK, scratch_d[n]);
    }

    // Pack: low subband first, then high subband
    for (size_t n = 0; n < n_even; ++n) line[n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[n_even + n] = scratch_d[n];
}

void lift97_inverse_1d(int32_t* line, size_t len, int32_t* scratch_s, int32_t* scratch_d) {
    if (len <= 1) return;
    const size_t n_even = (len + 1) / 2;
    const size_t n_odd  = len / 2;

    for (size_t n = 0; n < n_even; ++n) scratch_s[n] = line[n];
    for (size_t n = 0; n < n_odd; ++n)  scratch_d[n] = line[n_even + n];

    auto mul_shift = [](int32_t coeff, int64_t val) -> int32_t {
        return static_cast<int32_t>((static_cast<int64_t>(coeff) * val + kRound) >> kShift);
    };

    // 1. Unscale: s[n] *= 1/K, d[n] *= K
    for (size_t n = 0; n < n_even; ++n) {
        scratch_s[n] = mul_shift(kIK, scratch_s[n]);
    }
    for (size_t n = 0; n < n_odd; ++n) {
        scratch_d[n] = mul_shift(kK, scratch_d[n]);
    }

    // 2. Inv Update 2: s[n] -= (delta * (d[n-1] + d[n]) + kRound) >> kShift
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) - mul_shift(kDelta, d0 + d1));
    }

    // 3. Inv Predict 2: d[n] -= (gamma * (s[n] + s[n+1]) + kRound) >> kShift
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) - mul_shift(kGamma, s0 + s1));
    }

    // 4. Inv Update 1: s[n] -= (beta * (d[n-1] + d[n]) + kRound) >> kShift
    for (size_t n = 0; n < n_even; ++n) {
        const int64_t d0 = (n > 0) ? scratch_d[n - 1] : scratch_d[0];
        const int64_t d1 = (n < n_odd) ? scratch_d[n] : (n_odd > 0 ? scratch_d[n_odd - 1] : 0);
        scratch_s[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_s[n]) - mul_shift(kBeta, d0 + d1));
    }

    // 5. Inv Predict 1: d[n] -= (alpha * (s[n] + s[n+1]) + kRound) >> kShift
    for (size_t n = 0; n < n_odd; ++n) {
        const int64_t s0 = scratch_s[n];
        const int64_t s1 = (n + 1 < n_even) ? scratch_s[n + 1] : scratch_s[n];
        scratch_d[n] = static_cast<int32_t>(static_cast<int64_t>(scratch_d[n]) - mul_shift(kAlpha, s0 + s1));
    }

    // Recombine into original line
    for (size_t n = 0; n < n_even; ++n) line[2 * n] = scratch_s[n];
    for (size_t n = 0; n < n_odd; ++n)  line[2 * n + 1] = scratch_d[n];
}

} // namespace

// ============================================================================
// 2D Wavelet Forward & Inverse Transforms
// ============================================================================

std::vector<int32_t> forward_2d(const int16_t* input, uint32_t width, uint32_t height,
                                bool reversible, unsigned levels) {
    if (!input || !width || !height) return {};

    const size_t total_pixels = static_cast<size_t>(width) * height;
    std::vector<int32_t> coefs(total_pixels);
    for (size_t i = 0; i < total_pixels; ++i) {
        coefs[i] = input[i];
    }

    const size_t max_dim = std::max(width, height);
    int32_t stack_scratch_line[1024];
    int32_t stack_scratch_s[512];
    int32_t stack_scratch_d[512];
    std::vector<int32_t> heap_scratch_line;
    std::vector<int32_t> heap_scratch_s;
    std::vector<int32_t> heap_scratch_d;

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

        // 1. Transform each row
        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                int32_t* row_ptr = coefs.data() + static_cast<size_t>(y) * width;
                std::memcpy(scratch_line, row_ptr, cur_w * sizeof(int32_t));
                if (reversible) {
                    lift53_forward_1d(scratch_line, cur_w, scratch_s, scratch_d);
                } else {
                    lift97_forward_1d(scratch_line, cur_w, scratch_s, scratch_d);
                }
                std::memcpy(row_ptr, scratch_line, cur_w * sizeof(int32_t));
            }
        }

        // 2. Transform each column
        if (cur_h > 1) {
            for (uint32_t x = 0; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = coefs[static_cast<size_t>(y) * width + x];
                }
                if (reversible) {
                    lift53_forward_1d(scratch_line, cur_h, scratch_s, scratch_d);
                } else {
                    lift97_forward_1d(scratch_line, cur_h, scratch_s, scratch_d);
                }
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
    std::vector<int32_t> coefs(coefficients, coefficients + total_pixels);

    const size_t max_dim = std::max(width, height);
    int32_t stack_scratch_line[1024];
    int32_t stack_scratch_s[512];
    int32_t stack_scratch_d[512];
    std::vector<int32_t> heap_scratch_line;
    std::vector<int32_t> heap_scratch_s;
    std::vector<int32_t> heap_scratch_d;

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

    // Compute dimensions at each level
    uint32_t stack_level_w[16];
    uint32_t stack_level_h[16];
    std::vector<uint32_t> heap_level_w;
    std::vector<uint32_t> heap_level_h;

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

    // Inverse transform from coarsest level to finest
    for (int lvl = static_cast<int>(levels) - 1; lvl >= 0; --lvl) {
        const uint32_t cur_w = level_w[lvl];
        const uint32_t cur_h = level_h[lvl];
        if (cur_w <= 1 && cur_h <= 1) continue;

        // 1. Inverse column transform
        if (cur_h > 1) {
            for (uint32_t x = 0; x < cur_w; ++x) {
                for (uint32_t y = 0; y < cur_h; ++y) {
                    scratch_line[y] = coefs[static_cast<size_t>(y) * width + x];
                }
                if (reversible) {
                    lift53_inverse_1d(scratch_line, cur_h, scratch_s, scratch_d);
                } else {
                    lift97_inverse_1d(scratch_line, cur_h, scratch_s, scratch_d);
                }
                for (uint32_t y = 0; y < cur_h; ++y) {
                    coefs[static_cast<size_t>(y) * width + x] = scratch_line[y];
                }
            }
        }

        // 2. Inverse row transform
        if (cur_w > 1) {
            for (uint32_t y = 0; y < cur_h; ++y) {
                int32_t* row_ptr = coefs.data() + static_cast<size_t>(y) * width;
                std::memcpy(scratch_line, row_ptr, cur_w * sizeof(int32_t));
                if (reversible) {
                    lift53_inverse_1d(scratch_line, cur_w, scratch_s, scratch_d);
                } else {
                    lift97_inverse_1d(scratch_line, cur_w, scratch_s, scratch_d);
                }
                std::memcpy(row_ptr, scratch_line, cur_w * sizeof(int32_t));
            }
        }
    }

    for (size_t i = 0; i < total_pixels; ++i) {
        output[i] = static_cast<int16_t>(std::clamp<int32_t>(coefs[i], -32768, 32767));
    }
}

// ============================================================================
// Subband Layout & Contrast Sensitivity Function (CSF) Quantizer
// ============================================================================

std::vector<SubbandRect> compute_subband_layout(uint32_t width, uint32_t height, unsigned levels) {
    std::vector<SubbandRect> bands;
    bands.reserve(1 + levels * 3);

    // Compute dimensions at each level
    std::vector<uint32_t> lw(levels + 1), lh(levels + 1);
    lw[0] = width;
    lh[0] = height;
    for (unsigned l = 0; l < levels; ++l) {
        lw[l + 1] = (lw[l] + 1) / 2;
        lh[l + 1] = (lh[l] + 1) / 2;
    }

    // 1. LL band at coarsest level
    const uint32_t ll_w = lw[levels];
    const uint32_t ll_h = lh[levels];
    bands.push_back({0, 0, 0, ll_w, ll_h, width, static_cast<uint8_t>(levels), 0});

    // 2. Detail subbands: HL, LH, HH from level N down to 1
    for (int lvl = static_cast<int>(levels); lvl >= 1; --lvl) {
        const uint32_t w_low  = lw[lvl];
        const uint32_t h_low  = lh[lvl];
        const uint32_t w_high = lw[lvl - 1] - w_low;
        const uint32_t h_high = lh[lvl - 1] - h_low;

        // HL: Top-Right (Horizontal high, vertical low)
        bands.push_back({0, w_low, 0, w_high, h_low, width, static_cast<uint8_t>(lvl), 1});

        // LH: Bottom-Left (Horizontal low, vertical high)
        bands.push_back({0, 0, h_low, w_low, h_high, width, static_cast<uint8_t>(lvl), 2});

        // HH: Bottom-Right (Diagonal high)
        bands.push_back({0, w_low, h_low, w_high, h_high, width, static_cast<uint8_t>(lvl), 3});
    }

    return bands;
}

int32_t compute_step_size(const SubbandRect& b, uint8_t quality, bool is_chroma) {
    if (quality >= 100) return 1;

    // Quality mapping: 1..99
    const double q_factor = (100.0 - quality) / 10.0;

    // Smooth monotonic step sizing that refines continuously from Q1 to Q99
    double base_step;
    if (quality >= 80) {
        // High quality: quadratic decay toward fine subband steps
        const double qf = (100.0 - quality) / 20.0; // 1.0 at Q80, 0.1 at Q98, 0.05 at Q99
        base_step = 0.35 + qf * 1.65;
    } else {
        base_step = std::max(2.0, q_factor * 1.0);
    }

    if (b.orientation == 0) {
        // Deep DC band (LL5): Protect against gradient banding
        const double mult = (quality >= 80) ? 0.25 : 0.40;
        return std::max(1, static_cast<int32_t>(std::round(base_step * mult)));
    }

    // Perceptual CSF weighting: decays smoothly toward 1.0 at high quality
    const double blend = (quality > 70) ? std::min(1.0, (quality - 70.0) / 28.0) : 0.0;
    const double csf_base = 1.55 * (1.0 - blend) + 1.06 * blend;
    const double scale = std::pow(csf_base, 4.0 - b.level);

    double mult = (b.orientation == 3) ? (1.40 * scale) : (0.92 * scale);
    if (is_chroma) mult *= 1.35;

    return std::max(1, static_cast<int32_t>(std::round(base_step * mult)));
}

void quantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                       uint8_t quality, bool is_chroma) {
    if (!coefficients || quality >= 100) return;

    for (const auto& b : bands) {
        const int32_t step = compute_step_size(b, quality, is_chroma);
        if (step <= 1) continue;

        const int32_t dead_zone = (step * 38 + 50) / 100; // rounded dead-zone

        for (uint32_t y = 0; y < b.h; ++y) {
            int32_t* row = coefficients + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                const int32_t val = row[x];
                const int32_t abs_val = std::abs(val);

                if (abs_val <= dead_zone) {
                    row[x] = 0;
                } else {
                    const int32_t q = (abs_val - dead_zone + step - 1) / step;
                    row[x] = (val < 0) ? -q : q;
                }
            }
        }
    }
}

void dequantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                         uint8_t quality, bool is_chroma) {
    if (!coefficients || quality >= 100) return;

    for (const auto& b : bands) {
        const int32_t step = compute_step_size(b, quality, is_chroma);
        if (step <= 1) continue;

        // Center-of-bin minimum-MSE reconstruction offset
        const float offset = (b.orientation == 0 || step <= 1) ? 0.0f : 0.12f;

        for (uint32_t y = 0; y < b.h; ++y) {
            int32_t* row = coefficients + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                const int32_t q = row[x];
                if (q > 0) {
                    row[x] = static_cast<int32_t>(std::round((static_cast<float>(q) - offset) * step));
                } else if (q < 0) {
                    row[x] = -static_cast<int32_t>(std::round((static_cast<float>(-q) - offset) * step));
                }
            }
        }
    }
}

} // namespace oxadel::wavelet
