/*
 * Oxadel Anti-Rot Engine Implementation
 */

#include "oxadel_anti_rot.hpp"
#include "oxadel_core.hpp"
#include "oxadel_simd_avx2.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <mutex>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OXADEL_NEON 1
#endif

namespace oxadel::anti_rot {

namespace {

// GF(2^8) with polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1)
uint8_t gf_exp[512];
uint8_t gf_log[256];
std::once_flag gf_once;

void init_gf() {
    std::call_once(gf_once, []() {
        uint32_t x = 1;
        for (int i = 0; i < 255; ++i) {
            gf_exp[i] = static_cast<uint8_t>(x);
            gf_exp[i + 255] = static_cast<uint8_t>(x);
            gf_log[x] = static_cast<uint8_t>(i);
            x <<= 1;
            if (x & 0x100) x ^= 0x11D;
        }
        gf_log[0] = 0; // undefined, safe sentinel
    });
}

inline uint8_t gf_mul(uint8_t a, uint8_t b) {
    if (a == 0 || b == 0) return 0;
    return gf_exp[gf_log[a] + gf_log[b]];
}

inline uint8_t gf_div(uint8_t a, uint8_t b) {
    if (a == 0) return 0;
    assert(b != 0);
    return gf_exp[gf_log[a] + 255 - gf_log[b]];
}

// Generator coefficients: alpha^j
inline uint8_t get_coeff(uint32_t j) {
    return gf_exp[j % 255];
}

void gf_accumulate_parity(uint8_t* p0, uint8_t* p1, const uint8_t* src, size_t len, uint8_t coeff) {
    size_t b = 0;
#if defined(OXADEL_ENABLE_AVX2)
    if (len >= 32 && oxadel::simd::has_avx2()) {
        uint8_t lo_tbl[16];
        uint8_t hi_tbl[16];
        for (int i = 0; i < 16; ++i) {
            lo_tbl[i] = gf_mul(coeff, static_cast<uint8_t>(i));
            hi_tbl[i] = gf_mul(coeff, static_cast<uint8_t>(i << 4));
        }
        b = oxadel::simd::gf_accumulate_parity_avx2(p0, p1, src, len, lo_tbl, hi_tbl);
    }
#elif defined(OXADEL_NEON)
    if (len >= 16) {
        uint8_t lo_tbl[16];
        uint8_t hi_tbl[16];
        for (int i = 0; i < 16; ++i) {
            lo_tbl[i] = gf_mul(coeff, static_cast<uint8_t>(i));
            hi_tbl[i] = gf_mul(coeff, static_cast<uint8_t>(i << 4));
        }
        const uint8x16_t t_lo = vld1q_u8(lo_tbl);
        const uint8x16_t t_hi = vld1q_u8(hi_tbl);
        const uint8x16_t mask = vdupq_n_u8(0x0F);

        for (; b + 16 <= len; b += 16) {
            const uint8x16_t v = vld1q_u8(src + b);
            vst1q_u8(p0 + b, veorq_u8(vld1q_u8(p0 + b), v));
            const uint8x16_t prod = veorq_u8(
                vqtbl1q_u8(t_lo, vandq_u8(v, mask)),
                vqtbl1q_u8(t_hi, vshrq_n_u8(v, 4)));
            vst1q_u8(p1 + b, veorq_u8(vld1q_u8(p1 + b), prod));
        }
    }
#endif
    for (; b < len; ++b) {
        p0[b] ^= src[b];
        p1[b] ^= gf_mul(coeff, src[b]);
    }
}

} // namespace

std::vector<uint8_t> generate_parity_block(const std::vector<std::vector<uint8_t>>& payloads) {
    init_gf();
    const size_t total_tiles = payloads.size();
    if (total_tiles == 0) return {};

    const uint32_t num_stripes = static_cast<uint32_t>((total_tiles + kStripeSize - 1) / kStripeSize);

    std::vector<uint8_t> out;
    for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((num_stripes >> (b * 8)) & 0xFF));

    for (uint32_t s = 0; s < num_stripes; ++s) {
        const uint32_t start_idx = s * kStripeSize;
        const uint32_t end_idx = static_cast<uint32_t>(std::min(static_cast<size_t>(start_idx + kStripeSize), total_tiles));
        const uint32_t count = end_idx - start_idx;

        uint32_t max_len = 0;
        for (uint32_t i = start_idx; i < end_idx; ++i) {
            max_len = std::max(max_len, static_cast<uint32_t>(payloads[i].size()));
        }

        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((count >> (b * 8)) & 0xFF));
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((max_len >> (b * 8)) & 0xFF));

        for (uint32_t i = start_idx; i < end_idx; ++i) {
            const uint32_t plen = static_cast<uint32_t>(payloads[i].size());
            for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((plen >> (b * 8)) & 0xFF));
        }

        std::vector<uint8_t> p0(max_len, 0);
        std::vector<uint8_t> p1(max_len, 0);

        for (uint32_t j = 0; j < count; ++j) {
            const auto& pl = payloads[start_idx + j];
            const uint8_t coeff = get_coeff(j);
            gf_accumulate_parity(p0.data(), p1.data(), pl.data(), pl.size(), coeff);
        }

        out.insert(out.end(), p0.begin(), p0.end());
        out.insert(out.end(), p1.begin(), p1.end());
    }

    return out;
}

bool check_and_repair(std::vector<std::vector<uint8_t>>& payloads,
                      const std::vector<uint32_t>& expected_crcs,
                      const uint8_t* parity_data, size_t parity_size,
                      bool& was_repaired) {
    init_gf();
    was_repaired = false;
    const size_t total_tiles = payloads.size();
    if (expected_crcs.size() != total_tiles) return false;
    if (total_tiles == 0) return true;

    // Check which tiles are damaged
    std::vector<bool> damaged(total_tiles, false);
    size_t damaged_count = 0;
    for (size_t i = 0; i < total_tiles; ++i) {
        const uint32_t actual_crc = oxadel::core::crc32c(payloads[i].data(), payloads[i].size());
        if (actual_crc != expected_crcs[i]) {
            damaged[i] = true;
            damaged_count++;
        }
    }

    if (damaged_count == 0) {
        return true; // All tiles intact
    }

    if (!parity_data || parity_size < 4) {
        return false; // Damaged, but no parity data available
    }

    const uint8_t* ptr = parity_data;
    const uint8_t* end = parity_data + parity_size;

    const uint32_t num_stripes = static_cast<uint32_t>(ptr[0]) |
                                 (static_cast<uint32_t>(ptr[1]) << 8) |
                                 (static_cast<uint32_t>(ptr[2]) << 16) |
                                 (static_cast<uint32_t>(ptr[3]) << 24);
    ptr += 4;

    const uint64_t expected_stripes = (total_tiles + kStripeSize - 1) / kStripeSize;
    if (num_stripes == 0 || num_stripes > expected_stripes) return false;

    for (uint32_t s = 0; s < num_stripes; ++s) {
        if (static_cast<size_t>(end - ptr) < 8) return false;
        const uint32_t count = static_cast<uint32_t>(ptr[0]) |
                               (static_cast<uint32_t>(ptr[1]) << 8) |
                               (static_cast<uint32_t>(ptr[2]) << 16) |
                               (static_cast<uint32_t>(ptr[3]) << 24);
        ptr += 4;
        const uint32_t max_len = static_cast<uint32_t>(ptr[0]) |
                                 (static_cast<uint32_t>(ptr[1]) << 8) |
                                 (static_cast<uint32_t>(ptr[2]) << 16) |
                                 (static_cast<uint32_t>(ptr[3]) << 24);
        ptr += 4;

        const uint64_t start_idx_64 = static_cast<uint64_t>(s) * kStripeSize;
        if (count == 0 || count > kStripeSize || start_idx_64 >= total_tiles ||
            count > total_tiles - start_idx_64) {
            return false;
        }
        const uint32_t start_idx = static_cast<uint32_t>(start_idx_64);

        if (static_cast<size_t>(end - ptr) < static_cast<size_t>(count) * 4) return false;
        std::vector<uint32_t> orig_lens(count);
        for (uint32_t j = 0; j < count; ++j) {
            orig_lens[j] = static_cast<uint32_t>(ptr[0]) |
                           (static_cast<uint32_t>(ptr[1]) << 8) |
                           (static_cast<uint32_t>(ptr[2]) << 16) |
                           (static_cast<uint32_t>(ptr[3]) << 24);
            ptr += 4;
            if (orig_lens[j] > max_len) return false;
        }

        if (static_cast<size_t>(end - ptr) < static_cast<size_t>(max_len) * 2) return false;
        const uint8_t* p0 = ptr;
        ptr += max_len;
        const uint8_t* p1 = ptr;
        ptr += max_len;

        std::vector<uint32_t> damaged_in_stripe;
        for (uint32_t j = 0; j < count; ++j) {
            if (damaged[start_idx + j]) {
                damaged_in_stripe.push_back(j);
            }
        }

        if (damaged_in_stripe.empty()) {
            continue;
        }

        if (damaged_in_stripe.size() > 2) {
            return false;
        }

        if (damaged_in_stripe.size() == 1) {
            const uint32_t d_idx = damaged_in_stripe[0];
            const uint32_t full_idx = start_idx + d_idx;
            const uint32_t target_len = orig_lens[d_idx];

            std::vector<uint8_t> reconstructed(target_len, 0);
            for (size_t b = 0; b < target_len; ++b) {
                uint8_t val = p0[b];
                for (uint32_t j = 0; j < count; ++j) {
                    if (j == d_idx) continue;
                    if (b < payloads[start_idx + j].size()) {
                        val ^= payloads[start_idx + j][b];
                    }
                }
                reconstructed[b] = val;
            }

            const uint32_t rep_crc = oxadel::core::crc32c(reconstructed.data(), reconstructed.size());
            if (rep_crc != expected_crcs[full_idx]) {
                return false;
            }

            payloads[full_idx] = std::move(reconstructed);
            damaged[full_idx] = false;
            was_repaired = true;

        } else if (damaged_in_stripe.size() == 2) {
            const uint32_t a = damaged_in_stripe[0];
            const uint32_t b = damaged_in_stripe[1];
            const uint32_t full_a = start_idx + a;
            const uint32_t full_b = start_idx + b;
            const uint32_t len_a = orig_lens[a];
            const uint32_t len_b = orig_lens[b];
            const uint8_t ga = get_coeff(a);
            const uint8_t gb = get_coeff(b);
            const uint8_t denom = ga ^ gb;

            std::vector<uint8_t> rec_a(len_a, 0);
            std::vector<uint8_t> rec_b(len_b, 0);

            const size_t max_ab = std::max(len_a, len_b);
            for (size_t i = 0; i < max_ab; ++i) {
                uint8_t s0 = p0[i];
                uint8_t s1 = p1[i];
                for (uint32_t j = 0; j < count; ++j) {
                    if (j == a || j == b) continue;
                    if (i < payloads[start_idx + j].size()) {
                        const uint8_t v = payloads[start_idx + j][i];
                        s0 ^= v;
                        s1 ^= gf_mul(get_coeff(j), v);
                    }
                }

                const uint8_t val_a = gf_div(s1 ^ gf_mul(gb, s0), denom);
                const uint8_t val_b = s0 ^ val_a;

                if (i < len_a) rec_a[i] = val_a;
                if (i < len_b) rec_b[i] = val_b;
            }

            if (oxadel::core::crc32c(rec_a.data(), rec_a.size()) != expected_crcs[full_a] ||
                oxadel::core::crc32c(rec_b.data(), rec_b.size()) != expected_crcs[full_b]) {
                return false;
            }

            payloads[full_a] = std::move(rec_a);
            payloads[full_b] = std::move(rec_b);
            damaged[full_a] = false;
            damaged[full_b] = false;
            was_repaired = true;
        }
    }

    for (size_t i = 0; i < total_tiles; ++i) {
        if (damaged[i]) return false;
    }

    return true;
}

} // namespace oxadel::anti_rot
