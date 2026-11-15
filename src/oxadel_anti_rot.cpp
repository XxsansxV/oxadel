/*
 * Oxadel Anti-Rot Engine Implementation
 */

#include "oxadel_anti_rot.hpp"
#include "oxadel_core.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

namespace oxadel::anti_rot {

namespace {

// GF(2^8) with polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1)
uint8_t gf_exp[512];
uint8_t gf_log[256];
bool gf_initialized = false;

void init_gf() {
    if (gf_initialized) return;
    uint32_t x = 1;
    for (int i = 0; i < 255; ++i) {
        gf_exp[i] = static_cast<uint8_t>(x);
        gf_exp[i + 255] = static_cast<uint8_t>(x);
        gf_log[x] = static_cast<uint8_t>(i);
        x <<= 1;
        if (x & 0x100) x ^= 0x11D;
    }
    gf_log[0] = 0; // undefined, safe sentinel
    gf_initialized = true;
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
            for (size_t b = 0; b < pl.size(); ++b) {
                p0[b] ^= pl[b];
                p1[b] ^= gf_mul(coeff, pl[b]);
            }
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

    const uint32_t num_stripes = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | (ptr[3] << 24);
    ptr += 4;

    for (uint32_t s = 0; s < num_stripes; ++s) {
        if (ptr + 8 > end) return false;
        const uint32_t count = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | (ptr[3] << 24);
        ptr += 4;
        const uint32_t max_len = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | (ptr[3] << 24);
        ptr += 4;

        if (ptr + count * 4 > end) return false;
        std::vector<uint32_t> orig_lens(count);
        for (uint32_t j = 0; j < count; ++j) {
            orig_lens[j] = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16) | (ptr[3] << 24);
            ptr += 4;
        }

        if (ptr + max_len * 2 > end) return false;
        const uint8_t* p0 = ptr;
        ptr += max_len;
        const uint8_t* p1 = ptr;
        ptr += max_len;

        const uint32_t start_idx = s * kStripeSize;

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

    return true;
}

} // namespace oxadel::anti_rot
