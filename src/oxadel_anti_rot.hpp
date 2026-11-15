/*
 * Oxadel Anti-Rot Engine
 *
 * Implements:
 * 1. Galois Field GF(2^8) Arithmetic
 * 2. 2-Erasure Reed-Solomon Parity Shard Generation
 * 3. Autonomous CRC32-C Integrity Checking & Self-Healing Repair
 */

#ifndef OXADEL_ANTI_ROT_HPP
#define OXADEL_ANTI_ROT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oxadel::anti_rot {

constexpr uint32_t kStripeSize = 8; // 8 tiles per protection stripe

struct ParityStripe {
    uint32_t stripe_index;
    uint32_t tile_count;
    uint32_t max_payload_len;
    std::vector<uint8_t> p0; // XOR parity
    std::vector<uint8_t> p1; // GF(2^8) weighted parity
};

// 1. Generate Parity Block for an array of tile payloads
std::vector<uint8_t> generate_parity_block(const std::vector<std::vector<uint8_t>>& payloads);

// 2. Validate CRCs and Repair Damaged Payloads
bool check_and_repair(std::vector<std::vector<uint8_t>>& payloads,
                      const std::vector<uint32_t>& expected_crcs,
                      const uint8_t* parity_data, size_t parity_size,
                      bool& was_repaired);

} // namespace oxadel::anti_rot

namespace oxif {
    namespace anti_rot = ::oxadel::anti_rot;
}

#endif // OXADEL_ANTI_ROT_HPP
