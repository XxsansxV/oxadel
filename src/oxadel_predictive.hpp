#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace oxadel::predictive {

// Encodes a tile using adaptive Paeth/Left/Up prediction and binary range coding.
// Returns true on success and populates out_payload.
bool encode_tile(const uint8_t* src, uint32_t w, uint32_t h, size_t row_stride, uint8_t channels,
                 uint8_t bytes_per_sample, std::vector<uint8_t>& out_payload,
                 size_t max_allowed_bytes = 0);

// Decodes a predictive range-coded tile directly into destination buffer.
bool decode_tile(const uint8_t* data, size_t size, uint8_t* dst, uint32_t w, uint32_t h,
                 size_t row_stride, uint8_t channels, uint8_t bytes_per_sample);

}  // namespace oxadel::predictive
