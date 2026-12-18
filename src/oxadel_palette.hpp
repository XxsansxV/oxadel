#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace oxadel::palette {

// Checks whether all pixels in the rectangle (w x h) are identical.
// If true, stores the color in out_color (which must hold at least channels bytes).
bool is_solid_tile(const uint8_t* src, uint32_t w, uint32_t h, uint32_t stride, uint8_t channels,
                   uint8_t* out_color);

// Attempts to encode tile as palette (up to 256 colors, exact or lossy clustered).
// Returns true on success and populates out_payload.
// If max_allowed_bytes > 0 and payload would exceed it, returns false early.
bool encode_palette_tile(const uint8_t* src, uint32_t w, uint32_t h, uint32_t stride,
                         uint8_t channels, std::vector<uint8_t>& out_payload,
                         size_t max_allowed_bytes = 0, uint8_t quality = 100,
                         double* out_sse = nullptr);

// Decodes palette tile directly into RGB/RGBA/Grayscale buffer.
bool decode_palette_tile(const uint8_t* data, size_t size, uint8_t* dst, uint32_t w, uint32_t h,
                         uint32_t stride, uint8_t channels);

// Decodes palette tile into YCoCg-R planes.
bool decode_palette_tile_ycocg(const uint8_t* data, size_t size, int16_t* y_plane,
                               int16_t* co_plane, int16_t* cg_plane, uint8_t* a_plane, uint32_t x0,
                               uint32_t y0, uint32_t w, uint32_t h, uint32_t full_w,
                               uint8_t channels);

// Decodes palette tile into YCbCr 4:2:0 planes (for num_colors == 1 or indexed <= 256).
bool decode_palette_tile_ycbcr420(const uint8_t* data, size_t size, uint8_t* y_plane,
                                  uint8_t* cb_sub, uint8_t* cr_sub, uint8_t* a_plane, uint32_t x0,
                                  uint32_t y0, uint32_t w, uint32_t h, uint32_t full_w,
                                  uint32_t full_cw, uint8_t channels);

// Backward compatibility alias for solid tiles
inline bool decode_solid_tile_ycbcr420(const uint8_t* data, size_t size, uint8_t* y_plane,
                                       uint8_t* cb_sub, uint8_t* cr_sub, uint8_t* a_plane,
                                       uint32_t x0, uint32_t y0, uint32_t w, uint32_t h,
                                       uint32_t full_w, uint32_t full_cw, uint8_t channels) {
    return decode_palette_tile_ycbcr420(data, size, y_plane, cb_sub, cr_sub, a_plane, x0, y0, w, h,
                                        full_w, full_cw, channels);
}

}  // namespace oxadel::palette
