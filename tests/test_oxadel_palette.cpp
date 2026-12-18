#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

#include "../src/oxadel_palette.hpp"

int main() {
    std::cout << "Running test_oxadel_palette..." << std::endl;
    constexpr uint32_t W = 64, H = 64;

    // 1. Solid Tile
    std::vector<uint8_t> solid_rgb(W * H * 3, 42);
    uint8_t col[3] = {0};
    assert(oxadel::palette::is_solid_tile(solid_rgb.data(), W, H, W * 3, 3, col));
    assert(col[0] == 42 && col[1] == 42 && col[2] == 42);

    std::vector<uint8_t> payload_solid;
    assert(oxadel::palette::encode_palette_tile(solid_rgb.data(), W, H, W * 3, 3, payload_solid));
    assert(payload_solid.size() == 2 + 3);

    std::vector<uint8_t> dec_solid(W * H * 3, 0);
    assert(oxadel::palette::decode_palette_tile(payload_solid.data(), payload_solid.size(),
                                                dec_solid.data(), W, H, W * 3, 3));
    assert(dec_solid == solid_rgb);
    std::cout << "[PASS] Solid tile direct decode!" << std::endl;

    // 2. Solid tile into YCoCg-R planes
    std::vector<int16_t> y_plane(W * H, 0);
    std::vector<int16_t> co_plane(W * H, 0);
    std::vector<int16_t> cg_plane(W * H, 0);
    assert(oxadel::palette::decode_palette_tile_ycocg(payload_solid.data(), payload_solid.size(),
                                                      y_plane.data(), co_plane.data(),
                                                      cg_plane.data(), nullptr, 0, 0, W, H, W, 3));
    for (size_t i = 0; i < W * H; ++i) {
        assert(y_plane[i] == 42);
        assert(co_plane[i] == 0);
        assert(cg_plane[i] == 0);
    }
    std::cout << "[PASS] Solid tile YCoCg-R decode!" << std::endl;

    // 3. Multi-color Palette Tile (8 colors, checkerboard/stripes)
    std::vector<uint8_t> stripes(W * H * 3);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            uint8_t c = (y / 8) * 30;
            stripes[(y * W + x) * 3 + 0] = c;
            stripes[(y * W + x) * 3 + 1] = c + 5;
            stripes[(y * W + x) * 3 + 2] = c + 10;
        }
    }
    std::vector<uint8_t> payload_pal;
    assert(oxadel::palette::encode_palette_tile(stripes.data(), W, H, W * 3, 3, payload_pal));
    assert(payload_pal.size() < stripes.size());
    std::cout << "Stripes 64x64 raw=" << stripes.size() << " pal_payload=" << payload_pal.size()
              << " bytes!" << std::endl;

    std::vector<uint8_t> dec_pal(W * H * 3, 0);
    assert(oxadel::palette::decode_palette_tile(payload_pal.data(), payload_pal.size(),
                                                dec_pal.data(), W, H, W * 3, 3));
    assert(dec_pal == stripes);
    std::cout << "[PASS] Multi-color palette direct decode!" << std::endl;

    // 4. Palette decode to YCoCg-R planes and verify reversible RGB
    std::vector<int16_t> py(W * H, 0);
    std::vector<int16_t> pco(W * H, 0);
    std::vector<int16_t> pcg(W * H, 0);
    assert(oxadel::palette::decode_palette_tile_ycocg(payload_pal.data(), payload_pal.size(),
                                                      py.data(), pco.data(), pcg.data(), nullptr, 0,
                                                      0, W, H, W, 3));
    // Verify YCoCg-R inverse equals stripes
    for (size_t i = 0; i < W * H; ++i) {
        const int16_t y = py[i];
        const int16_t co = pco[i];
        const int16_t cg = pcg[i];
        const int16_t t = y - (cg >> 1);
        const int16_t g = cg + t;
        const int16_t b = t - (co >> 1);
        const int16_t r = co + b;
        assert(r == stripes[i * 3 + 0]);
        assert(g == stripes[i * 3 + 1]);
        assert(b == stripes[i * 3 + 2]);
    }
    std::cout << "[PASS] Multi-color palette YCoCg-R bit-exact roundtrip!" << std::endl;

    // 5. Solid tile into YCbCr 4:2:0
    std::vector<uint8_t> y420(W * H, 0);
    std::vector<uint8_t> cb420((W / 2) * (H / 2), 0);
    std::vector<uint8_t> cr420((W / 2) * (H / 2), 0);
    assert(oxadel::palette::decode_solid_tile_ycbcr420(payload_solid.data(), payload_solid.size(),
                                                       y420.data(), cb420.data(), cr420.data(),
                                                       nullptr, 0, 0, W, H, W, W / 2, 3));
    assert(y420[0] == 42);
    assert(cb420[0] == 128);
    assert(cr420[0] == 128);
    std::cout << "[PASS] Solid tile YCbCr 4:2:0 decode!" << std::endl;

    std::cout << "ALL OXADEL PALETTE UNIT TESTS PASSED!" << std::endl;
    return 0;
}
