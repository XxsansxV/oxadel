#include "oxadel.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void fill_synthetic_image(std::vector<uint8_t>& buf, uint32_t w, uint32_t h, uint8_t ch, uint8_t bps) {
    buf.resize(static_cast<size_t>(w) * h * ch * bps);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * ch * bps;
            if (bps == 1) {
                if (ch == 1) {
                    buf[idx] = static_cast<uint8_t>((x * 3 + y * 5) % 256);
                } else if (ch >= 3) {
                    buf[idx + 0] = static_cast<uint8_t>((x * 7) % 256);
                    buf[idx + 1] = static_cast<uint8_t>((y * 11) % 256);
                    buf[idx + 2] = static_cast<uint8_t>((x + y * 3) % 256);
                    if (ch == 4) buf[idx + 3] = static_cast<uint8_t>((x ^ y) % 256);
                }
            } else {
                // 16-bit
                uint16_t* u16 = reinterpret_cast<uint16_t*>(buf.data() + idx);
                for (uint8_t c = 0; c < ch; ++c) {
                    u16[c] = static_cast<uint16_t>((x * 100 + y * 200 + c * 50) % 65536);
                }
            }
        }
    }
}

int main() {
    printf("Starting Oxadel ABI Matrix Test (ASan/UBSan)...\n");

    const oxadel_color_space color_spaces[] = {
        OXADEL_COLOR_AUTO,
        OXADEL_COLOR_GRAY,
        OXADEL_COLOR_RGB,
        OXADEL_COLOR_YCOCG_R,
        OXADEL_COLOR_YCBCR_444,
        OXADEL_COLOR_YCBCR_420
    };

    const oxadel_tile_codec tile_codecs[] = {
        OXADEL_CODEC_AUTO,
        OXADEL_CODEC_WAVELET,
        OXADEL_CODEC_PALETTE,
        OXADEL_CODEC_PREDICTIVE,
        OXADEL_CODEC_RAW
    };

    const uint8_t lossless_opts[] = {0, 1};
    const uint8_t channels_opts[] = {1, 3, 4};
    const uint8_t bps_opts[] = {1, 2};
    const uint32_t threads_opts[] = {1, 4};

    const uint32_t w = 96;
    const uint32_t h = 64;

    size_t tests_run = 0;
    size_t tests_passed = 0;

    for (auto cs : color_spaces) {
        for (auto tc : tile_codecs) {
            for (auto ll : lossless_opts) {
                for (auto ch : channels_opts) {
                    for (auto bps : bps_opts) {
                        for (auto th : threads_opts) {
                            // Grayscale color space only valid for 1-channel, or AUTO/RGB/etc. for 3/4 ch
                            if (ch == 1 && (cs == OXADEL_COLOR_YCOCG_R || cs == OXADEL_COLOR_YCBCR_444 || cs == OXADEL_COLOR_YCBCR_420)) {
                                continue;
                            }
                            if (ch > 1 && cs == OXADEL_COLOR_GRAY) {
                                continue;
                            }
                            if (bps == 2 && !ll) {
                                continue; // 16-bit depth only supports lossless mode
                            }
                            if (bps == 2 && (tc == OXADEL_CODEC_PALETTE || cs == OXADEL_COLOR_YCBCR_420 || tc == OXADEL_CODEC_WAVELET)) {
                                continue; // Palette, YCbCr420, and Wavelet are 8-bit only
                            }
                            if (ll && (cs == OXADEL_COLOR_YCBCR_420 || cs == OXADEL_COLOR_YCBCR_444)) {
                                continue; // YCbCr color transforms are lossy by definition; use YCoCg-R, RGB, or AUTO for lossless
                            }

                            tests_run++;

                            std::vector<uint8_t> pixels;
                            fill_synthetic_image(pixels, w, h, ch, bps);

                            oxadel_image_view view{};
                            view.data = pixels.data();
                            view.width = w;
                            view.height = h;
                            view.channels = ch;
                            view.bytes_per_sample = bps;
                            view.row_stride = static_cast<size_t>(w) * ch * bps;

                            oxadel_encode_options enc_opt{};
                            oxadel_encode_options_init(&enc_opt);
                            enc_opt.color_space = static_cast<uint8_t>(cs);
                            enc_opt.tile_codec = static_cast<uint8_t>(tc);
                            enc_opt.lossless = ll;
                            enc_opt.quality = ll ? 100 : 85;
                            enc_opt.max_tile = 64;
                            enc_opt.min_tile = 32;
                            enc_opt.threads = th;

                            uint8_t* encoded_data = nullptr;
                            size_t encoded_size = 0;
                            oxadel_status enc_st = oxadel_encode(&view, &enc_opt, &encoded_data, &encoded_size);

                            if (enc_st.code != OXADEL_STATUS_OK) {
                                printf("FAILED Encode: cs=%d tc=%d ll=%d ch=%d bps=%d th=%d: %s\n",
                                       (int)cs, (int)tc, (int)ll, (int)ch, (int)bps, (int)th, enc_st.message);
                                return 1;
                            }

                            assert(encoded_data != nullptr);
                            assert(encoded_size > 0);

                            oxadel_decode_options dec_opt{};
                            oxadel_decode_options_init(&dec_opt);
                            dec_opt.threads = th;

                            oxadel_decoded_image dec_img{};
                            oxadel_status dec_st = oxadel_decode(encoded_data, encoded_size, &dec_opt, &dec_img);

                            if (dec_st.code != OXADEL_STATUS_OK) {
                                printf("FAILED Decode: cs=%d tc=%d ll=%d ch=%d bps=%d th=%d: %s\n",
                                       (int)cs, (int)tc, (int)ll, (int)ch, (int)bps, (int)th, dec_st.message);
                                oxadel_free_buffer(encoded_data);
                                return 1;
                            }

                            assert(dec_img.width == w);
                            assert(dec_img.height == h);
                            assert(dec_img.channels == ch);
                            assert(dec_img.bytes_per_sample == bps);
                            assert(dec_img.pixels != nullptr);

                            if (ll) {
                                // Lossless roundtrip must match bit-for-bit
                                if (std::memcmp(pixels.data(), dec_img.pixels, pixels.size()) != 0) {
                                    printf("FAILED Lossless bit-exact match: cs=%d tc=%d ch=%d bps=%d\n",
                                           (int)cs, (int)tc, (int)ch, (int)bps);
                                    oxadel_free_image(&dec_img);
                                    oxadel_free_buffer(encoded_data);
                                    return 1;
                                }
                            }

                            oxadel_free_image(&dec_img);
                            oxadel_free_buffer(encoded_data);
                            tests_passed++;
                        }
                    }
                }
            }
        }
    }

    // Negative test: 16-bit lossy encode must fail with INVALID_ARGUMENT
    {
        std::vector<uint8_t> px;
        fill_synthetic_image(px, 32, 32, 3, 2);
        oxadel_image_view v{};
        v.data = px.data();
        v.width = 32;
        v.height = 32;
        v.channels = 3;
        v.bytes_per_sample = 2;
        v.row_stride = 32 * 3 * 2;
        oxadel_encode_options opt{};
        oxadel_encode_options_init(&opt);
        opt.lossless = 0;
        uint8_t* out = nullptr;
        size_t sz = 0;
        oxadel_status st = oxadel_encode(&v, &opt, &out, &sz);
        assert(st.code == OXADEL_STATUS_INVALID_ARGUMENT);
        if (out) oxadel_free_buffer(out);
    }

    printf("SUCCESS! %zu / %zu ABI Matrix Combinations PASSED cleanly.\n", tests_passed, tests_run);
    return 0;
}
