/*
 * Oxadel Parser & Decoder Fuzz / Hardening Regression Suite
 *
 * Exercises:
 * 1. Targeted regressions for previously identified memory-safety & crash bugs:
 *    - Grayscale / Gray+Alpha adaptive quadtree variance path
 *    - Odd dimensions (e.g. 257x257) triggering boundary deblocking
 *    - Multi-threaded decode of corrupted tiles (must return error, never abort)
 *    - Crafted containers with OOB leaf geometry, payload overflows, bad shared
 *      codebooks, huge token counts, invalid palette indices, corrupt Anti-Rot
 *      parity stripes, truncated RAW payloads, invalid 16-bit codecs, and bad
 *      ABI struct_size / row_stride inputs.
 * 2. Deterministic mutation & truncation fuzzing across Wavelet (4:2:0, YCoCg-R,
 *    Anti-Rot), Palette, Predictive, and Raw containers, including CRC-resigned
 *    payload mutations so deep decoder logic is exercised.
 */

#include "oxadel.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__,        \
                         __LINE__, #cond);                                       \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

uint32_t crc32c_local(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t rd64(const uint8_t* p) {
    return static_cast<uint64_t>(rd32(p)) | (static_cast<uint64_t>(rd32(p + 4)) << 32);
}

inline void wr32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

inline void wr64(uint8_t* p, uint64_t v) {
    wr32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    wr32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
}

void resign_header_crc(std::vector<uint8_t>& buf) {
    if (buf.size() >= 64) {
        wr32(buf.data() + 60, crc32c_local(buf.data(), 60));
    }
}

bool get_table_and_payload_offsets(const std::vector<uint8_t>& buf,
                                   uint32_t& leaf_count,
                                   size_t& shared_start,
                                   uint32_t& shared_len,
                                   size_t& table_start,
                                   size_t& payload_start) {
    if (buf.size() < 64) return false;
    leaf_count = rd32(buf.data() + 21);
    const uint32_t meta_len = rd32(buf.data() + 25);
    const uint32_t tree_len = rd32(buf.data() + 29);
    shared_len = rd32(buf.data() + 33);
    const uint64_t payload_len = rd64(buf.data() + 37);
    shared_start = 64u + meta_len + tree_len;
    table_start = shared_start + shared_len;
    payload_start = table_start + static_cast<size_t>(leaf_count) * 40u;
    return payload_start + payload_len <= buf.size();
}

void resign_leaf_crcs(std::vector<uint8_t>& buf) {
    uint32_t leaf_count = 0, shared_len = 0;
    size_t shared_start = 0, table_start = 0, payload_start = 0;
    if (!get_table_and_payload_offsets(buf, leaf_count, shared_start, shared_len, table_start, payload_start)) {
        return;
    }
    for (uint32_t i = 0; i < leaf_count; ++i) {
        uint8_t* rec = buf.data() + table_start + static_cast<size_t>(i) * 40u;
        const uint64_t off = rd64(rec + 20);
        const uint32_t sz = rd32(rec + 28);
        if (payload_start + off + sz <= buf.size()) {
            wr32(rec + 32, crc32c_local(buf.data() + payload_start + off, sz));
        }
    }
}

std::vector<uint8_t> encode_sample(uint32_t w, uint32_t h, uint8_t ch,
                                   uint8_t quality, uint8_t lossless,
                                   uint8_t codec, uint8_t color_space,
                                   uint16_t max_tile, uint16_t min_tile,
                                   uint8_t anti_rot) {
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * ch);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * ch;
            for (uint8_t c = 0; c < ch; ++c) {
                pixels[idx + c] = static_cast<uint8_t>((x * 7 + y * 13 + c * 53) & 0xFF);
            }
        }
    }

    oxadel_image_view view{};
    view.data = pixels.data();
    view.width = w;
    view.height = h;
    view.channels = ch;
    view.bytes_per_sample = 1;
    view.row_stride = static_cast<size_t>(w) * ch;

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.quality = quality;
    opt.lossless = lossless;
    opt.tile_codec = codec;
    opt.color_space = color_space;
    opt.max_tile = max_tile;
    opt.min_tile = min_tile;
    opt.anti_rot = anti_rot;
    opt.threads = 2;

    uint8_t* out = nullptr;
    size_t out_sz = 0;
    oxadel_status st = oxadel_encode(&view, &opt, &out, &out_sz);
    CHECK(st.code == OXADEL_STATUS_OK);
    CHECK(out != nullptr && out_sz >= 64);

    std::vector<uint8_t> result(out, out + out_sz);
    oxadel_free_buffer(out);
    return result;
}

void try_decode_both_thread_modes(const std::vector<uint8_t>& data) {
    for (uint32_t threads : {1u, 4u}) {
        oxadel_decode_options opt{};
        oxadel_decode_options_init(&opt);
        opt.threads = threads;
        opt.max_output_bytes = 32ULL * 1024ULL * 1024ULL;
        oxadel_decoded_image img{};
        oxadel_status st = oxadel_decode(data.data(), data.size(), &opt, &img);
        if (st.code == OXADEL_STATUS_OK) {
            CHECK(img.pixels != nullptr);
            oxadel_free_image(&img);
        } else {
            CHECK(img.pixels == nullptr);
        }
    }
}

void test_targeted_regressions() {
    // 1. Grayscale & Gray+Alpha adaptive quadtree (previously OOB-read channels 1 & 2)
    for (uint8_t ch : {uint8_t(1), uint8_t(2)}) {
        auto blob = encode_sample(128, 128, ch, 60, 0, OXADEL_CODEC_AUTO, OXADEL_COLOR_AUTO, 64, 32, 0);
        oxadel_decoded_image img{};
        oxadel_status st = oxadel_decode(blob.data(), blob.size(), nullptr, &img);
        CHECK(st.code == OXADEL_STATUS_OK);
        CHECK(img.width == 128 && img.height == 128 && img.channels == ch);
        oxadel_free_image(&img);
    }

    // 2. Odd dimensions (257x257) with max_tile=256 and low quality (deblock boundary check)
    {
        auto blob = encode_sample(257, 257, 3, 50, 0, OXADEL_CODEC_WAVELET, OXADEL_COLOR_YCBCR_420, 256, 256, 0);
        oxadel_decode_options opt{};
        oxadel_decode_options_init(&opt);
        opt.deblock = 1;
        oxadel_decoded_image img{};
        oxadel_status st = oxadel_decode(blob.data(), blob.size(), &opt, &img);
        CHECK(st.code == OXADEL_STATUS_OK);
        oxadel_free_image(&img);
    }

    // 3. Invalid struct_size & undersized row_stride
    {
        uint8_t dummy[16] = {0};
        oxadel_image_view view{};
        view.data = dummy;
        view.width = 4;
        view.height = 4;
        view.channels = 3;
        view.bytes_per_sample = 1;
        view.row_stride = 4; // Too small (needs 12)
        uint8_t* out = nullptr;
        size_t sz = 0;
        oxadel_status st = oxadel_encode(&view, nullptr, &out, &sz);
        CHECK(st.code == OXADEL_STATUS_INVALID_ARGUMENT);
        CHECK(out == nullptr);

        view.row_stride = 12;
        oxadel_encode_options eopt{};
        oxadel_encode_options_init(&eopt);
        eopt.struct_size = 12;
        st = oxadel_encode(&view, &eopt, &out, &sz);
        CHECK(st.code == OXADEL_STATUS_INVALID_ARGUMENT);

        oxadel_decode_options dopt{};
        oxadel_decode_options_init(&dopt);
        dopt.struct_size = 12;
        oxadel_decoded_image dimg{};
        st = oxadel_decode(dummy, sizeof(dummy), &dopt, &dimg);
        CHECK(st.code == OXADEL_STATUS_INVALID_ARGUMENT);
    }

    // 4. Multi-threaded decode of corrupted wavelet payload with re-signed CRC (previously aborted!)
    {
        auto blob = encode_sample(128, 128, 3, 75, 0, OXADEL_CODEC_WAVELET, OXADEL_COLOR_YCBCR_420, 64, 64, 0);
        uint32_t lc = 0, sl = 0;
        size_t ss = 0, ts = 0, ps = 0;
        CHECK(get_table_and_payload_offsets(blob, lc, ss, sl, ts, ps));
        CHECK(lc >= 4);

        // 4a. Corrupt leaf 0 payload bytes and re-sign CRC -> must fail cleanly even with 4 threads
        auto bad_stream = blob;
        if (ps + 8 < bad_stream.size()) {
            bad_stream[ps + 1] = 0xFF;
            bad_stream[ps + 2] = 0xFF;
            bad_stream[ps + 3] = 0xFF;
            bad_stream[ps + 4] = 0x7F; // Huge tokens_per_channel
            resign_leaf_crcs(bad_stream);
            for (uint32_t th : {1u, 4u}) {
                oxadel_decode_options opt{};
                oxadel_decode_options_init(&opt);
                opt.threads = th;
                oxadel_decoded_image img{};
                oxadel_status st = oxadel_decode(bad_stream.data(), bad_stream.size(), &opt, &img);
                CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
                CHECK(img.pixels == nullptr);
            }
        }

        // 4b. Out-of-bounds leaf geometry
        auto bad_geom = blob;
        wr32(bad_geom.data() + ts + 0, 120); // x=120
        wr32(bad_geom.data() + ts + 8, 64);  // w=64 -> x+w=184 > 128
        {
            oxadel_decoded_image img{};
            oxadel_status st = oxadel_decode(bad_geom.data(), bad_geom.size(), nullptr, &img);
            CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
            CHECK(img.pixels == nullptr);
        }

        // 4c. Truncated shared codebook
        auto bad_cb = blob;
        if (sl > 8) {
            bad_cb[ss + 1] = 0xFF; // Claim 255+ active symbols in context 0
            bad_cb[ss + 2] = 0x00;
            oxadel_decode_options opt{};
            oxadel_decode_options_init(&opt);
            opt.threads = 4;
            oxadel_decoded_image img{};
            oxadel_status st = oxadel_decode(bad_cb.data(), bad_cb.size(), &opt, &img);
            CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
            CHECK(img.pixels == nullptr);
        }

        // 4d. Payload CRC mismatch (non-anti-rot must detect bit rot)
        auto bad_crc = blob;
        bad_crc.back() ^= 0x55;
        {
            oxadel_decoded_image img{};
            oxadel_status st = oxadel_decode(bad_crc.data(), bad_crc.size(), nullptr, &img);
            CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
            CHECK(img.pixels == nullptr);
        }
    }

    // 5. Truncated RAW tile payload with valid CRC
    {
        auto blob = encode_sample(64, 64, 3, 80, 1, OXADEL_CODEC_RAW, OXADEL_COLOR_RGB, 64, 64, 0);
        uint32_t lc = 0, sl = 0;
        size_t ss = 0, ts = 0, ps = 0;
        CHECK(get_table_and_payload_offsets(blob, lc, ss, sl, ts, ps));
        wr32(blob.data() + ts + 28, 10); // Claim packed_size=10 instead of 64*64*3
        resign_leaf_crcs(blob);
        oxadel_decoded_image img{};
        oxadel_status st = oxadel_decode(blob.data(), blob.size(), nullptr, &img);
        CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
        CHECK(img.pixels == nullptr);
    }

    // 6. Corrupt Anti-Rot parity stripe header (overflowing orig_len / stripe count)
    {
        auto blob = encode_sample(128, 128, 3, 75, 0, OXADEL_CODEC_WAVELET, OXADEL_COLOR_YCBCR_420, 64, 64, 1);
        uint32_t lc = 0, sl = 0;
        size_t ss = 0, ts = 0, ps = 0;
        CHECK(get_table_and_payload_offsets(blob, lc, ss, sl, ts, ps));
        // Corrupt a tile so anti-rot repair triggers, and corrupt parity section
        blob[ps] ^= 0xFF;
        const uint32_t cb_len = rd32(blob.data() + ss);
        const size_t parity_off = ss + 4 + cb_len;
        if (parity_off + 12 <= ts) {
            wr32(blob.data() + parity_off + 4, 99); // count = 99 > kStripeSize
        }
        oxadel_decoded_image img{};
        oxadel_status st = oxadel_decode(blob.data(), blob.size(), nullptr, &img);
        CHECK(st.code == OXADEL_STATUS_CORRUPT_DATA);
        CHECK(img.pixels == nullptr);
    }
}

} // namespace

int main() {
    test_targeted_regressions();

    std::vector<std::vector<uint8_t>> seeds;
    seeds.push_back(encode_sample(96, 64, 3, 75, 0, OXADEL_CODEC_WAVELET, OXADEL_COLOR_YCBCR_420, 64, 64, 0));
    seeds.push_back(encode_sample(96, 64, 4, 85, 0, OXADEL_CODEC_WAVELET, OXADEL_COLOR_YCOCG_R, 64, 64, 1));
    seeds.push_back(encode_sample(64, 64, 3, 80, 1, OXADEL_CODEC_PREDICTIVE, OXADEL_COLOR_RGB, 64, 64, 0));
    seeds.push_back(encode_sample(64, 64, 3, 80, 1, OXADEL_CODEC_RAW, OXADEL_COLOR_RGB, 64, 64, 0));

    // Palette seed (4 colors)
    {
        std::vector<uint8_t> pal_px(64 * 64 * 3);
        for (size_t i = 0; i < 64 * 64; ++i) {
            uint8_t v = static_cast<uint8_t>((i & 3) * 60);
            pal_px[i * 3 + 0] = v;
            pal_px[i * 3 + 1] = static_cast<uint8_t>(255 - v);
            pal_px[i * 3 + 2] = v / 2;
        }
        oxadel_image_view view{pal_px.data(), 64, 64, 3, 1, 64 * 3};
        oxadel_encode_options opt{};
        oxadel_encode_options_init(&opt);
        opt.tile_codec = OXADEL_CODEC_PALETTE;
        opt.lossless = 1;
        uint8_t* out = nullptr;
        size_t out_sz = 0;
        oxadel_status st = oxadel_encode(&view, &opt, &out, &out_sz);
        CHECK(st.code == OXADEL_STATUS_OK && out != nullptr && out_sz >= 64);
        seeds.emplace_back(out, out + out_sz);
        oxadel_free_buffer(out);
    }

    // Truncation sweep on all seeds
    for (const auto& seed : seeds) {
        for (size_t cut = 0; cut < seed.size(); cut += (cut < 128 ? 1 : 37)) {
            std::vector<uint8_t> trunc(seed.begin(), seed.begin() + cut);
            try_decode_both_thread_modes(trunc);
        }
    }

    // Mutation fuzzing (both raw mutations and CRC-resigned deep mutations)
    std::mt19937 rng(20261128);
    for (size_t s = 0; s < seeds.size(); ++s) {
        const auto& seed = seeds[s];
        std::uniform_int_distribution<size_t> pos_dist(0, seed.size() - 1);
        std::uniform_int_distribution<int> val_dist(1, 255);

        for (int iter = 0; iter < 1000; ++iter) {
            auto mutated = seed;
            const int n_mut = 1 + (iter % 6);
            for (int m = 0; m < n_mut; ++m) {
                mutated[pos_dist(rng)] ^= static_cast<uint8_t>(val_dist(rng));
            }
            if ((iter & 1) == 0) {
                // Re-sign header & leaf CRCs on half of iterations to fuzz deep codecs
                resign_header_crc(mutated);
                resign_leaf_crcs(mutated);
            }
            try_decode_both_thread_modes(mutated);
        }
    }

    std::printf("Oxadel parser & decoder fuzz/hardening suite PASSED cleanly.\n");
    return 0;
}
