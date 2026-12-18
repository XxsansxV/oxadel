#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "oxadel.h"

static int g_failures = 0;

#define CHECK(cond, msg)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[CONFORMANCE FAIL] %s (line %d)\n", (msg), __LINE__); \
            ++g_failures;                                                               \
            return;                                                                     \
        }                                                                               \
    } while (0)

static uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

static uint64_t read_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

static uint32_t fnv1a_32(const uint8_t* data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

static double psnr_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= static_cast<double>(n);
    if (mse <= 1e-12) return 99.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

static double psnr_u16(const uint8_t* a_bytes, const uint8_t* b_bytes, size_t samples) {
    double mse = 0.0;
    for (size_t i = 0; i < samples; ++i) {
        uint16_t va = 0, vb = 0;
        std::memcpy(&va, a_bytes + i * 2, 2);
        std::memcpy(&vb, b_bytes + i * 2, 2);
        double d = static_cast<double>(va) - static_cast<double>(vb);
        mse += d * d;
    }
    mse /= static_cast<double>(samples);
    if (mse <= 1e-12) return 99.0;
    return 10.0 * std::log10((65535.0 * 65535.0) / mse);
}

static std::vector<uint8_t> make_natural_rgb(uint32_t w, uint32_t h) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
            double nx = static_cast<double>(x) / static_cast<double>(w);
            double ny = static_cast<double>(y) / static_cast<double>(h);
            int r = static_cast<int>(128.0 + 70.0 * std::sin(nx * 9.0 + ny * 3.0) +
                                     35.0 * std::cos(nx * 23.0));
            int g = static_cast<int>(120.0 + 80.0 * std::cos(ny * 7.0 - nx * 4.0) +
                                     25.0 * std::sin((nx + ny) * 19.0));
            int b = static_cast<int>(110.0 + 75.0 * std::sin((nx - ny) * 11.0) + 40.0 * ny);
            img[idx + 0] = static_cast<uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
            img[idx + 1] = static_cast<uint8_t>(g < 0 ? 0 : (g > 255 ? 255 : g));
            img[idx + 2] = static_cast<uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
        }
    }
    return img;
}

static std::vector<uint8_t> encode_vec(const uint8_t* pixels, uint32_t w, uint32_t h, uint8_t ch,
                                       uint8_t bps, const oxadel_encode_options& opt,
                                       oxadel_status_code* code_out = nullptr) {
    oxadel_image_view view{};
    view.data = pixels;
    view.width = w;
    view.height = h;
    view.channels = ch;
    view.bytes_per_sample = bps;
    view.row_stride = static_cast<size_t>(w) * ch * bps;

    uint8_t* out_ptr = nullptr;
    size_t out_sz = 0;
    oxadel_status st = oxadel_encode(&view, &opt, &out_ptr, &out_sz);
    if (code_out) *code_out = st.code;
    if (st.code != OXADEL_STATUS_OK) return {};
    std::vector<uint8_t> out(out_ptr, out_ptr + out_sz);
    oxadel_free_buffer(out_ptr);
    return out;
}

static std::vector<uint8_t> decode_vec(const std::vector<uint8_t>& oxd,
                                       const oxadel_decode_options& opt,
                                       oxadel_decoded_image* meta_out = nullptr,
                                       oxadel_status_code* code_out = nullptr) {
    oxadel_decoded_image dec{};
    oxadel_status st = oxadel_decode(oxd.data(), oxd.size(), &opt, &dec);
    if (code_out) *code_out = st.code;
    if (st.code != OXADEL_STATUS_OK) return {};
    if (meta_out) {
        *meta_out = dec;
        meta_out->pixels = nullptr;
        meta_out->metadata_json = nullptr;
    }
    std::vector<uint8_t> out(dec.pixels, dec.pixels + dec.pixel_bytes);
    oxadel_free_image(&dec);
    return out;
}

static void test_ycbcr420_determinism_and_quality() {
    const uint32_t w = 257, h = 193;
    auto img = make_natural_rgb(w, h);

    oxadel_encode_options opt1{};
    oxadel_encode_options_init(&opt1);
    opt1.quality = 85;
    opt1.max_tile = 128;
    opt1.threads = 1;

    oxadel_encode_options opt4 = opt1;
    opt4.threads = 4;

    oxadel_status_code st1 = OXADEL_STATUS_OK, st4 = OXADEL_STATUS_OK;
    auto oxd1 = encode_vec(img.data(), w, h, 3, 1, opt1, &st1);
    auto oxd4 = encode_vec(img.data(), w, h, 3, 1, opt4, &st4);
    CHECK(st1 == OXADEL_STATUS_OK && st4 == OXADEL_STATUS_OK, "ycbcr420 encode ok");
    CHECK(oxd1 == oxd4, "ycbcr420 single-thread vs multi-thread bit-identical bitstream");

    oxadel_decode_options dopt1{};
    oxadel_decode_options_init(&dopt1);
    dopt1.threads = 1;
    oxadel_decode_options dopt4 = dopt1;
    dopt4.threads = 4;

    auto dec1 = decode_vec(oxd1, dopt1, nullptr, &st1);
    auto dec4 = decode_vec(oxd1, dopt4, nullptr, &st4);
    CHECK(st1 == OXADEL_STATUS_OK && st4 == OXADEL_STATUS_OK, "ycbcr420 decode ok");
    CHECK(dec1 == dec4, "ycbcr420 single-thread vs multi-thread bit-identical decode");
    double p = psnr_u8(img.data(), dec1.data(), img.size());
    CHECK(p > 38.0, "ycbcr420 q85 PSNR > 38 dB");
    std::printf("  [PASS] ycbcr420_determinism (size=%zu, PSNR=%.2f dB, hash=%08x)\n", oxd1.size(),
                p, fnv1a_32(dec1.data(), dec1.size()));
}

static void test_xyb_determinism_and_progressive() {
    const uint32_t w = 256, h = 192;
    auto img = make_natural_rgb(w, h);

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.quality = 85;
    opt.color_space = OXADEL_COLOR_XYB;
    opt.max_tile = 128;
    opt.threads = 1;

    oxadel_encode_options opt4 = opt;
    opt4.threads = 4;

    oxadel_status_code st1 = OXADEL_STATUS_OK, st4 = OXADEL_STATUS_OK;
    auto oxd1 = encode_vec(img.data(), w, h, 3, 1, opt, &st1);
    auto oxd4 = encode_vec(img.data(), w, h, 3, 1, opt4, &st4);
    CHECK(st1 == OXADEL_STATUS_OK && st4 == OXADEL_STATUS_OK, "xyb encode ok");
    CHECK(oxd1 == oxd4, "xyb single-thread vs multi-thread bit-identical bitstream");
    CHECK(oxd1.size() >= 64 && oxd1[6] == OXADEL_COLOR_XYB, "xyb header color_space == XYB");

    double prev_psnr = -1.0;
    const uint8_t layers[3] = {1, 2, 0};
    for (uint8_t layer : layers) {
        oxadel_decode_options dopt{};
        oxadel_decode_options_init(&dopt);
        dopt.target_layer = layer;
        oxadel_status_code dst = OXADEL_STATUS_OK;
        auto dec = decode_vec(oxd1, dopt, nullptr, &dst);
        CHECK(dst == OXADEL_STATUS_OK && dec.size() == img.size(), "xyb progressive decode ok");
        double p = psnr_u8(img.data(), dec.data(), img.size());
        CHECK(p > prev_psnr, "xyb progressive target_layer PSNR strictly increases");
        prev_psnr = p;
    }
    CHECK(prev_psnr > 37.0, "xyb full decode PSNR > 37 dB");
    std::printf("  [PASS] xyb_determinism_and_progressive (size=%zu, full_PSNR=%.2f dB)\n",
                oxd1.size(), prev_psnr);
}

static void test_lossless_rgba_and_roi() {
    const uint32_t w = 260, h = 190;
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            rgba[idx + 0] = static_cast<uint8_t>((x * 3u + y) & 255u);
            rgba[idx + 1] = static_cast<uint8_t>((y * 5u + (x >> 1)) & 255u);
            rgba[idx + 2] = static_cast<uint8_t>((x ^ y) & 255u);
            rgba[idx + 3] = static_cast<uint8_t>(((x + y) & 15u) == 0 ? 128u : 255u);
        }
    }

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.lossless = 1;
    opt.max_tile = 128;
    opt.threads = 2;

    oxadel_status_code st = OXADEL_STATUS_OK;
    auto oxd = encode_vec(rgba.data(), w, h, 4, 1, opt, &st);
    CHECK(st == OXADEL_STATUS_OK, "lossless rgba encode ok");

    oxadel_decode_options dopt{};
    oxadel_decode_options_init(&dopt);
    auto full = decode_vec(oxd, dopt, nullptr, &st);
    CHECK(st == OXADEL_STATUS_OK && full == rgba, "lossless rgba bit-exact decode");

    dopt.use_roi = 1;
    dopt.roi_x = 113;
    dopt.roi_y = 97;
    dopt.roi_width = 79;
    dopt.roi_height = 61;
    oxadel_decoded_image meta{};
    auto roi = decode_vec(oxd, dopt, &meta, &st);
    CHECK(st == OXADEL_STATUS_OK, "lossless rgba roi decode ok");
    CHECK(meta.width == dopt.roi_width && meta.height == dopt.roi_height && meta.channels == 4,
          "roi metadata exact");
    for (uint32_t y = 0; y < dopt.roi_height; ++y) {
        const uint8_t* src_row =
            rgba.data() + ((static_cast<size_t>(dopt.roi_y + y) * w) + dopt.roi_x) * 4u;
        const uint8_t* roi_row = roi.data() + static_cast<size_t>(y) * dopt.roi_width * 4u;
        CHECK(std::memcmp(src_row, roi_row, static_cast<size_t>(dopt.roi_width) * 4u) == 0,
              "lossless rgba roi pixel-exact match");
    }
    std::printf("  [PASS] lossless_rgba_and_roi (size=%zu)\n", oxd.size());
}

static void test_binary_palette_mode4() {
    const uint32_t w = 512, h = 512;
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3u, 255u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            bool wall = ((x % 16u == 0) || (y % 16u == 0)) && !((x % 32u == 8) || (y % 32u == 8));
            if (wall) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                img[idx + 0] = 0u;
                img[idx + 1] = 0u;
                img[idx + 2] = 0u;
            }
        }
    }

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.lossless = 1;
    opt.max_tile = 256;
    opt.threads = 2;

    oxadel_status_code st = OXADEL_STATUS_OK;
    auto oxd = encode_vec(img.data(), w, h, 3, 1, opt, &st);
    CHECK(st == OXADEL_STATUS_OK, "binary palette encode ok");
    CHECK(oxd.size() < 8192u, "binary palette compresses 512x512 RGB below 8 KB");

    oxadel_decode_options dopt{};
    oxadel_decode_options_init(&dopt);
    auto dec = decode_vec(oxd, dopt, nullptr, &st);
    CHECK(st == OXADEL_STATUS_OK && dec == img, "binary palette bit-exact decode");
    std::printf("  [PASS] binary_palette_mode4 (size=%zu bytes)\n", oxd.size());
}

static void test_hdr16_lossy() {
    const uint32_t w = 160, h = 128;
    std::vector<uint8_t> img16(static_cast<size_t>(w) * h * 3u * 2u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            double nx = static_cast<double>(x) / static_cast<double>(w);
            double ny = static_cast<double>(y) / static_cast<double>(h);
            uint16_t r = static_cast<uint16_t>(32768.0 + 28000.0 * std::sin(nx * 6.0 + ny * 2.0));
            uint16_t g = static_cast<uint16_t>(32768.0 + 26000.0 * std::cos(ny * 5.0));
            uint16_t b = static_cast<uint16_t>(10000.0 + 45000.0 * nx);
            size_t off = (static_cast<size_t>(y) * w + x) * 6u;
            std::memcpy(img16.data() + off + 0, &r, 2);
            std::memcpy(img16.data() + off + 2, &g, 2);
            std::memcpy(img16.data() + off + 4, &b, 2);
        }
    }

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.quality = 90;
    opt.max_tile = 128;
    opt.threads = 2;

    oxadel_status_code st = OXADEL_STATUS_OK;
    auto oxd = encode_vec(img16.data(), w, h, 3, 2, opt, &st);
    CHECK(st == OXADEL_STATUS_OK, "hdr16 lossy encode ok");

    oxadel_decode_options dopt{};
    oxadel_decode_options_init(&dopt);
    auto dec = decode_vec(oxd, dopt, nullptr, &st);
    CHECK(st == OXADEL_STATUS_OK && dec.size() == img16.size(), "hdr16 lossy decode ok");
    double p = psnr_u16(img16.data(), dec.data(), static_cast<size_t>(w) * h * 3u);
    CHECK(p > 45.0, "hdr16 lossy PSNR > 45 dB");
    std::printf("  [PASS] hdr16_lossy (size=%zu, PSNR=%.2f dB)\n", oxd.size(), p);
}

static void test_antirot_two_tile_repair() {
    const uint32_t w = 256, h = 256;
    auto img = make_natural_rgb(w, h);

    oxadel_encode_options opt{};
    oxadel_encode_options_init(&opt);
    opt.lossless = 1;
    opt.max_tile = 128;
    opt.anti_rot = 1;
    opt.threads = 2;

    oxadel_status_code st = OXADEL_STATUS_OK;
    auto oxd = encode_vec(img.data(), w, h, 3, 1, opt, &st);
    CHECK(st == OXADEL_STATUS_OK && oxd.size() > 64, "anti-rot encode ok");
    CHECK((oxd[9] & 8u) != 0, "anti-rot flag set in header");

    // 64B header layout: leaf_count@21, metadata_len@25, tree_len@29, shared_table_len@33
    const uint32_t leaf_count = read_u32_le(oxd.data() + 21);
    const uint32_t meta_len = read_u32_le(oxd.data() + 25);
    const uint32_t tree_len = read_u32_le(oxd.data() + 29);
    const uint32_t shared_len = read_u32_le(oxd.data() + 33);
    CHECK(leaf_count >= 4, "anti-rot has >= 4 leaves");

    const size_t records_off = 64u + meta_len + tree_len + shared_len;
    const size_t payload_base = records_off + static_cast<size_t>(leaf_count) * 40u;

    // LeafRecord (40B): offset@20 (u64), packed_size@28 (u32)
    const uint64_t off0 = read_u64_le(oxd.data() + records_off + 0 * 40u + 20u);
    const uint32_t len0 = read_u32_le(oxd.data() + records_off + 0 * 40u + 28u);
    const uint64_t off2 = read_u64_le(oxd.data() + records_off + 2 * 40u + 20u);
    const uint32_t len2 = read_u32_le(oxd.data() + records_off + 2 * 40u + 28u);
    CHECK(len0 > 4 && len2 > 4, "valid leaf payload lengths");
    CHECK(payload_base + off2 + len2 <= oxd.size(), "leaf payload bounds valid");

    std::vector<uint8_t> corrupted = oxd;
    corrupted[payload_base + off0 + len0 / 2] ^= 0xA5u;
    corrupted[payload_base + off2 + len2 / 2] ^= 0x5Au;

    oxadel_decode_options dopt{};
    oxadel_decode_options_init(&dopt);
    oxadel_decoded_image meta{};
    auto repaired = decode_vec(corrupted, dopt, &meta, &st);
    CHECK(st == OXADEL_STATUS_OK && repaired == img,
          "anti-rot 2-tile corruption repaired bit-exactly");
    CHECK(meta.was_repaired != 0, "was_repaired flag set after Anti-Rot recovery");
    std::printf("  [PASS] antirot_two_tile_repair (leaves=%u, was_repaired=%u)\n", leaf_count,
                static_cast<unsigned>(meta.was_repaired));
}

int main() {
    std::printf("Running Oxadel Conformance Suite (v%s)...\n", oxadel_version_string());
    test_ycbcr420_determinism_and_quality();
    test_xyb_determinism_and_progressive();
    test_lossless_rgba_and_roi();
    test_binary_palette_mode4();
    test_hdr16_lossy();
    test_antirot_two_tile_repair();
    if (g_failures != 0) {
        std::fprintf(stderr, "Oxadel Conformance Suite FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("All Oxadel conformance tests PASSED.\n");
    return 0;
}
