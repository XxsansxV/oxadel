#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "oxadel_anti_rot.hpp"
#include "oxadel_color.hpp"
#include "oxadel_core.hpp"
#include "oxadel_simd_avx2.hpp"
#include "oxadel_wavelet.hpp"

static int g_failures = 0;

#define CHECK(cond, msg)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[SIMD PARITY FAIL] %s (line %d)\n", (msg), __LINE__); \
            ++g_failures;                                                               \
            return;                                                                     \
        }                                                                               \
    } while (0)

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void test_wavelet_f32_parity() {
    const uint32_t w = 512, h = 512;
    std::vector<float> input(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>((i * 37u + (i >> 5) * 13u) % 256u) - 128.0f;
    }

    std::vector<float> inv_scalar(input.size()), inv_simd(input.size());
    oxadel::simd::set_avx2_override(0);
    auto t0 = std::chrono::steady_clock::now();
    auto fwd_scalar = oxadel::wavelet::forward_2d_f32(input.data(), w, h, 4);
    oxadel::wavelet::inverse_2d_f32(fwd_scalar.data(), w, h, inv_scalar.data(), 4);
    double t_scalar = ms_since(t0);

    oxadel::simd::set_avx2_override(-1);
    auto t1 = std::chrono::steady_clock::now();
    auto fwd_simd = oxadel::wavelet::forward_2d_f32(input.data(), w, h, 4);
    oxadel::wavelet::inverse_2d_f32(fwd_simd.data(), w, h, inv_simd.data(), 4);
    double t_simd = ms_since(t1);

    CHECK(fwd_scalar.size() == fwd_simd.size(), "fwd_2d_f32 size match");
    CHECK(std::memcmp(fwd_scalar.data(), fwd_simd.data(), fwd_scalar.size() * sizeof(float)) == 0,
          "fwd_2d_f32 AVX2 bit-identical to scalar");
    CHECK(std::memcmp(inv_scalar.data(), inv_simd.data(), inv_scalar.size() * sizeof(float)) == 0,
          "inv_2d_f32 AVX2 bit-identical to scalar");

    // Also test odd dimensions
    const uint32_t ow = 137, oh = 99;
    std::vector<float> odd_in(static_cast<size_t>(ow) * oh);
    for (size_t i = 0; i < odd_in.size(); ++i)
        odd_in[i] = static_cast<float>((i * 29u) % 255u) - 127.5f;
    std::vector<float> oinv_s(odd_in.size()), oinv_v(odd_in.size());
    oxadel::simd::set_avx2_override(0);
    auto ofwd_s = oxadel::wavelet::forward_2d_f32(odd_in.data(), ow, oh, 3);
    oxadel::wavelet::inverse_2d_f32(ofwd_s.data(), ow, oh, oinv_s.data(), 3);
    oxadel::simd::set_avx2_override(-1);
    auto ofwd_v = oxadel::wavelet::forward_2d_f32(odd_in.data(), ow, oh, 3);
    oxadel::wavelet::inverse_2d_f32(ofwd_v.data(), ow, oh, oinv_v.data(), 3);
    CHECK(std::memcmp(ofwd_s.data(), ofwd_v.data(), ofwd_s.size() * sizeof(float)) == 0,
          "odd fwd_2d_f32 bit-identical");
    CHECK(std::memcmp(oinv_s.data(), oinv_v.data(), oinv_s.size() * sizeof(float)) == 0,
          "odd inv_2d_f32 bit-identical");

    std::printf("  [PASS] cdf97_2d_f32_parity (512x512 4-lvl: scalar=%.2fms, avx2=%.2fms, %.2fx)\n",
                t_scalar, t_simd, t_scalar / std::max(0.01, t_simd));
}

static void test_color_parity() {
    const uint32_t w = 515, h = 387;  // odd dimensions to exercise both SIMD body & scalar tail
    const size_t n = static_cast<size_t>(w) * h;
    const uint32_t cw = (w + 1) / 2, ch = (h + 1) / 2;

    for (uint8_t channels : {uint8_t{3}, uint8_t{4}}) {
        std::vector<uint8_t> rgb(n * channels);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = static_cast<uint8_t>((i * 73u + 19u) & 255u);

        // 1. YCoCg-R forward & inverse
        std::vector<int16_t> y_s(n), co_s(n), cg_s(n), y_v(n), co_v(n), cg_v(n);
        std::vector<uint8_t> a_s(n), a_v(n), out_s(n * channels), out_v(n * channels);

        oxadel::simd::set_avx2_override(0);
        auto t0 = std::chrono::steady_clock::now();
        oxadel::color::rgb_to_ycocg_r(rgb.data(), n, channels, y_s.data(), co_s.data(), cg_s.data(),
                                      channels == 4 ? a_s.data() : nullptr);
        oxadel::color::ycocg_r_to_rgb(y_s.data(), co_s.data(), cg_s.data(),
                                      channels == 4 ? a_s.data() : nullptr, n, channels,
                                      out_s.data());
        double t_yc_s = ms_since(t0);

        oxadel::simd::set_avx2_override(-1);
        auto t1 = std::chrono::steady_clock::now();
        oxadel::color::rgb_to_ycocg_r(rgb.data(), n, channels, y_v.data(), co_v.data(), cg_v.data(),
                                      channels == 4 ? a_v.data() : nullptr);
        oxadel::color::ycocg_r_to_rgb(y_v.data(), co_v.data(), cg_v.data(),
                                      channels == 4 ? a_v.data() : nullptr, n, channels,
                                      out_v.data());
        double t_yc_v = ms_since(t1);

        CHECK(y_s == y_v && co_s == co_v && cg_s == cg_v, "rgb_to_ycocg_r bit-identical");
        if (channels == 4) CHECK(a_s == a_v, "ycocg_r alpha bit-identical");
        CHECK(out_s == out_v && out_v == rgb, "ycocg_r_to_rgb bit-identical & reversible");

        // 2. Fused RGB -> YCbCr 4:2:0 f32
        std::vector<float> yf_s(n), cbf_s(static_cast<size_t>(cw) * ch),
            crf_s(static_cast<size_t>(cw) * ch);
        std::vector<float> yf_v(n), cbf_v(static_cast<size_t>(cw) * ch),
            crf_v(static_cast<size_t>(cw) * ch);

        oxadel::simd::set_avx2_override(0);
        t0 = std::chrono::steady_clock::now();
        oxadel::color::rgb_to_ycbcr420_f32(rgb.data(), w, h, static_cast<size_t>(w) * channels,
                                           channels, yf_s.data(), cbf_s.data(), crf_s.data(),
                                           channels == 4 ? a_s.data() : nullptr);
        double t_420f_s = ms_since(t0);

        oxadel::simd::set_avx2_override(-1);
        t1 = std::chrono::steady_clock::now();
        oxadel::color::rgb_to_ycbcr420_f32(rgb.data(), w, h, static_cast<size_t>(w) * channels,
                                           channels, yf_v.data(), cbf_v.data(), crf_v.data(),
                                           channels == 4 ? a_v.data() : nullptr);
        double t_420f_v = ms_since(t1);

        CHECK(std::memcmp(yf_s.data(), yf_v.data(), yf_s.size() * sizeof(float)) == 0,
              "rgb_to_ycbcr420_f32 Y exact");
        CHECK(std::memcmp(cbf_s.data(), cbf_v.data(), cbf_s.size() * sizeof(float)) == 0,
              "rgb_to_ycbcr420_f32 Cb exact");
        CHECK(std::memcmp(crf_s.data(), crf_v.data(), crf_s.size() * sizeof(float)) == 0,
              "rgb_to_ycbcr420_f32 Cr exact");

        // 3. YCbCr 4:2:0 -> RGB/RGBA upsample
        std::vector<uint8_t> y8(n), cb8(static_cast<size_t>(cw) * ch),
            cr8(static_cast<size_t>(cw) * ch);
        for (size_t i = 0; i < n; ++i) y8[i] = static_cast<uint8_t>((i * 17u) & 255u);
        for (size_t i = 0; i < cb8.size(); ++i) {
            cb8[i] = static_cast<uint8_t>((i * 31u + 64u) & 255u);
            cr8[i] = static_cast<uint8_t>((i * 47u + 96u) & 255u);
        }

        oxadel::simd::set_avx2_override(0);
        t0 = std::chrono::steady_clock::now();
        oxadel::color::ycbcr420_to_rgb(y8.data(), cb8.data(), cr8.data(),
                                       channels == 4 ? a_s.data() : nullptr, w, h, channels,
                                       out_s.data(), static_cast<size_t>(w) * channels);
        double t_420i_s = ms_since(t0);

        oxadel::simd::set_avx2_override(-1);
        t1 = std::chrono::steady_clock::now();
        oxadel::color::ycbcr420_to_rgb(y8.data(), cb8.data(), cr8.data(),
                                       channels == 4 ? a_v.data() : nullptr, w, h, channels,
                                       out_v.data(), static_cast<size_t>(w) * channels);
        double t_420i_v = ms_since(t1);

        CHECK(out_s == out_v, "ycbcr420_to_rgb bit-identical");

        std::printf(
            "  [PASS] color_parity ch=%u (ycocg: %.2f->%.2fms | 420fwd: %.2f->%.2fms | 420inv: "
            "%.2f->%.2fms)\n",
            static_cast<unsigned>(channels), t_yc_s, t_yc_v, t_420f_s, t_420f_v, t_420i_s,
            t_420i_v);
    }
}

static void test_antirot_gf256_parity() {
    std::vector<std::vector<uint8_t>> payloads(10);
    for (size_t t = 0; t < payloads.size(); ++t) {
        payloads[t].resize(65536u + t * 17u);
        for (size_t i = 0; i < payloads[t].size(); ++i) {
            payloads[t][i] = static_cast<uint8_t>((i * 131u + t * 29u) & 255u);
        }
    }

    oxadel::simd::set_avx2_override(0);
    auto t0 = std::chrono::steady_clock::now();
    auto p_scalar = oxadel::anti_rot::generate_parity_block(payloads);
    double ts = ms_since(t0);

    oxadel::simd::set_avx2_override(-1);
    auto t1 = std::chrono::steady_clock::now();
    auto p_simd = oxadel::anti_rot::generate_parity_block(payloads);
    double tv = ms_since(t1);

    CHECK(p_scalar == p_simd, "anti-rot GF(2^8) parity block AVX2 bit-identical to scalar");
    std::printf("  [PASS] antirot_gf256_parity (640KB: scalar=%.2fms, avx2=%.2fms, %.2fx)\n", ts,
                tv, ts / std::max(0.01, tv));
}

static void test_epf_parity() {
    const uint32_t w = 515, h = 387;
    std::vector<uint8_t> base(static_cast<size_t>(w) * h * 3u);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = static_cast<uint8_t>((i * 53u + (i >> 4) * 19u) & 255u);
    }
    std::vector<oxadel::core::LeafRecord> leaves(1);
    leaves[0].x = 0;
    leaves[0].y = 0;
    leaves[0].w = w;
    leaves[0].h = h;
    leaves[0].codec = OXADEL_CODEC_WAVELET;

    auto img_s = base;
    auto img_v = base;

    oxadel::simd::set_avx2_override(0);
    auto t0 = std::chrono::steady_clock::now();
    oxadel::core::apply_epf_filter(img_s.data(), w, h, 3, leaves, 50, 1);
    double ts = ms_since(t0);

    oxadel::simd::set_avx2_override(-1);
    auto t1 = std::chrono::steady_clock::now();
    oxadel::core::apply_epf_filter(img_v.data(), w, h, 3, leaves, 50, 1);
    double tv = ms_since(t1);

    CHECK(img_v != base, "EPF actually modified pixels at quality=50");
    CHECK(img_s == img_v, "EPF RGB AVX2 bit-identical to SSE2/scalar");
    std::printf("  [PASS] epf_rgb_parity (515x387: sse2=%.2fms, avx2=%.2fms, %.2fx)\n", ts, tv,
                ts / std::max(0.01, tv));
}

int main() {
    std::printf("Running Oxadel SIMD Parity Suite (has_avx2=%d)...\n",
                oxadel::simd::has_avx2() ? 1 : 0);
    test_wavelet_f32_parity();
    test_color_parity();
    test_antirot_gf256_parity();
    test_epf_parity();
    oxadel::simd::set_avx2_override(-1);
    if (g_failures != 0) {
        std::fprintf(stderr, "Oxadel SIMD Parity Suite FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    std::printf("All Oxadel SIMD parity tests PASSED.\n");
    return 0;
}
