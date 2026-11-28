/*
 * Oxadel (The Citadel of Pixels) Public C ABI Implementation
 */

#include "oxadel.h"
#include "oxif.h"
#include "oxadel_anti_rot.hpp"
#include "oxadel_color.hpp"
#include "oxadel_core.hpp"
#include "oxadel_entropy.hpp"
#include "oxadel_wavelet.hpp"
#include "oxadel_palette.hpp"
#include "oxadel_predictive.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void set_status(oxadel_status* status, oxadel_status_code code, const char* msg) {
    if (!status) return;
    status->code = code;
    if (msg) {
        std::strncpy(status->message, msg, sizeof(status->message) - 1);
        status->message[sizeof(status->message) - 1] = '\0';
    } else {
        status->message[0] = '\0';
    }
}

unsigned calculate_levels(uint32_t w, uint32_t h, unsigned max_levels = 5) {
    unsigned lvl = 0;
    while (lvl < max_levels && w >= 16 && h >= 16) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        lvl++;
    }
    return std::max(1u, lvl);
}

} // namespace

extern "C" {

void oxadel_encode_options_init(oxadel_encode_options* options) {
    if (!options) return;
    std::memset(options, 0, sizeof(*options));
    options->struct_size = sizeof(*options);
    options->quality = 80;
    options->lossless = 0;
    options->color_space = OXADEL_COLOR_AUTO;
    options->tile_codec = OXADEL_CODEC_AUTO;
    options->max_tile = 256;
    options->min_tile = 0; // 0 = automatic content-adaptive (photo: max_tile, graphics: 64)
    options->threads = 0; // 0 = automatic multi-core concurrency
    options->anti_rot = 0;
    options->deblock = 0;
}

void oxadel_decode_options_init(oxadel_decode_options* options) {
    if (!options) return;
    std::memset(options, 0, sizeof(*options));
    options->struct_size = sizeof(*options);
    options->threads = 0;
    options->deblock = 0;
    options->target_layer = 0;
    options->use_roi = 0;
    options->max_output_bytes = 1ULL << 32; // 4 GB safety guard
}

const char* oxadel_version_string(void) {
    return "Oxadel 1.0.0 (The Citadel of Pixels)";
}

uint32_t oxadel_version_number(void) {
    return (OXADEL_VERSION_MAJOR << 16) | (OXADEL_VERSION_MINOR << 8) | OXADEL_VERSION_PATCH;
}

void oxadel_free_buffer(uint8_t* buffer) {
    if (buffer) {
        std::free(buffer);
    }
}

void oxadel_free_image(oxadel_decoded_image* image) {
    if (image) {
        if (image->pixels) {
            std::free(image->pixels);
            image->pixels = nullptr;
        }
        if (image->metadata_json) {
            std::free(image->metadata_json);
            image->metadata_json = nullptr;
        }
        std::memset(image, 0, sizeof(*image));
    }
}

// ============================================================================
// Encoding Engine
// ============================================================================

oxadel_status oxadel_encode(const oxadel_image_view* image,
                            const oxadel_encode_options* options,
                            uint8_t** out_data,
                            size_t* out_size) {
    oxadel_status status{OXADEL_STATUS_OK, ""};

    if (!image || !image->data || !image->width || !image->height || !image->channels ||
        image->channels > 4 || (image->bytes_per_sample != 1 && image->bytes_per_sample != 2) ||
        !out_data || !out_size) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "invalid image view or output pointers");
        return status;
    }

    const uint64_t min_stride = static_cast<uint64_t>(image->width) * image->channels * image->bytes_per_sample;
    if (image->row_stride < min_stride) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "image row_stride smaller than width * channels * bytes_per_sample");
        return status;
    }

    oxadel_encode_options opt;
    if (options) {
        if (options->struct_size != 0 && options->struct_size != sizeof(*options)) {
            set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "encode options struct_size mismatch");
            return status;
        }
        opt = *options;
    } else {
        oxadel_encode_options_init(&opt);
    }

    if (opt.max_tile < 16 || opt.max_tile > 4096 || opt.quality < 1 || opt.quality > 100) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "options out of valid bounds");
        return status;
    }

    if (image->bytes_per_sample != 1 && (opt.tile_codec == OXADEL_CODEC_WAVELET || opt.tile_codec == OXADEL_CODEC_PALETTE)) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "wavelet and palette codecs only support 8-bit depth");
        return status;
    }

    if (image->bytes_per_sample > 1 && !opt.lossless) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "16-bit depth currently only supports lossless mode");
        return status;
    }

    // Native in-C target_bytes bisection rate control
    if (opt.target_bytes > 0 && !opt.lossless) {
        uint8_t low = 1, high = 99;
        std::vector<uint8_t> best_result;
        std::vector<uint8_t> last_result;
        oxadel_encode_options test_opt = opt;
        test_opt.target_bytes = 0; // Prevent recursion

        while (low <= high) {
            uint8_t mid = (low + high) / 2;
            test_opt.quality = mid;
            uint8_t* cand_data = nullptr;
            size_t cand_size = 0;
            oxadel_status st = oxadel_encode(image, &test_opt, &cand_data, &cand_size);
            if (st.code == OXADEL_STATUS_OK && cand_data && cand_size > 0) {
                last_result.assign(cand_data, cand_data + cand_size);
                if (cand_size <= opt.target_bytes) {
                    best_result = last_result;
                    low = mid + 1; // Try higher quality
                } else {
                    high = mid - 1; // Exceeded budget, reduce quality
                }
                oxadel_free_buffer(cand_data);
            } else {
                if (cand_data) oxadel_free_buffer(cand_data);
                break;
            }
        }

        const auto& chosen = !best_result.empty() ? best_result : last_result;
        if (chosen.empty()) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "failed to meet target bitrate budget");
            return status;
        }

        *out_data = static_cast<uint8_t*>(std::malloc(chosen.size()));
        if (!*out_data) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "allocation failed for target_bytes output");
            return status;
        }
        std::memcpy(*out_data, chosen.data(), chosen.size());
        *out_size = chosen.size();
        return status;
    }

    try {
        const uint32_t width = image->width;
        const uint32_t height = image->height;
        const uint8_t channels = image->channels;

        // Q98+ routes to the dedicated lossless path to ensure strict monotonicity
        if (opt.quality >= 98) {
            opt.lossless = 1;
        }

        // Detect chroma edge sharpness early for both color space and tiling decisions
        double sharp_chroma_pct = 0.0;
        if (image->bytes_per_sample == 1 && channels >= 3) {
            size_t high_chroma_edges = 0;
            size_t samples = 0;
            const uint32_t step_y = std::max(1u, height / 32);
            const uint32_t step_x = std::max(1u, width / 32);

            for (uint32_t y = 0; y < height; y += step_y) {
                const uint8_t* row = image->data + static_cast<size_t>(y) * image->row_stride;
                for (uint32_t x = 0; x + 1 < width; x += step_x) {
                    samples++;
                    const int32_t r0 = row[x * channels + 0], g0 = row[x * channels + 1], b0 = row[x * channels + 2];
                    const int32_t r1 = row[(x + 1) * channels + 0], g1 = row[(x + 1) * channels + 1], b1 = row[(x + 1) * channels + 2];
                    const int32_t cb0 = (-43 * r0 - 85 * g0 + 128 * b0) >> 8;
                    const int32_t cr0 = (128 * r0 - 107 * g0 - 21 * b0) >> 8;
                    const int32_t cb1 = (-43 * r1 - 85 * g1 + 128 * b1) >> 8;
                    const int32_t cr1 = (128 * r1 - 107 * g1 - 21 * b1) >> 8;
                    if (std::abs(cb1 - cb0) > 20 || std::abs(cr1 - cr0) > 20) {
                        high_chroma_edges++;
                    }
                }
            }
            sharp_chroma_pct = samples > 0 ? (100.0 * high_chroma_edges / samples) : 0.0;
        }

        // Auto-select color space
        oxadel_color_space color_space = static_cast<oxadel_color_space>(opt.color_space);
        if (color_space == OXADEL_COLOR_AUTO) {
            if (channels == 1) {
                color_space = OXADEL_COLOR_GRAY;
            } else if (opt.lossless || opt.quality >= 95) {
                // For lossless and near-lossless (Q >= 95), use 4:4:4 YCoCg-R
                color_space = OXADEL_COLOR_YCOCG_R;
            } else if (sharp_chroma_pct > 1.0) {
                // High-contrast graphics/diagrams: preserve 4:4:4 chroma
                color_space = OXADEL_COLOR_YCBCR_444;
            } else {
                // Photographic content: 4:2:0 subsampling
                color_space = OXADEL_COLOR_YCBCR_420;
            }
        }

        const oxadel_tile_codec tile_codec = static_cast<oxadel_tile_codec>(opt.tile_codec);

        // Per-tile content classifier: palette and predictive candidates only pay
        // off on graphics/text-like or highly predictable tiles. On photographic
        // tiles they are evaluated and rejected, costing more encode time than the
        // wavelet winner itself.
        //
        // The decision is intentionally independent of `quality`/`lossless`: the
        // same tiles are offered to every candidate at every quality level, which
        // is what keeps size(Q) monotonic. If this gate keyed off `lossless`, the
        // lossless path could pick a candidate that was never tried at Q97 and
        // produce a *smaller* file, inverting the contract.
        auto tile_looks_graphic = [](const uint8_t* src, uint32_t w, uint32_t h,
                                     size_t stride, uint8_t channels) -> bool {
            if (channels < 3) return true;

            // Test A: few distinct colors / runs of identical pixels (UI, diagrams).
            const uint32_t sx = std::max(1u, w / 16);
            const uint32_t sy = std::max(1u, h / 16);
            std::unordered_set<uint32_t> seen;
            seen.reserve(160);
            uint32_t flat = 0, total = 0;
            for (uint32_t y = 0; y < h; y += sy) {
                const uint8_t* row = src + static_cast<size_t>(y) * stride;
                uint32_t prev = 0xFFFFFFFFu;
                for (uint32_t x = 0; x < w; x += sx) {
                    const uint8_t* px = row + static_cast<size_t>(x) * channels;
                    const uint32_t key = (static_cast<uint32_t>(px[0]) << 16) |
                                         (static_cast<uint32_t>(px[1]) << 8) |
                                          static_cast<uint32_t>(px[2]);
                    if (key == prev) flat++;
                    prev = key;
                    total++;
                    if (seen.size() <= 128) seen.insert(key);
                }
            }
            if (total != 0 && (seen.size() <= 128 || (flat * 100 / total) > 30)) {
                return true;
            }

            // Test B: predictive zero-rate. Smooth deterministic patterns (gradients,
            // synthetic ramps) are predicted almost exactly by Paeth even though they
            // are neither low-color nor flat, and the range-coded residual beats the
            // wavelet there. A cheap sampled Paeth pass estimates that directly.
            const uint16_t ch = static_cast<uint16_t>(std::min<uint32_t>(channels, 3));
            const int64_t ch_off = static_cast<int64_t>(channels);
            const int64_t row_off = -static_cast<int64_t>(stride);
            const uint32_t px_step = std::max(1u, w / 32);
            const uint32_t py_step = std::max(1u, h / 32);
            uint32_t zeros = 0, counted = 0;
            for (uint32_t y = py_step; y < h; y += py_step) {
                const uint8_t* row = src + static_cast<size_t>(y) * stride;
                for (uint32_t x = px_step; x < w; x += px_step) {
                    const uint8_t* px = row + static_cast<size_t>(x) * channels;
                    for (uint16_t c = 0; c < ch; ++c) {
                        const int64_t ci = static_cast<int64_t>(c);
                        const int32_t a = px[ci - ch_off];
                        const int32_t b = px[ci + row_off];
                        const int32_t cc = px[ci + row_off - ch_off];
                        const int32_t p = a + b - cc;
                        const int32_t pa = std::abs(p - a);
                        const int32_t pb = std::abs(p - b);
                        const int32_t pc = std::abs(p - cc);
                        const int32_t pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : cc);
                        if (static_cast<int32_t>(px[c]) == pred) zeros++;
                        counted++;
                    }
                }
            }
            return counted != 0 && (zeros * 100 / counted) >= 45;
        };

        // 1. Color Transformation
        std::vector<uint8_t> y_plane_u8;
        std::vector<int16_t> y_plane_i16, co_plane, cg_plane;
        std::vector<uint8_t> cb_sub, cr_sub, alpha_plane;

        if (color_space == OXADEL_COLOR_YCOCG_R && (channels == 3 || channels == 4)) {
            const size_t total_pixels = static_cast<size_t>(width) * height;
            y_plane_i16.resize(total_pixels);
            co_plane.resize(total_pixels);
            cg_plane.resize(total_pixels);
            if (channels == 4) alpha_plane.resize(total_pixels);

            oxadel::color::rgb_to_ycocg_r(image->data, total_pixels, channels,
                                          y_plane_i16.data(), co_plane.data(), cg_plane.data(),
                                          channels == 4 ? alpha_plane.data() : nullptr);
        } else if (color_space == OXADEL_COLOR_RGB && (channels == 3 || channels == 4)) {
            const size_t total_pixels = static_cast<size_t>(width) * height;
            y_plane_i16.resize(total_pixels);
            co_plane.resize(total_pixels);
            cg_plane.resize(total_pixels);
            if (channels == 4) alpha_plane.resize(total_pixels);

            for (uint32_t y = 0; y < height; ++y) {
                const uint8_t* row = image->data + static_cast<size_t>(y) * image->row_stride;
                for (uint32_t x = 0; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * width + x;
                    y_plane_i16[idx] = static_cast<int16_t>(row[x * channels + 0]) - 128;
                    co_plane[idx]    = static_cast<int16_t>(row[x * channels + 1]) - 128;
                    cg_plane[idx]    = static_cast<int16_t>(row[x * channels + 2]) - 128;
                    if (channels == 4) alpha_plane[idx] = row[x * channels + 3];
                }
            }
        } else if (color_space == OXADEL_COLOR_YCBCR_444 && (channels == 3 || channels == 4)) {
            const size_t total_pixels = static_cast<size_t>(width) * height;
            y_plane_i16.resize(total_pixels);
            co_plane.resize(total_pixels);
            cg_plane.resize(total_pixels);
            if (channels == 4) alpha_plane.resize(total_pixels);

            for (uint32_t y = 0; y < height; ++y) {
                const uint8_t* row = image->data + static_cast<size_t>(y) * image->row_stride;
                for (uint32_t x = 0; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(y) * width + x;
                    const int32_t r = row[x * channels + 0];
                    const int32_t g = row[x * channels + 1];
                    const int32_t b = row[x * channels + 2];
                    const int32_t y_val  = (77 * r + 150 * g + 29 * b) >> 8;
                    const int32_t cb_val = ((-43 * r - 85 * g + 128 * b) >> 8) + 128;
                    const int32_t cr_val = ((128 * r - 107 * g - 21 * b) >> 8) + 128;
                    y_plane_i16[idx] = static_cast<int16_t>(y_val - 128);
                    co_plane[idx]    = static_cast<int16_t>(cb_val - 128);
                    cg_plane[idx]    = static_cast<int16_t>(cr_val - 128);
                    if (channels == 4) alpha_plane[idx] = row[x * channels + 3];
                }
            }
        } else if (color_space == OXADEL_COLOR_YCBCR_420 && (channels == 3 || channels == 4)) {
            const size_t total_pixels = static_cast<size_t>(width) * height;
            const uint32_t cw = (width + 1) / 2;
            const uint32_t ch = (height + 1) / 2;
            y_plane_u8.resize(total_pixels);
            cb_sub.resize(static_cast<size_t>(cw) * ch);
            cr_sub.resize(static_cast<size_t>(cw) * ch);
            if (channels == 4) alpha_plane.resize(total_pixels);

            oxadel::color::rgb_to_ycbcr420(image->data, width, height, image->row_stride, channels,
                                           y_plane_u8.data(), cb_sub.data(), cr_sub.data(),
                                           channels == 4 ? alpha_plane.data() : nullptr);
        }

        // 2. Build adaptive content-aware quadtree
        std::vector<oxadel::core::QuadNode> leaves;
        std::vector<uint8_t> tree;
        const uint16_t default_min = (sharp_chroma_pct > 1.0) ? std::min<uint16_t>(opt.max_tile, 64) : opt.max_tile;
        const uint16_t min_t = (opt.min_tile > 0) ? std::min<uint16_t>(opt.min_tile, opt.max_tile) : default_min;
        if (image->bytes_per_sample == 1 && image->data) {
            oxadel::core::build_quadtree_adaptive(leaves, tree, 0, 0, width, height, opt.max_tile, min_t,
                                                  image->data, static_cast<uint32_t>(image->row_stride), channels);
        } else {
            oxadel::core::build_quadtree(leaves, tree, 0, 0, width, height, opt.max_tile);
        }

        const uint32_t leaf_count = static_cast<uint32_t>(leaves.size());

        // Multi-threaded leaf worker setup
        const uint32_t concurrency = std::thread::hardware_concurrency();
        const uint32_t num_threads = (opt.threads > 0) ? opt.threads : std::max(1u, concurrency);

        auto run_parallel_leaves = [&](auto fn) {
            if (num_threads <= 1 || leaf_count <= 1) {
                for (uint32_t i = 0; i < leaf_count; ++i) fn(i);
            } else {
                const uint32_t actual_threads = std::min(num_threads, leaf_count);
                std::vector<std::thread> workers;
                workers.reserve(actual_threads);
                std::exception_ptr first_exc = nullptr;
                std::mutex exc_mtx;
                for (uint32_t t = 0; t < actual_threads; ++t) {
                    const uint32_t start_i = (leaf_count * t) / actual_threads;
                    const uint32_t end_i   = (leaf_count * (t + 1)) / actual_threads;
                    workers.emplace_back([&, start_i, end_i]() {
                        try {
                            for (uint32_t i = start_i; i < end_i; ++i) fn(i);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers) if (w.joinable()) w.join();
                if (first_exc) std::rethrow_exception(first_exc);
            }
        };

        // 3. Two-Phase Leaf Encoding with Image-Wide 4-Context Shared Codebook
        struct LeafIntermediate {
            uint8_t codec = OXADEL_CODEC_WAVELET;
            uint8_t flags = 0;
            std::vector<oxadel::entropy::Token> tokens;
            std::vector<uint32_t> tokens_per_channel;
            uint32_t counts[4][256] = {{0}};
            std::vector<uint8_t> fallback_bytes;
        };
        std::vector<LeafIntermediate> leaf_data(leaf_count);

        auto phase1_tokenize = [&](uint32_t i) {
            const auto& leaf = leaves[i];
            auto& ld = leaf_data[i];

            // 1. Solid-Tile Fast Shortcut (1 color: 5 bytes - unbeatable)
            if (image->bytes_per_sample == 1) {
                uint8_t solid_color[4] = {0};
                const uint8_t* leaf_src = image->data +
                    static_cast<size_t>(leaf.y) * image->row_stride +
                    static_cast<size_t>(leaf.x) * channels;
                if (oxadel::palette::is_solid_tile(leaf_src, leaf.w, leaf.h, image->row_stride, channels, solid_color)) {
                    ld.codec = OXADEL_CODEC_PALETTE;
                    ld.flags = 0;
                    ld.fallback_bytes.resize(2 + channels);
                    ld.fallback_bytes[0] = 1;
                    ld.fallback_bytes[1] = 0;
                    std::memcpy(ld.fallback_bytes.data() + 2, solid_color, channels);
                    ld.tokens.clear();
                    ld.tokens_per_channel.clear();
                    return;
                }
            }

            // 2. Candidate Encoding: Palette
            std::vector<uint8_t> pal_payload;
            bool pal_ok = false;
            double pal_sse = 0.0;
            const bool tile_graphic =
                (image->bytes_per_sample != 1) ||
                tile_looks_graphic(image->data +
                                       static_cast<size_t>(leaf.y) * image->row_stride +
                                       static_cast<size_t>(leaf.x) * channels,
                                   leaf.w, leaf.h, image->row_stride, channels);
            const bool want_palette =
                (tile_codec == OXADEL_CODEC_PALETTE) ||
                ((tile_codec == OXADEL_CODEC_AUTO) && tile_graphic);
            if (want_palette && image->bytes_per_sample == 1) {
                const uint8_t* leaf_src = image->data +
                    static_cast<size_t>(leaf.y) * image->row_stride +
                    static_cast<size_t>(leaf.x) * channels;
                if (oxadel::palette::encode_palette_tile(leaf_src, leaf.w, leaf.h, image->row_stride, channels,
                                                         pal_payload, 0, opt.lossless ? 100 : opt.quality, &pal_sse)) {
                    pal_ok = true;
                    if (tile_codec == OXADEL_CODEC_PALETTE) {
                        ld.codec = OXADEL_CODEC_PALETTE;
                        ld.flags = 0;
                        ld.fallback_bytes = std::move(pal_payload);
                        ld.tokens.clear();
                        ld.tokens_per_channel.clear();
                        return;
                    }
                }
            }

            // 3. Candidate Encoding: Predictive (Paeth Range Coder)
            std::vector<uint8_t> pred_payload;
            bool pred_ok = false;
            const uint8_t bps = image->bytes_per_sample;
            const bool want_pred =
                (tile_codec == OXADEL_CODEC_PREDICTIVE) ||
                (tile_codec == OXADEL_CODEC_INTRA_DCT) ||
                (bps == 2) ||
                ((tile_codec == OXADEL_CODEC_AUTO) && tile_graphic);
            if (want_pred) {
                const uint8_t* leaf_src = image->data +
                    static_cast<size_t>(leaf.y) * image->row_stride +
                    static_cast<size_t>(leaf.x) * channels * bps;
                const size_t raw_px_bytes = static_cast<size_t>(leaf.w) * leaf.h * channels * bps;
                if (oxadel::predictive::encode_tile(leaf_src, leaf.w, leaf.h, image->row_stride, channels, bps, pred_payload, raw_px_bytes)) {
                    pred_ok = true;
                    if (tile_codec == OXADEL_CODEC_PREDICTIVE || tile_codec == OXADEL_CODEC_INTRA_DCT || bps == 2) {
                        ld.codec = OXADEL_CODEC_PREDICTIVE;
                        ld.flags = 0;
                        ld.fallback_bytes = std::move(pred_payload);
                        ld.tokens.clear();
                        ld.tokens_per_channel.clear();
                        return;
                    }
                }
            }

            if (bps == 1 && (tile_codec == OXADEL_CODEC_AUTO || tile_codec == OXADEL_CODEC_WAVELET || tile_codec == OXADEL_CODEC_PALETTE)) {
                ld.codec = OXADEL_CODEC_WAVELET;

                if (color_space == OXADEL_COLOR_YCBCR_420 && (channels == 3 || channels == 4)) {
                    const uint32_t cw_leaf = (leaf.w + 1) / 2;
                    const uint32_t ch_leaf = (leaf.h + 1) / 2;
                    const uint32_t cx0 = leaf.x / 2;
                    const uint32_t cy0 = leaf.y / 2;
                    const uint32_t total_cw = (width + 1) / 2;

                    std::vector<int16_t> tile_y(leaf.w * leaf.h);
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            tile_y[ly * leaf.w + lx] = static_cast<int16_t>(y_plane_u8[s_off + lx]) - 128;
                        }
                    }

                    std::vector<int16_t> tile_cb(cw_leaf * ch_leaf);
                    std::vector<int16_t> tile_cr(cw_leaf * ch_leaf);
                    for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
                        const size_t s_off = static_cast<size_t>(cy0 + lcy) * total_cw + cx0;
                        for (uint32_t lcx = 0; lcx < cw_leaf; ++lcx) {
                            tile_cb[lcy * cw_leaf + lcx] = static_cast<int16_t>(cb_sub[s_off + lcx]) - 128;
                            tile_cr[lcy * cw_leaf + lcx] = static_cast<int16_t>(cr_sub[s_off + lcx]) - 128;
                        }
                    }

                    const unsigned lvl_y = calculate_levels(leaf.w, leaf.h, 5);
                    const unsigned lvl_c = calculate_levels(cw_leaf, ch_leaf, 4);

                    auto coefs_y_orig  = oxadel::wavelet::forward_2d(tile_y.data(), leaf.w, leaf.h, false, lvl_y);
                    auto coefs_cb_orig = oxadel::wavelet::forward_2d(tile_cb.data(), cw_leaf, ch_leaf, false, lvl_c);
                    auto coefs_cr_orig = oxadel::wavelet::forward_2d(tile_cr.data(), cw_leaf, ch_leaf, false, lvl_c);

                    auto bands_y  = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                    auto bands_cb = oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);
                    auto bands_cr = oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);

                    const double base_step = (opt.quality >= 80) ?
                        (0.35 + (100.0 - opt.quality) / 20.0 * 1.65) :
                        std::max(2.0, (100.0 - opt.quality) / 10.0);
                    const double lambda = 0.85 * base_step * base_step;

                    std::vector<int> q_candidates = { std::max(1, opt.quality - 4), (int)opt.quality, std::min(99, opt.quality + 4) };
                    if (q_candidates[0] == q_candidates[1]) q_candidates.erase(q_candidates.begin());
                    if (q_candidates.size() > 1 && q_candidates.back() == q_candidates[q_candidates.size() - 2]) q_candidates.pop_back();

                    double best_cost = 1e18;
                    size_t best_wv_bytes = SIZE_MAX;
                    uint8_t best_q = opt.quality;
                    std::vector<oxadel::entropy::Token> best_toks;
                    std::vector<uint32_t> best_toks_per_ch;

                    for (int cand_q : q_candidates) {
                        auto cy  = coefs_y_orig;
                        auto ccb = coefs_cb_orig;
                        auto ccr = coefs_cr_orig;
                        oxadel::wavelet::quantize_subbands(cy.data(), bands_y, cand_q, false);
                        oxadel::wavelet::quantize_subbands(ccb.data(), bands_cb, cand_q, true);
                        oxadel::wavelet::quantize_subbands(ccr.data(), bands_cr, cand_q, true);

                        auto ty  = oxadel::entropy::tokenize_subbands(cy.data(), bands_y, 0);
                        auto tcb = oxadel::entropy::tokenize_subbands(ccb.data(), bands_cb, 1);
                        auto tcr = oxadel::entropy::tokenize_subbands(ccr.data(), bands_cr, 2);

                        std::vector<oxadel::entropy::Token> all_toks;
                        all_toks.reserve(ty.size() + tcb.size() + tcr.size());
                        all_toks.insert(all_toks.end(), ty.begin(), ty.end());
                        all_toks.insert(all_toks.end(), tcb.begin(), tcb.end());
                        all_toks.insert(all_toks.end(), tcr.begin(), tcr.end());

                        auto test_bytes = oxadel::entropy::encode_tokens(all_toks, {
                            static_cast<uint32_t>(ty.size()),
                            static_cast<uint32_t>(tcb.size()),
                            static_cast<uint32_t>(tcr.size())
                        });

                        oxadel::wavelet::dequantize_subbands(cy.data(), bands_y, cand_q, false);
                        std::vector<int16_t> inv_y(leaf.w * leaf.h);
                        oxadel::wavelet::inverse_2d(cy.data(), leaf.w, leaf.h, false, inv_y.data(), lvl_y);

                        double sse = 0;
                        for (size_t p = 0; p < leaf.w * leaf.h; ++p) {
                            double diff = tile_y[p] - inv_y[p];
                            sse += diff * diff;
                        }

                        double cost = sse + lambda * (test_bytes.size() * 8.0);
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_wv_bytes = test_bytes.size();
                            best_q = static_cast<uint8_t>(cand_q);
                            best_toks = std::move(all_toks);
                            best_toks_per_ch = {
                                static_cast<uint32_t>(ty.size()),
                                static_cast<uint32_t>(tcb.size()),
                                static_cast<uint32_t>(tcr.size())
                            };
                        }
                    }

                    if (pal_ok && (pal_sse == 0.0 || pal_payload.size() < best_wv_bytes)) {
                        double cost_pal = pal_sse + lambda * (pal_payload.size() * 8.0);
                        if (cost_pal < best_cost) {
                            best_cost = cost_pal;
                            ld.codec = OXADEL_CODEC_PALETTE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pal_payload);
                            ld.tokens.clear();
                            ld.tokens_per_channel.clear();
                        }
                    }

                    if (pred_ok && pred_payload.size() < best_wv_bytes) {
                        double cost_pred = lambda * (pred_payload.size() * 8.0);
                        if (cost_pred < best_cost) {
                            best_cost = cost_pred;
                            ld.codec = OXADEL_CODEC_PREDICTIVE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pred_payload);
                            ld.tokens.clear();
                            ld.tokens_per_channel.clear();
                        }
                    }

                    if (ld.codec == OXADEL_CODEC_PALETTE || ld.codec == OXADEL_CODEC_PREDICTIVE) {
                        return;
                    }

                    ld.codec = OXADEL_CODEC_WAVELET;
                    ld.flags = best_q;
                    ld.tokens = std::move(best_toks);
                    ld.tokens_per_channel = std::move(best_toks_per_ch);

                    if (channels == 4) {
                        std::vector<int16_t> tile_a(leaf.w * leaf.h);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                tile_a[ly * leaf.w + lx] = static_cast<int16_t>(alpha_plane[s_off + lx]);
                            }
                        }
                        auto coefs_a = oxadel::wavelet::forward_2d(tile_a.data(), leaf.w, leaf.h, true, lvl_y);
                        auto bands_a = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                        auto toks_a = oxadel::entropy::tokenize_subbands(coefs_a.data(), bands_a, 3);
                        ld.tokens_per_channel.push_back(static_cast<uint32_t>(toks_a.size()));
                        ld.tokens.insert(ld.tokens.end(), toks_a.begin(), toks_a.end());
                    }

                    for (const auto& t : ld.tokens) {
                        ld.counts[t.context][t.symbol]++;
                    }

                } else if ((color_space == OXADEL_COLOR_YCOCG_R || color_space == OXADEL_COLOR_RGB || color_space == OXADEL_COLOR_YCBCR_444) && (channels == 3 || channels == 4)) {
                    std::vector<int16_t> tile_y(leaf.w * leaf.h);
                    std::vector<int16_t> tile_co(leaf.w * leaf.h);
                    std::vector<int16_t> tile_cg(leaf.w * leaf.h);

                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            tile_y[ly * leaf.w + lx]  = y_plane_i16[s_off + lx];
                            tile_co[ly * leaf.w + lx] = co_plane[s_off + lx];
                            tile_cg[ly * leaf.w + lx] = cg_plane[s_off + lx];
                        }
                    }

                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (opt.lossless != 0);

                    auto coefs_y_orig  = oxadel::wavelet::forward_2d(tile_y.data(), leaf.w, leaf.h, rev, lvl);
                    auto coefs_co_orig = oxadel::wavelet::forward_2d(tile_co.data(), leaf.w, leaf.h, rev, lvl);
                    auto coefs_cg_orig = oxadel::wavelet::forward_2d(tile_cg.data(), leaf.w, leaf.h, rev, lvl);

                    auto bands_y  = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_co = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_cg = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    if (!rev) {
                        const double base_step = (opt.quality >= 80) ?
                            (0.35 + (100.0 - opt.quality) / 20.0 * 1.65) :
                            std::max(2.0, (100.0 - opt.quality) / 10.0);
                        const double lambda = 0.85 * base_step * base_step;

                        std::vector<int> q_candidates = { std::max(1, opt.quality - 4), (int)opt.quality, std::min(99, opt.quality + 4) };
                        if (q_candidates[0] == q_candidates[1]) q_candidates.erase(q_candidates.begin());
                        if (q_candidates.size() > 1 && q_candidates.back() == q_candidates[q_candidates.size() - 2]) q_candidates.pop_back();

                        double best_cost = 1e18;
                        size_t best_wv_bytes = SIZE_MAX;
                        uint8_t best_q = opt.quality;
                        std::vector<oxadel::entropy::Token> best_toks;
                        std::vector<uint32_t> best_toks_per_ch;

                        for (int cand_q : q_candidates) {
                            auto cy  = coefs_y_orig;
                            auto cco = coefs_co_orig;
                            auto ccg = coefs_cg_orig;
                            oxadel::wavelet::quantize_subbands(cy.data(), bands_y, cand_q, false);
                            oxadel::wavelet::quantize_subbands(cco.data(), bands_co, cand_q, true);
                            oxadel::wavelet::quantize_subbands(ccg.data(), bands_cg, cand_q, true);

                            auto ty  = oxadel::entropy::tokenize_subbands(cy.data(), bands_y, 0);
                            auto tco = oxadel::entropy::tokenize_subbands(cco.data(), bands_co, 1);
                            auto tcg = oxadel::entropy::tokenize_subbands(ccg.data(), bands_cg, 2);

                            std::vector<oxadel::entropy::Token> all_toks;
                            all_toks.reserve(ty.size() + tco.size() + tcg.size());
                            all_toks.insert(all_toks.end(), ty.begin(), ty.end());
                            all_toks.insert(all_toks.end(), tco.begin(), tco.end());
                            all_toks.insert(all_toks.end(), tcg.begin(), tcg.end());

                            auto test_bytes = oxadel::entropy::encode_tokens(all_toks, {
                                static_cast<uint32_t>(ty.size()),
                                static_cast<uint32_t>(tco.size()),
                                static_cast<uint32_t>(tcg.size())
                            });

                            oxadel::wavelet::dequantize_subbands(cy.data(), bands_y, cand_q, false);
                            std::vector<int16_t> inv_y(leaf.w * leaf.h);
                            oxadel::wavelet::inverse_2d(cy.data(), leaf.w, leaf.h, false, inv_y.data(), lvl);

                            double sse = 0;
                            for (size_t p = 0; p < leaf.w * leaf.h; ++p) {
                                double diff = tile_y[p] - inv_y[p];
                                sse += diff * diff;
                            }

                            double cost = sse + lambda * (test_bytes.size() * 8.0);
                            if (cost < best_cost) {
                                best_cost = cost;
                                best_wv_bytes = test_bytes.size();
                                best_q = static_cast<uint8_t>(cand_q);
                                best_toks = std::move(all_toks);
                                best_toks_per_ch = {
                                    static_cast<uint32_t>(ty.size()),
                                    static_cast<uint32_t>(tco.size()),
                                    static_cast<uint32_t>(tcg.size())
                                };
                            }
                        }

                        if (pred_ok && pred_payload.size() < best_wv_bytes) {
                            double cost_pred = lambda * (pred_payload.size() * 8.0);
                            if (cost_pred < best_cost) {
                                best_cost = cost_pred;
                                ld.codec = OXADEL_CODEC_PREDICTIVE;
                                ld.flags = 0;
                                ld.fallback_bytes = std::move(pred_payload);
                                ld.tokens.clear();
                                ld.tokens_per_channel.clear();
                            }
                        }
                        if (pal_ok && (pal_sse == 0.0 || pal_payload.size() < best_wv_bytes)) {
                            double cost_pal = pal_sse + lambda * (pal_payload.size() * 8.0);
                            if (cost_pal < best_cost) {
                                best_cost = cost_pal;
                                ld.codec = OXADEL_CODEC_PALETTE;
                                ld.flags = 0;
                                ld.fallback_bytes = std::move(pal_payload);
                                ld.tokens.clear();
                                ld.tokens_per_channel.clear();
                            }
                        }
                        if (ld.codec == OXADEL_CODEC_PREDICTIVE || ld.codec == OXADEL_CODEC_PALETTE) {
                            return;
                        }

                        ld.codec = OXADEL_CODEC_WAVELET;
                        ld.flags = best_q;
                        ld.tokens = std::move(best_toks);
                        ld.tokens_per_channel = std::move(best_toks_per_ch);

                    } else {
                        auto toks_y  = oxadel::entropy::tokenize_subbands(coefs_y_orig.data(), bands_y, 0);
                        auto toks_co = oxadel::entropy::tokenize_subbands(coefs_co_orig.data(), bands_co, 1);
                        auto toks_cg = oxadel::entropy::tokenize_subbands(coefs_cg_orig.data(), bands_cg, 2);

                        ld.flags = 0;
                        ld.tokens_per_channel = {
                            static_cast<uint32_t>(toks_y.size()),
                            static_cast<uint32_t>(toks_co.size()),
                            static_cast<uint32_t>(toks_cg.size())
                        };
                        ld.tokens.reserve(toks_y.size() + toks_co.size() + toks_cg.size());
                        ld.tokens.insert(ld.tokens.end(), toks_y.begin(), toks_y.end());
                        ld.tokens.insert(ld.tokens.end(), toks_co.begin(), toks_co.end());
                        ld.tokens.insert(ld.tokens.end(), toks_cg.begin(), toks_cg.end());
                    }

                    if (channels == 4) {
                        std::vector<int16_t> tile_a(leaf.w * leaf.h);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                tile_a[ly * leaf.w + lx] = alpha_plane[s_off + lx];
                            }
                        }
                        auto coefs_a = oxadel::wavelet::forward_2d(tile_a.data(), leaf.w, leaf.h, true, lvl);
                        auto bands_a = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                        auto toks_a = oxadel::entropy::tokenize_subbands(coefs_a.data(), bands_a, 3);
                        ld.tokens_per_channel.push_back(static_cast<uint32_t>(toks_a.size()));
                        ld.tokens.insert(ld.tokens.end(), toks_a.begin(), toks_a.end());
                    }

                    if (rev) {
                        auto test_wv = oxadel::entropy::encode_tokens(ld.tokens, ld.tokens_per_channel);
                        const size_t wv_sz = test_wv.size();
                        const size_t pred_sz = pred_ok ? pred_payload.size() : SIZE_MAX;
                        const size_t pal_sz = pal_ok ? pal_payload.size() : SIZE_MAX;

                        if (pal_sz < wv_sz && pal_sz < pred_sz) {
                            ld.codec = OXADEL_CODEC_PALETTE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pal_payload);
                            ld.tokens.clear();
                            ld.tokens_per_channel.clear();
                            return;
                        } else if (pred_sz < wv_sz && pred_sz < pal_sz) {
                            ld.codec = OXADEL_CODEC_PREDICTIVE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pred_payload);
                            ld.tokens.clear();
                            ld.tokens_per_channel.clear();
                            return;
                        }
                    }

                    for (const auto& t : ld.tokens) {
                        ld.counts[t.context][t.symbol]++;
                    }

                } else {
                    // Grayscale
                    std::vector<int16_t> tile_gray(leaf.w * leaf.h);
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const uint8_t* src_row = image->data +
                            static_cast<size_t>(leaf.y + ly) * image->row_stride +
                            static_cast<size_t>(leaf.x) * channels;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            tile_gray[ly * leaf.w + lx] = static_cast<int16_t>(src_row[lx * channels]) - 128;
                        }
                    }

                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (opt.lossless != 0);
                    auto coefs = oxadel::wavelet::forward_2d(tile_gray.data(), leaf.w, leaf.h, rev, lvl);
                    auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    if (!rev) {
                        oxadel::wavelet::quantize_subbands(coefs.data(), bands, opt.quality, false);
                    }

                    auto toks = oxadel::entropy::tokenize_subbands(coefs.data(), bands, 0);
                    ld.tokens_per_channel = { static_cast<uint32_t>(toks.size()) };
                    ld.tokens = std::move(toks);
                    for (const auto& t : ld.tokens) {
                        ld.counts[t.context][t.symbol]++;
                    }
                }

            } else {
                // Raw fallback: store literal uncompressed pixels from original image
                ld.codec = OXADEL_CODEC_RAW;
                const uint8_t bps = image->bytes_per_sample;
                const size_t row_bytes = static_cast<size_t>(leaf.w) * channels * bps;
                ld.fallback_bytes.resize(row_bytes * leaf.h);
                uint8_t* dst = ld.fallback_bytes.data();
                for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                    const uint8_t* src_row = image->data +
                        static_cast<size_t>(leaf.y + ly) * image->row_stride +
                        static_cast<size_t>(leaf.x) * channels * bps;
                    std::memcpy(dst + static_cast<size_t>(ly) * row_bytes, src_row, row_bytes);
                }
            }
        };

        // Run Phase 1 across threads
        run_parallel_leaves(phase1_tokenize);

        // Build global 4-context shared codebook across leaves
        bool has_wavelet = false;
        for (uint32_t i = 0; i < leaf_count; ++i) {
            if (leaf_data[i].codec == OXADEL_CODEC_WAVELET) {
                has_wavelet = true;
                break;
            }
        }
        std::vector<uint8_t> shared_cb;
        if (has_wavelet) {
            uint32_t global_counts[4][256] = {{0}};
            for (uint32_t i = 0; i < leaf_count; ++i) {
                if (leaf_data[i].codec == OXADEL_CODEC_WAVELET) {
                    for (int c = 0; c < 4; ++c) {
                        for (int s = 0; s < 256; ++s) {
                            global_counts[c][s] += leaf_data[i].counts[c][s];
                        }
                    }
                }
            }
            shared_cb = oxadel::entropy::build_shared_codebook_4ctx(global_counts);
        }

        // Run Phase 2 (rANS encode using shared codebook) across threads
        struct LeafPayload {
            uint8_t codec;
            uint8_t flags;
            uint32_t crc;
            std::vector<uint8_t> bytes;
        };
        std::vector<LeafPayload> payloads(leaf_count);

        auto phase2_encode = [&](uint32_t i) {
            auto& ld = leaf_data[i];
            LeafPayload& lp = payloads[i];
            lp.codec = ld.codec;
            lp.flags = ld.flags;
            if (ld.codec == OXADEL_CODEC_WAVELET) {
                lp.bytes = oxadel::entropy::encode_tokens(ld.tokens, ld.tokens_per_channel, &shared_cb);
            } else {
                lp.bytes = std::move(ld.fallback_bytes);
            }
            lp.crc = oxadel::core::crc32c(lp.bytes.data(), lp.bytes.size());
        };

        run_parallel_leaves(phase2_encode);

        uint64_t total_payload_bytes = 0;
        for (uint32_t i = 0; i < leaf_count; ++i) {
            total_payload_bytes += payloads[i].bytes.size();
        }

        // Anti-Rot Parity Generation
        std::vector<uint8_t> parity_bytes;
        if (opt.anti_rot) {
            std::vector<std::vector<uint8_t>> raw_payloads(leaf_count);
            for (uint32_t i = 0; i < leaf_count; ++i) {
                raw_payloads[i] = payloads[i].bytes;
            }
            parity_bytes = oxadel::anti_rot::generate_parity_block(raw_payloads);
        }

        // Multiplex Shared Table (Shared Codebook and/or Anti-Rot Parity)
        const bool has_shared_cb = !shared_cb.empty();
        std::vector<uint8_t> shared_section;
        if (has_shared_cb && opt.anti_rot) {
            const uint32_t cb_sz = static_cast<uint32_t>(shared_cb.size());
            shared_section.resize(4 + cb_sz + parity_bytes.size());
            shared_section[0] = static_cast<uint8_t>(cb_sz & 0xFF);
            shared_section[1] = static_cast<uint8_t>((cb_sz >> 8) & 0xFF);
            shared_section[2] = static_cast<uint8_t>((cb_sz >> 16) & 0xFF);
            shared_section[3] = static_cast<uint8_t>((cb_sz >> 24) & 0xFF);
            std::memcpy(shared_section.data() + 4, shared_cb.data(), cb_sz);
            std::memcpy(shared_section.data() + 4 + cb_sz, parity_bytes.data(), parity_bytes.size());
        } else if (has_shared_cb) {
            shared_section = std::move(shared_cb);
        } else if (opt.anti_rot) {
            shared_section = std::move(parity_bytes);
        }

        // 4. Assemble Container
        oxadel::core::Header h{};
        std::memcpy(h.magic, "OXAD", 4);
        h.version = 1;
        h.profile = opt.anti_rot ? 2 : 0;
        h.color_space = static_cast<uint8_t>(color_space);
        h.depth = image->bytes_per_sample == 1 ? 8 : 16;
        h.channels = channels;
        h.flags = opt.lossless ? 1 : 0;
        if (opt.deblock || (opt.quality < 65 && !opt.lossless)) h.flags |= 2;
        if (has_shared_cb) h.flags |= 4; // shared codebook
        if (opt.anti_rot) h.flags |= 8;  // anti-rot
        h.width = width;
        h.height = height;
        h.max_tile = opt.max_tile;
        h.quality = opt.quality;
        h.leaf_count = leaf_count;
        h.metadata_len = opt.metadata_json ? static_cast<uint32_t>(opt.metadata_len) : 0;
        h.tree_len = static_cast<uint32_t>(tree.size());
        h.shared_table_len = static_cast<uint32_t>(shared_section.size());
        h.payload_len = total_payload_bytes;

        const size_t header_len = oxadel::core::kHeaderSize;
        const size_t records_bytes = static_cast<size_t>(leaf_count) * oxadel::core::kRecordSize;
        const size_t total_wire_size = header_len + h.metadata_len + h.tree_len + h.shared_table_len + records_bytes + total_payload_bytes;

        uint8_t* wire_buf = static_cast<uint8_t*>(std::malloc(total_wire_size));
        if (!wire_buf) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "failed to allocate container wire buffer");
            return status;
        }

        // Write header
        auto hdr_bytes = oxadel::core::write_header(h);
        std::memcpy(wire_buf, hdr_bytes.data(), header_len);

        size_t cur_offset = header_len;

        // Write metadata
        if (h.metadata_len > 0) {
            std::memcpy(wire_buf + cur_offset, opt.metadata_json, h.metadata_len);
            cur_offset += h.metadata_len;
        }

        // Write tree
        if (h.tree_len > 0) {
            std::memcpy(wire_buf + cur_offset, tree.data(), h.tree_len);
            cur_offset += h.tree_len;
        }

        // Write shared table (shared codebook and/or parity bytes)
        if (h.shared_table_len > 0) {
            std::memcpy(wire_buf + cur_offset, shared_section.data(), h.shared_table_len);
            cur_offset += h.shared_table_len;
        }

        // Write leaf records & payloads
        uint8_t* records_ptr = wire_buf + cur_offset;
        uint8_t* payload_ptr = records_ptr + records_bytes;
        uint64_t current_payload_offset = 0;

        for (uint32_t i = 0; i < leaf_count; ++i) {
            const auto& leaf = leaves[i];
            const auto& pl = payloads[i];
            uint8_t* r_ptr = records_ptr + static_cast<size_t>(i) * oxadel::core::kRecordSize;

            auto write32 = [](uint8_t* p, uint32_t v) {
                p[0] = static_cast<uint8_t>(v & 0xFF);
                p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
                p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
                p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
            };
            auto write64 = [&](uint8_t* p, uint64_t v) {
                write32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
                write32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
            };

            write32(r_ptr, leaf.x);
            write32(r_ptr + 4, leaf.y);
            write32(r_ptr + 8, leaf.w);
            write32(r_ptr + 12, leaf.h);
            r_ptr[16] = pl.codec;
            r_ptr[17] = pl.flags; // per-tile RDO quality or flags
            r_ptr[18] = 0; r_ptr[19] = 0; // reserved
            write64(r_ptr + 20, current_payload_offset);
            write32(r_ptr + 28, static_cast<uint32_t>(pl.bytes.size()));
            write32(r_ptr + 32, pl.crc);
            r_ptr[36] = 0; r_ptr[37] = 0; r_ptr[38] = 0; r_ptr[39] = 0; // 4 bytes padding

            std::memcpy(payload_ptr + current_payload_offset, pl.bytes.data(), pl.bytes.size());
            current_payload_offset += pl.bytes.size();
        }

        *out_data = wire_buf;
        *out_size = total_wire_size;

    } catch (const std::exception& e) {
        set_status(&status, OXADEL_STATUS_INTERNAL_ERROR, e.what());
    }

    return status;
}

// ============================================================================
// Decoding Engine
// ============================================================================

oxadel_status oxadel_decode(const uint8_t* data,
                            size_t size,
                            const oxadel_decode_options* options,
                            oxadel_decoded_image* out_image) {
    oxadel_status status{OXADEL_STATUS_OK, ""};

    if (!data || !size || !out_image) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "invalid data or output pointer");
        return status;
    }

    oxadel_decode_options opt;
    if (options) {
        if (options->struct_size != 0 && options->struct_size != sizeof(*options)) {
            set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "decode options struct_size mismatch");
            return status;
        }
        opt = *options;
    } else {
        oxadel_decode_options_init(&opt);
    }

    std::memset(out_image, 0, sizeof(*out_image));

    try {
        oxadel::core::ContainerInfo info = oxadel::core::parse_container(data, size);
        const auto& h = info.header;

        const uint64_t total_pixels_64 = static_cast<uint64_t>(h.width) * h.height;
        const size_t bytes_per_sample = h.depth == 16 ? 2 : 1;
        if (total_pixels_64 == 0 ||
            total_pixels_64 > (UINT64_MAX / (static_cast<uint64_t>(h.channels) * bytes_per_sample))) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "decoded image dimensions overflow");
            return status;
        }
        const uint64_t pixel_bytes_64 = total_pixels_64 * h.channels * bytes_per_sample;
        if (pixel_bytes_64 > opt.max_output_bytes || pixel_bytes_64 > SIZE_MAX) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "decoded image exceeds max_output_bytes");
            return status;
        }

        const size_t total_pixels = static_cast<size_t>(total_pixels_64);
        const size_t pixel_bytes = static_cast<size_t>(pixel_bytes_64);

        std::unique_ptr<uint8_t, decltype(&std::free)> pixel_buf_guard(
            static_cast<uint8_t*>(std::calloc(1, pixel_bytes)), &std::free);
        if (!pixel_buf_guard) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "failed to allocate pixel memory");
            return status;
        }
        uint8_t* pixel_buf = pixel_buf_guard.get();

        const uint64_t meta_start = oxadel::core::kHeaderSize;
        const uint64_t tree_start = meta_start + h.metadata_len;
        const uint64_t shared_start = tree_start + h.tree_len;
        const uint64_t table_start = shared_start + h.shared_table_len;
        const uint64_t payload_base = table_start + static_cast<uint64_t>(h.leaf_count) * oxadel::core::kRecordSize;

        // Extract payloads & CRCs
        std::vector<std::vector<uint8_t>> leaf_payloads(info.leaves.size());
        std::vector<uint32_t> expected_crcs(info.leaves.size());

        for (size_t i = 0; i < info.leaves.size(); ++i) {
            const auto& lf = info.leaves[i];
            expected_crcs[i] = lf.crc32c;
            const uint8_t* src = data + payload_base + lf.offset;
            leaf_payloads[i].assign(src, src + lf.packed_size);
        }

        // Demultiplex Shared Table (Shared Codebook and/or Anti-Rot Parity)
        const std::vector<uint8_t>* shared_cb_ptr = nullptr;
        std::vector<uint8_t> parsed_cb;
        const uint8_t* parity_ptr = nullptr;
        size_t parity_len = 0;

        if ((h.flags & 4) && (h.flags & 8)) {
            if (info.shared_table.size() >= 4) {
                const uint32_t cb_len = static_cast<uint32_t>(info.shared_table[0]) |
                                       (static_cast<uint32_t>(info.shared_table[1]) << 8) |
                                       (static_cast<uint32_t>(info.shared_table[2]) << 16) |
                                       (static_cast<uint32_t>(info.shared_table[3]) << 24);
                if (4 + cb_len <= info.shared_table.size()) {
                    parsed_cb.assign(info.shared_table.data() + 4, info.shared_table.data() + 4 + cb_len);
                    shared_cb_ptr = &parsed_cb;
                    parity_ptr = info.shared_table.data() + 4 + cb_len;
                    parity_len = info.shared_table.size() - (4 + cb_len);
                }
            }
        } else if (h.flags & 4) {
            parsed_cb = info.shared_table;
            shared_cb_ptr = &parsed_cb;
        } else if (h.flags & 8) {
            parity_ptr = info.shared_table.data();
            parity_len = info.shared_table.size();
        }

        // Anti-Rot Self-Healing Verification & Repair (or strict CRC32C verification)
        bool was_repaired = false;
        if (h.flags & 8) { // Anti-rot flag
            const bool ok = oxadel::anti_rot::check_and_repair(
                leaf_payloads, expected_crcs,
                parity_ptr, parity_len,
                was_repaired);
            if (!ok) {
                set_status(&status, OXADEL_STATUS_CORRUPT_DATA, "fatal: unrecoverable bit-rot or tile corruption");
                return status;
            }
        } else {
            for (size_t i = 0; i < leaf_payloads.size(); ++i) {
                const uint32_t actual_crc = oxadel::core::crc32c(leaf_payloads[i].data(), leaf_payloads[i].size());
                if (actual_crc != expected_crcs[i]) {
                    set_status(&status, OXADEL_STATUS_CORRUPT_DATA, "tile payload CRC32C mismatch");
                    return status;
                }
            }
        }

        oxadel_color_space color_space = static_cast<oxadel_color_space>(h.color_space);

        // Multi-threaded decoding setup
        const uint32_t concurrency = std::thread::hardware_concurrency();
        const uint32_t num_threads = (opt.threads > 0) ? opt.threads : std::max(1u, concurrency);
        const uint32_t leaf_count = static_cast<uint32_t>(info.leaves.size());

        auto run_decode_parallel = [&](auto fn) {
            if (num_threads <= 1 || leaf_count <= 1) {
                for (uint32_t i = 0; i < leaf_count; ++i) fn(i);
            } else {
                const uint32_t actual_threads = std::min(num_threads, leaf_count);
                std::vector<std::thread> workers;
                workers.reserve(actual_threads);
                std::exception_ptr first_exc = nullptr;
                std::mutex exc_mtx;
                for (uint32_t t = 0; t < actual_threads; ++t) {
                    const uint32_t start_i = (leaf_count * t) / actual_threads;
                    const uint32_t end_i   = (leaf_count * (t + 1)) / actual_threads;
                    workers.emplace_back([&, start_i, end_i]() {
                        try {
                            for (uint32_t i = start_i; i < end_i; ++i) fn(i);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers) if (w.joinable()) w.join();
                if (first_exc) std::rethrow_exception(first_exc);
            }
        };

        // Validate leaf codecs against container bit depth
        for (const auto& leaf : info.leaves) {
            if (bytes_per_sample > 1 &&
                (leaf.codec == OXADEL_CODEC_WAVELET || leaf.codec == OXADEL_CODEC_PALETTE)) {
                throw std::runtime_error("wavelet and palette tiles are only valid for 8-bit depth");
            }
            if (leaf.codec != OXADEL_CODEC_WAVELET && leaf.codec != OXADEL_CODEC_PALETTE &&
                leaf.codec != OXADEL_CODEC_PREDICTIVE && leaf.codec != OXADEL_CODEC_RAW) {
                throw std::runtime_error("unknown leaf tile codec");
            }
        }

        if ((color_space == OXADEL_COLOR_YCOCG_R || color_space == OXADEL_COLOR_RGB || color_space == OXADEL_COLOR_YCBCR_444) && (h.channels == 3 || h.channels == 4)) {
            std::vector<int16_t> y_plane(total_pixels);
            std::vector<int16_t> co_plane(total_pixels);
            std::vector<int16_t> cg_plane(total_pixels);
            std::vector<uint8_t> alpha_plane(h.channels == 4 ? total_pixels : 0);

            auto decode_leaf_ycocg = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (h.flags & 1) != 0;

                    auto bands_y  = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_co = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_cg = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {bands_y, bands_co, bands_cg};
                    const size_t tile_pixels = static_cast<size_t>(leaf.w) * leaf.h;

                    std::vector<int32_t> coefs_y(tile_pixels);
                    std::vector<int32_t> coefs_co(tile_pixels);
                    std::vector<int32_t> coefs_cg(tile_pixels);
                    std::vector<int32_t> coefs_a;

                    std::vector<int32_t*> out_planes = {coefs_y.data(), coefs_co.data(), coefs_cg.data()};
                    if (h.channels == 4) {
                        coefs_a.resize(tile_pixels);
                        auto bands_a = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                        all_bands.push_back(bands_a);
                        out_planes.push_back(coefs_a.data());
                    }

                    if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands, out_planes, shared_cb_ptr)) {
                        throw std::runtime_error("failed to decode wavelet bitstream");
                    }

                    if (!rev) {
                        const uint8_t leaf_q = (leaf.flags > 0) ? leaf.flags : h.quality;
                        oxadel::wavelet::dequantize_subbands(coefs_y.data(), bands_y, leaf_q, false);
                        oxadel::wavelet::dequantize_subbands(coefs_co.data(), bands_co, leaf_q, true);
                        oxadel::wavelet::dequantize_subbands(coefs_cg.data(), bands_cg, leaf_q, true);
                    }

                    std::vector<int16_t> inv_y(tile_pixels);
                    std::vector<int16_t> inv_co(tile_pixels);
                    std::vector<int16_t> inv_cg(tile_pixels);

                    oxadel::wavelet::inverse_2d(coefs_y.data(), leaf.w, leaf.h, rev, inv_y.data(), lvl);
                    oxadel::wavelet::inverse_2d(coefs_co.data(), leaf.w, leaf.h, rev, inv_co.data(), lvl);
                    oxadel::wavelet::inverse_2d(coefs_cg.data(), leaf.w, leaf.h, rev, inv_cg.data(), lvl);

                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t dst_start = static_cast<size_t>(leaf.y + ly) * h.width + leaf.x;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            const size_t s_idx = ly * leaf.w + lx;
                            y_plane[dst_start + lx]  = inv_y[s_idx];
                            co_plane[dst_start + lx] = inv_co[s_idx];
                            cg_plane[dst_start + lx] = inv_cg[s_idx];
                        }
                    }

                    if (h.channels == 4) {
                        std::vector<int16_t> inv_a(leaf.w * leaf.h);
                        oxadel::wavelet::inverse_2d(coefs_a.data(), leaf.w, leaf.h, true, inv_a.data(), lvl);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(leaf.y + ly) * h.width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                alpha_plane[dst_start + lx] = static_cast<uint8_t>(std::clamp<int16_t>(inv_a[ly * leaf.w + lx], 0, 255));
                            }
                        }
                    }

                } else {
                    return; // Palette, predictive, and raw tiles are restored directly to destination pixels
                }
            };

            run_decode_parallel(decode_leaf_ycocg);

            if (bytes_per_sample == 1) {
                if (color_space == OXADEL_COLOR_YCOCG_R) {
                    oxadel::color::ycocg_r_to_rgb(y_plane.data(), co_plane.data(), cg_plane.data(),
                                                  h.channels == 4 ? alpha_plane.data() : nullptr,
                                                  total_pixels, h.channels, pixel_buf);
                } else if (color_space == OXADEL_COLOR_RGB) {
                    for (size_t p = 0; p < total_pixels; ++p) {
                        pixel_buf[p * h.channels + 0] = static_cast<uint8_t>(std::clamp<int16_t>(y_plane[p] + 128, 0, 255));
                        pixel_buf[p * h.channels + 1] = static_cast<uint8_t>(std::clamp<int16_t>(co_plane[p] + 128, 0, 255));
                        pixel_buf[p * h.channels + 2] = static_cast<uint8_t>(std::clamp<int16_t>(cg_plane[p] + 128, 0, 255));
                        if (h.channels == 4) pixel_buf[p * h.channels + 3] = alpha_plane[p];
                    }
                } else if (color_space == OXADEL_COLOR_YCBCR_444) {
                    for (size_t p = 0; p < total_pixels; ++p) {
                        const int32_t y = static_cast<int32_t>(y_plane[p]) + 128;
                        const int32_t cb = static_cast<int32_t>(co_plane[p]);
                        const int32_t cr = static_cast<int32_t>(cg_plane[p]);
                        pixel_buf[p * h.channels + 0] = static_cast<uint8_t>(std::clamp<int32_t>(y + ((359 * cr) >> 8), 0, 255));
                        pixel_buf[p * h.channels + 1] = static_cast<uint8_t>(std::clamp<int32_t>(y - ((88 * cb + 183 * cr) >> 8), 0, 255));
                        pixel_buf[p * h.channels + 2] = static_cast<uint8_t>(std::clamp<int32_t>(y + ((454 * cb) >> 8), 0, 255));
                        if (h.channels == 4) pixel_buf[p * h.channels + 3] = alpha_plane[p];
                    }
                }
            }

            // Restore exact palette, predictive, and raw tiles directly to destination pixels
            for (size_t i = 0; i < leaf_count; ++i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(leaf.y) * h.width * h.channels * bytes_per_sample + static_cast<size_t>(leaf.x) * h.channels * bytes_per_sample;
                const size_t stride = static_cast<size_t>(h.width) * h.channels * bytes_per_sample;

                if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h, stride, h.channels)) {
                        throw std::runtime_error("failed to decode palette tile in YCoCg-R/RGB/444");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT || leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h,
                                                        stride, h.channels, bytes_per_sample)) {
                        throw std::runtime_error("failed to decode predictive tile in YCoCg-R/RGB/444");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels * bytes_per_sample;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in YCoCg-R/RGB/444");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * stride, src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            }

        } else if (color_space == OXADEL_COLOR_YCBCR_420 && (h.channels == 3 || h.channels == 4)) {
            if (bytes_per_sample != 1) {
                throw std::runtime_error("YCbCr 4:2:0 only supports 8-bit depth");
            }
            const size_t total_pix = static_cast<size_t>(h.width) * h.height;
            const uint32_t cw = (h.width + 1) / 2;
            const uint32_t ch = (h.height + 1) / 2;
            std::vector<uint8_t> y_plane(total_pix);
            std::vector<uint8_t> cb_sub(static_cast<size_t>(cw) * ch);
            std::vector<uint8_t> cr_sub(static_cast<size_t>(cw) * ch);
            std::vector<uint8_t> alpha_plane(h.channels == 4 ? total_pix : 0);

            auto decode_leaf_ycbcr = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const uint32_t cw_leaf = (leaf.w + 1) / 2;
                    const uint32_t ch_leaf = (leaf.h + 1) / 2;
                    const uint32_t cx0 = leaf.x / 2;
                    const uint32_t cy0 = leaf.y / 2;
                    const uint32_t total_cw = cw;
                    if (cx0 > total_cw || cw_leaf > total_cw - cx0 ||
                        cy0 > ch || ch_leaf > ch - cy0) {
                        throw std::runtime_error("YCbCr 4:2:0 leaf chroma bounds overflow");
                    }

                    const unsigned lvl_y = calculate_levels(leaf.w, leaf.h, 5);
                    const unsigned lvl_c = calculate_levels(cw_leaf, ch_leaf, 4);

                    auto bands_y  = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                    auto bands_cb = oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);
                    auto bands_cr = oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {bands_y, bands_cb, bands_cr};
                    std::vector<int32_t> coefs_y(static_cast<size_t>(leaf.w) * leaf.h);
                    std::vector<int32_t> coefs_cb(static_cast<size_t>(cw_leaf) * ch_leaf);
                    std::vector<int32_t> coefs_cr(static_cast<size_t>(cw_leaf) * ch_leaf);
                    std::vector<int32_t> coefs_a;

                    std::vector<int32_t*> out_planes = {coefs_y.data(), coefs_cb.data(), coefs_cr.data()};
                    if (h.channels == 4) {
                        coefs_a.resize(static_cast<size_t>(leaf.w) * leaf.h);
                        auto bands_a = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                        all_bands.push_back(bands_a);
                        out_planes.push_back(coefs_a.data());
                    }

                    if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands, out_planes, shared_cb_ptr)) {
                        throw std::runtime_error("failed to decode wavelet planes");
                    }

                    const uint8_t leaf_q = (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                    oxadel::wavelet::dequantize_subbands(coefs_y.data(), bands_y, leaf_q, false);
                    oxadel::wavelet::dequantize_subbands(coefs_cb.data(), bands_cb, leaf_q, true);
                    oxadel::wavelet::dequantize_subbands(coefs_cr.data(), bands_cr, leaf_q, true);

                    std::vector<int16_t> inv_y(static_cast<size_t>(leaf.w) * leaf.h);
                    std::vector<int16_t> inv_cb(static_cast<size_t>(cw_leaf) * ch_leaf);
                    std::vector<int16_t> inv_cr(static_cast<size_t>(cw_leaf) * ch_leaf);

                    oxadel::wavelet::inverse_2d(coefs_y.data(), leaf.w, leaf.h, false, inv_y.data(), lvl_y);
                    oxadel::wavelet::inverse_2d(coefs_cb.data(), cw_leaf, ch_leaf, false, inv_cb.data(), lvl_c);
                    oxadel::wavelet::inverse_2d(coefs_cr.data(), cw_leaf, ch_leaf, false, inv_cr.data(), lvl_c);

                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t dst_start = static_cast<size_t>(leaf.y + ly) * h.width + leaf.x;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            y_plane[dst_start + lx] = static_cast<uint8_t>(std::clamp<int16_t>(inv_y[ly * leaf.w + lx] + 128, 0, 255));
                        }
                    }

                    for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
                        const size_t dst_start = static_cast<size_t>(cy0 + lcy) * total_cw + cx0;
                        for (uint32_t lcx = 0; lcx < cw_leaf; ++lcx) {
                            cb_sub[dst_start + lcx] = static_cast<uint8_t>(std::clamp<int16_t>(inv_cb[lcy * cw_leaf + lcx] + 128, 0, 255));
                            cr_sub[dst_start + lcx] = static_cast<uint8_t>(std::clamp<int16_t>(inv_cr[lcy * cw_leaf + lcx] + 128, 0, 255));
                        }
                    }

                    if (h.channels == 4) {
                        std::vector<int16_t> inv_a(static_cast<size_t>(leaf.w) * leaf.h);
                        oxadel::wavelet::inverse_2d(coefs_a.data(), leaf.w, leaf.h, true, inv_a.data(), lvl_y);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(leaf.y + ly) * h.width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                alpha_plane[dst_start + lx] = static_cast<uint8_t>(std::clamp<int16_t>(inv_a[ly * leaf.w + lx], 0, 255));
                            }
                        }
                    }

                } else {
                    return; // Palette, predictive, and raw tiles are restored directly to destination pixels
                }
            };

            run_decode_parallel(decode_leaf_ycbcr);

            oxadel::color::ycbcr420_to_rgb(y_plane.data(), cb_sub.data(), cr_sub.data(),
                                           h.channels == 4 ? alpha_plane.data() : nullptr,
                                           h.width, h.height, h.channels, pixel_buf,
                                           static_cast<size_t>(h.width) * h.channels);

            // Restore exact palette, predictive, and raw tiles directly to destination pixels
            for (size_t i = 0; i < leaf_count; ++i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(leaf.y) * h.width * h.channels + static_cast<size_t>(leaf.x) * h.channels;
                const size_t stride = static_cast<size_t>(h.width) * h.channels;

                if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h, stride, h.channels)) {
                        throw std::runtime_error("failed to decode palette tile in YCbCr420");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT || leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h,
                                                        stride, h.channels, 1)) {
                        throw std::runtime_error("failed to decode predictive tile in YCbCr420");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in YCbCr420");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * stride, src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            }

        } else {
            // Grayscale
            for (size_t i = 0; i < info.leaves.size(); ++i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (h.flags & 1) != 0;
                    auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {bands};
                    std::vector<int32_t> coefs(static_cast<size_t>(leaf.w) * leaf.h);
                    std::vector<int32_t*> out_planes = {coefs.data()};

                    if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands, out_planes, shared_cb_ptr)) {
                        throw std::runtime_error("failed to decode grayscale wavelet planes");
                    }

                    if (!rev) {
                        const uint8_t leaf_q = (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                        oxadel::wavelet::dequantize_subbands(coefs.data(), bands, leaf_q, false);
                    }

                    std::vector<int16_t> inv(static_cast<size_t>(leaf.w) * leaf.h);
                    oxadel::wavelet::inverse_2d(coefs.data(), leaf.w, leaf.h, rev, inv.data(), lvl);

                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        uint8_t* dst_row = pixel_buf + static_cast<size_t>(leaf.y + ly) * h.width * h.channels + static_cast<size_t>(leaf.x) * h.channels;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            dst_row[lx * h.channels] = static_cast<uint8_t>(std::clamp<int16_t>(inv[ly * leaf.w + lx] + 128, 0, 255));
                        }
                    }
                } else if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    uint8_t* dst_tile = pixel_buf + static_cast<size_t>(leaf.y) * h.width * h.channels + static_cast<size_t>(leaf.x) * h.channels;
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h, h.width * h.channels, h.channels)) {
                        throw std::runtime_error("failed to decode palette tile in direct/grayscale");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT || leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    uint8_t* dst_tile = pixel_buf + static_cast<size_t>(leaf.y) * h.width * h.channels * bytes_per_sample + static_cast<size_t>(leaf.x) * h.channels * bytes_per_sample;
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w, leaf.h,
                                                        static_cast<size_t>(h.width) * h.channels * bytes_per_sample, h.channels, bytes_per_sample)) {
                        throw std::runtime_error("failed to decode predictive tile in direct/grayscale");
                    }
                } else {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels * bytes_per_sample;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in direct/grayscale");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        uint8_t* dst_row = pixel_buf + static_cast<size_t>(leaf.y + ly) * h.width * h.channels * bytes_per_sample + static_cast<size_t>(leaf.x) * h.channels * bytes_per_sample;
                        std::memcpy(dst_row, src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            }
        }

        // Boundary Deblocking Filter for actual quadtree leaf seams at lower quality (8-bit lossy)
        if (bytes_per_sample == 1 && (h.flags & 1) == 0 &&
            (opt.deblock != 0 || (h.flags & 2) != 0 || h.quality < 65)) {
            oxadel::core::apply_deblock_filter(pixel_buf, h.width, h.height, h.channels, info.leaves, h.quality);
        }

        out_image->pixels = pixel_buf_guard.release();
        out_image->pixel_bytes = pixel_bytes;
        out_image->width = h.width;
        out_image->height = h.height;
        out_image->channels = h.channels;
        out_image->bytes_per_sample = static_cast<uint8_t>(bytes_per_sample);
        out_image->bit_depth = h.depth;
        out_image->was_repaired = was_repaired ? 1 : 0;

        if (!info.metadata.empty()) {
            out_image->metadata_json = static_cast<char*>(std::malloc(info.metadata.size() + 1));
            if (out_image->metadata_json) {
                std::memcpy(out_image->metadata_json, info.metadata.data(), info.metadata.size());
                out_image->metadata_json[info.metadata.size()] = '\0';
                out_image->metadata_len = info.metadata.size();
            }
        }

    } catch (const std::exception& e) {
        set_status(&status, OXADEL_STATUS_CORRUPT_DATA, e.what());
    }

    return status;
}

// ============================================================================
// Backward Compatibility Shims for OXIF -> Oxadel
// ============================================================================

void oxif_encode_options_init(oxif_encode_options* options) {
    oxadel_encode_options_init(reinterpret_cast<oxadel_encode_options*>(options));
}

void oxif_decode_options_init(oxif_decode_options* options) {
    oxadel_decode_options_init(reinterpret_cast<oxadel_decode_options*>(options));
}

oxif_status oxif_encode(const oxif_image_view* image,
                        const oxif_encode_options* options,
                        uint8_t** out_data,
                        size_t* out_size) {
    return oxadel_encode(reinterpret_cast<const oxadel_image_view*>(image),
                         reinterpret_cast<const oxadel_encode_options*>(options),
                         out_data, out_size);
}

oxif_status oxif_decode(const uint8_t* data,
                        size_t size,
                        const oxif_decode_options* options,
                        oxif_decoded_image* out_image) {
    return oxadel_decode(data, size,
                         reinterpret_cast<const oxadel_decode_options*>(options),
                         reinterpret_cast<oxadel_decoded_image*>(out_image));
}

void oxif_free_buffer(uint8_t* buffer) {
    oxadel_free_buffer(buffer);
}

void oxif_free_image(oxif_decoded_image* image) {
    oxadel_free_image(reinterpret_cast<oxadel_decoded_image*>(image));
}

const char* oxif_version_string(void) {
    return oxadel_version_string();
}

uint32_t oxif_version_number(void) {
    return oxadel_version_number();
}

} // extern "C"
