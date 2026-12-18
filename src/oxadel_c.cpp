/*
 * Oxadel (The Citadel of Pixels) Public C ABI Implementation
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "oxadel.h"
#include "oxadel_anti_rot.hpp"
#include "oxadel_color.hpp"
#include "oxadel_core.hpp"
#include "oxadel_entropy.hpp"
#include "oxadel_palette.hpp"
#include "oxadel_predictive.hpp"
#include "oxadel_wavelet.hpp"

namespace {

struct CancelledError : std::exception {
    const char* what() const noexcept override { return "operation cancelled by caller"; }
};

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

// Progressive preview layer pruning:
// target_layer == 0 -> full quality (keep all detail levels >= 1)
// target_layer == 1 -> coarse preview (zero L1 & L2 detail bands, keep LL + L3..L5)
// target_layer >= 2 -> medium preview (zero L1 detail bands, keep LL + L2..L5)
void apply_target_layer_mask(int32_t* coefs, const std::vector<oxadel::wavelet::SubbandRect>& bands,
                             uint8_t target_layer) {
    if (!coefs || target_layer == 0) return;
    const uint8_t min_keep_level = (target_layer == 1) ? 3u : 2u;
    for (const auto& b : bands) {
        if (b.orientation == 0 || b.level >= min_keep_level) continue;
        for (uint32_t y = 0; y < b.h; ++y) {
            std::memset(coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x, 0,
                        static_cast<size_t>(b.w) * sizeof(int32_t));
        }
    }
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static constexpr float kHdrWaveletScale = 4.0f / 256.0f;
static constexpr float kHdrWaveletInvScale = 256.0f / 4.0f;

}  // namespace

extern "C" {

void oxadel_encode_options_init(oxadel_encode_options* options) {
    if (!options) return;
    std::memset(options, 0, sizeof(*options));
    options->struct_size = sizeof(*options);
    options->quality = 80;
    options->lossless = 0;
    options->color_space = OXADEL_COLOR_AUTO;
    options->tile_codec = OXADEL_CODEC_AUTO;
    options->max_tile = 0;  // 0 = auto (256 for <8MP, 512 for >=8MP)
    options->min_tile = 0;  // 0 = automatic content-adaptive (photo: max_tile, graphics: 64)
    options->threads = 0;   // 0 = automatic multi-core concurrency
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
    options->max_output_bytes = 1ULL << 32;  // 4 GB safety guard
}

const char* oxadel_version_string(void) { return "Oxadel 1.0.0 (The Citadel of Pixels)"; }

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

oxadel_status oxadel_encode(const oxadel_image_view* image, const oxadel_encode_options* options,
                            uint8_t** out_data, size_t* out_size) {
    oxadel_status status{OXADEL_STATUS_OK, ""};

    if (!image || !image->data || !image->width || !image->height || !image->channels ||
        image->channels > 4 || (image->bytes_per_sample != 1 && image->bytes_per_sample != 2) ||
        !out_data || !out_size) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                   "invalid image view or output pointers");
        return status;
    }

    const uint64_t min_stride =
        static_cast<uint64_t>(image->width) * image->channels * image->bytes_per_sample;
    if (image->row_stride < min_stride) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                   "image row_stride smaller than width * channels * bytes_per_sample");
        return status;
    }

    oxadel_encode_options opt;
    if (options) {
        if (options->struct_size != 0 && options->struct_size != sizeof(*options)) {
            set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                       "encode options struct_size mismatch");
            return status;
        }
        opt = *options;
    } else {
        oxadel_encode_options_init(&opt);
    }

    if (opt.max_tile == 0) {
        const uint64_t total_px = static_cast<uint64_t>(image->width) * image->height;
        opt.max_tile = (total_px >= 8000000ULL) ? 512 : 256;
    }

    if (opt.max_tile < 16 || opt.max_tile > 4096 || opt.quality < 1 || opt.quality > 100) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "options out of valid bounds");
        return status;
    }

    if (image->bytes_per_sample != 1 && opt.tile_codec == OXADEL_CODEC_PALETTE) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                   "palette codec only supports 8-bit depth");
        return status;
    }
    if (image->bytes_per_sample != 1 && opt.lossless && opt.tile_codec == OXADEL_CODEC_WAVELET) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                   "16-bit lossless uses predictive/raw codecs");
        return status;
    }

    // Native in-C target_bytes bisection rate control
    if (opt.target_bytes > 0 && !opt.lossless) {
        uint8_t low = 1, high = 99;
        std::vector<uint8_t> best_result;
        std::vector<uint8_t> last_result;
        oxadel_encode_options test_opt = opt;
        test_opt.target_bytes = 0;  // Prevent recursion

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
                    low = mid + 1;  // Try higher quality
                } else {
                    high = mid - 1;  // Exceeded budget, reduce quality
                }
                oxadel_free_buffer(cand_data);
            } else {
                if (cand_data) oxadel_free_buffer(cand_data);
                break;
            }
        }

        const auto& chosen = !best_result.empty() ? best_result : last_result;
        if (chosen.empty()) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                       "failed to meet target bitrate budget");
            return status;
        }

        *out_data = static_cast<uint8_t*>(std::malloc(chosen.size()));
        if (!*out_data) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                       "allocation failed for target_bytes output");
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
                    const int32_t r0 = row[x * channels + 0], g0 = row[x * channels + 1],
                                  b0 = row[x * channels + 2];
                    const int32_t r1 = row[(x + 1) * channels + 0],
                                  g1 = row[(x + 1) * channels + 1],
                                  b1 = row[(x + 1) * channels + 2];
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
            } else if (image->bytes_per_sample == 2) {
                color_space = opt.lossless ? OXADEL_COLOR_YCOCG_R : OXADEL_COLOR_YCBCR_444;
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
        if (image->bytes_per_sample == 2 && !opt.lossless && channels >= 3) {
            color_space = OXADEL_COLOR_YCBCR_444;
        }
        if (color_space == OXADEL_COLOR_XYB &&
            (opt.lossless || channels < 3 || image->bytes_per_sample != 1)) {
            color_space = (channels < 3) ? OXADEL_COLOR_GRAY : OXADEL_COLOR_YCOCG_R;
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
        auto tile_looks_graphic = [](const uint8_t* src, uint32_t w, uint32_t h, size_t stride,
                                     uint8_t channels) -> bool {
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

        // 1. Color Transformation (8-bit full-image planes; XYB & 16-bit convert per-leaf)
        std::vector<float> y_plane_f32, co_plane_f32, cg_plane_f32;
        std::vector<int16_t> y_plane_i16, co_plane, cg_plane;
        std::vector<uint8_t> alpha_plane;

        if (image->bytes_per_sample == 1) {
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
                        co_plane[idx] = static_cast<int16_t>(row[x * channels + 1]) - 128;
                        cg_plane[idx] = static_cast<int16_t>(row[x * channels + 2]) - 128;
                        if (channels == 4) alpha_plane[idx] = row[x * channels + 3];
                    }
                }
            } else if (color_space == OXADEL_COLOR_YCBCR_444 && (channels == 3 || channels == 4)) {
                const size_t total_pixels = static_cast<size_t>(width) * height;
                y_plane_f32.resize(total_pixels);
                co_plane_f32.resize(total_pixels);
                cg_plane_f32.resize(total_pixels);
                if (channels == 4) alpha_plane.resize(total_pixels);

                for (uint32_t y = 0; y < height; ++y) {
                    const uint8_t* row = image->data + static_cast<size_t>(y) * image->row_stride;
                    for (uint32_t x = 0; x < width; ++x) {
                        const size_t idx = static_cast<size_t>(y) * width + x;
                        const float rf = static_cast<float>(row[x * channels + 0]);
                        const float gf = static_cast<float>(row[x * channels + 1]);
                        const float bf = static_cast<float>(row[x * channels + 2]);
                        y_plane_f32[idx] =
                            0.299000f * rf + 0.587000f * gf + 0.114000f * bf - 128.0f;
                        co_plane_f32[idx] = -0.168736f * rf - 0.331264f * gf + 0.500000f * bf;
                        cg_plane_f32[idx] = 0.500000f * rf - 0.418688f * gf - 0.081312f * bf;
                        if (channels == 4) alpha_plane[idx] = row[x * channels + 3];
                    }
                }
            } else if (color_space == OXADEL_COLOR_YCBCR_420 && (channels == 3 || channels == 4)) {
                const size_t total_pixels = static_cast<size_t>(width) * height;
                const uint32_t cw = (width + 1) / 2;
                const uint32_t ch = (height + 1) / 2;
                y_plane_f32.resize(total_pixels);
                co_plane_f32.resize(static_cast<size_t>(cw) * ch);
                cg_plane_f32.resize(static_cast<size_t>(cw) * ch);
                if (channels == 4) alpha_plane.resize(total_pixels);

                oxadel::color::rgb_to_ycbcr420_f32(image->data, width, height, image->row_stride,
                                                   channels, y_plane_f32.data(),
                                                   co_plane_f32.data(), cg_plane_f32.data(),
                                                   channels == 4 ? alpha_plane.data() : nullptr);
            }
        }

        auto check_cancel = [&]() {
            if (opt.is_cancelled && opt.is_cancelled(opt.operation_context)) {
                throw CancelledError();
            }
        };
        std::mutex prog_mtx;
        auto report_progress = [&](const char* stage, uint64_t completed, uint64_t total) {
            if (opt.on_progress) {
                std::lock_guard<std::mutex> lk(prog_mtx);
                opt.on_progress(opt.operation_context, stage, completed, total);
            }
        };
        check_cancel();

        // 2. Build adaptive content-aware quadtree
        std::vector<oxadel::core::QuadNode> leaves;
        std::vector<uint8_t> tree;
        const uint16_t default_min =
            (sharp_chroma_pct > 1.0) ? std::min<uint16_t>(opt.max_tile, 64) : opt.max_tile;
        const uint16_t min_t =
            (opt.min_tile > 0) ? std::min<uint16_t>(opt.min_tile, opt.max_tile) : default_min;
        if (image->bytes_per_sample == 1 && image->data) {
            oxadel::core::build_quadtree_adaptive(
                leaves, tree, 0, 0, width, height, opt.max_tile, min_t, image->data,
                static_cast<uint32_t>(image->row_stride), channels);
        } else {
            oxadel::core::build_quadtree(leaves, tree, 0, 0, width, height, opt.max_tile);
        }

        const uint32_t leaf_count = static_cast<uint32_t>(leaves.size());

        // Multi-threaded leaf worker setup
        const uint32_t concurrency = std::thread::hardware_concurrency();
        const uint32_t num_threads = (opt.threads > 0) ? opt.threads : std::max(1u, concurrency);

        auto run_parallel_leaves = [&](const char* stage, auto fn) {
            std::atomic<bool> stop_flag{false};
            std::atomic<uint64_t> done_count{0};
            auto run_one = [&](uint32_t i) {
                if (stop_flag.load(std::memory_order_relaxed)) return;
                if (opt.is_cancelled && opt.is_cancelled(opt.operation_context)) {
                    stop_flag.store(true, std::memory_order_relaxed);
                    throw CancelledError();
                }
                fn(i);
                const uint64_t d = done_count.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opt.on_progress && (d == leaf_count || (d & 7u) == 0u)) {
                    report_progress(stage, d, leaf_count);
                }
            };
            if (num_threads <= 1 || leaf_count <= 1) {
                for (uint32_t i = 0; i < leaf_count; ++i) run_one(i);
            } else {
                const uint32_t actual_threads = std::min(num_threads, leaf_count);
                std::vector<std::thread> workers;
                workers.reserve(actual_threads);
                std::exception_ptr first_exc = nullptr;
                std::mutex exc_mtx;
                for (uint32_t t = 0; t < actual_threads; ++t) {
                    const uint32_t start_i = (leaf_count * t) / actual_threads;
                    const uint32_t end_i = (leaf_count * (t + 1)) / actual_threads;
                    workers.emplace_back([&, start_i, end_i]() {
                        try {
                            for (uint32_t i = start_i; i < end_i; ++i) run_one(i);
                        } catch (...) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers)
                    if (w.joinable()) w.join();
                if (first_exc) std::rethrow_exception(first_exc);
            }
        };

        // 3. Two-Phase Leaf Encoding with Image-Wide 20-Context Shared Codebook
        struct LeafIntermediate {
            uint8_t codec = OXADEL_CODEC_WAVELET;
            uint8_t flags = 0;
            uint8_t num_wavelet_channels = 0;
            bool has_cfl = false;
            int8_t cfl_alpha[2] = {0, 0};
            std::vector<oxadel::entropy::Token> tokens;
            uint32_t counts[oxadel::entropy::kNumContexts][oxadel::entropy::kAlphabetSize] = {{0}};
            std::vector<uint8_t> fallback_bytes;
            uint8_t alt_codec = 0;
            std::vector<uint8_t> alt_bytes;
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
                if (oxadel::palette::is_solid_tile(leaf_src, leaf.w, leaf.h, image->row_stride,
                                                   channels, solid_color)) {
                    ld.codec = OXADEL_CODEC_PALETTE;
                    ld.flags = 0;
                    ld.fallback_bytes.resize(2 + channels);
                    ld.fallback_bytes[0] = 1;
                    ld.fallback_bytes[1] = 0;
                    std::memcpy(ld.fallback_bytes.data() + 2, solid_color, channels);
                    ld.tokens.clear();
                    return;
                }
            }

            // 2. Candidate Encoding: Palette
            std::vector<uint8_t> pal_payload;
            bool pal_ok = false;
            double pal_sse = 0.0;
            const bool tile_graphic =
                (image->bytes_per_sample != 1) ||
                tile_looks_graphic(image->data + static_cast<size_t>(leaf.y) * image->row_stride +
                                       static_cast<size_t>(leaf.x) * channels,
                                   leaf.w, leaf.h, image->row_stride, channels);
            const bool want_palette = (tile_codec == OXADEL_CODEC_PALETTE) ||
                                      ((tile_codec == OXADEL_CODEC_AUTO) && tile_graphic);
            if (want_palette && image->bytes_per_sample == 1) {
                const uint8_t* leaf_src = image->data +
                                          static_cast<size_t>(leaf.y) * image->row_stride +
                                          static_cast<size_t>(leaf.x) * channels;
                if (oxadel::palette::encode_palette_tile(
                        leaf_src, leaf.w, leaf.h, image->row_stride, channels, pal_payload, 0,
                        opt.lossless ? 100 : opt.quality, &pal_sse)) {
                    pal_ok = true;
                    if (tile_codec == OXADEL_CODEC_PALETTE) {
                        ld.codec = OXADEL_CODEC_PALETTE;
                        ld.flags = 0;
                        ld.fallback_bytes = std::move(pal_payload);
                        ld.tokens.clear();
                        return;
                    }
                }
            }

            // 3. Candidate Encoding: Predictive (Paeth Range Coder)
            std::vector<uint8_t> pred_payload;
            bool pred_ok = false;
            const uint8_t bps = image->bytes_per_sample;
            const bool hdr_lossy_wavelet =
                (bps == 2 && !opt.lossless &&
                 (tile_codec == OXADEL_CODEC_AUTO || tile_codec == OXADEL_CODEC_WAVELET));
            const bool want_pred = (tile_codec == OXADEL_CODEC_PREDICTIVE) ||
                                   (tile_codec == OXADEL_CODEC_INTRA_DCT) ||
                                   (bps == 2 && opt.lossless != 0) ||
                                   (bps == 1 && (tile_codec == OXADEL_CODEC_AUTO) && tile_graphic);
            if (want_pred) {
                const uint8_t* leaf_src = image->data +
                                          static_cast<size_t>(leaf.y) * image->row_stride +
                                          static_cast<size_t>(leaf.x) * channels * bps;
                const size_t raw_px_bytes = static_cast<size_t>(leaf.w) * leaf.h * channels * bps;
                if (oxadel::predictive::encode_tile(leaf_src, leaf.w, leaf.h, image->row_stride,
                                                    channels, bps, pred_payload, raw_px_bytes)) {
                    pred_ok = true;
                    if (tile_codec == OXADEL_CODEC_PREDICTIVE ||
                        tile_codec == OXADEL_CODEC_INTRA_DCT || (bps == 2 && opt.lossless != 0)) {
                        ld.codec = OXADEL_CODEC_PREDICTIVE;
                        ld.flags = 0;
                        ld.fallback_bytes = std::move(pred_payload);
                        ld.tokens.clear();
                        return;
                    }
                }
            }

            if (hdr_lossy_wavelet) {
                // 16-bit HDR lossy float CDF 9/7 wavelet (4x precision scale)
                ld.codec = OXADEL_CODEC_WAVELET;
                ld.flags = opt.quality;
                ld.tokens.clear();
                std::memset(ld.counts, 0, sizeof(ld.counts));
                uint64_t extra_bits = 0;
                const size_t tile_px = static_cast<size_t>(leaf.w) * leaf.h;
                const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                if (channels >= 3) {
                    std::vector<float> tile_y(tile_px), tile_cb(tile_px), tile_cr(tile_px), tile_a;
                    if (channels == 4) tile_a.resize(tile_px);
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const uint8_t* row = image->data +
                                             static_cast<size_t>(leaf.y + ly) * image->row_stride +
                                             static_cast<size_t>(leaf.x) * channels * 2u;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            const size_t idx = static_cast<size_t>(ly) * leaf.w + lx;
                            const uint8_t* px = row + static_cast<size_t>(lx) * channels * 2u;
                            const float rf =
                                static_cast<float>(read_u16_le(px + 0)) * kHdrWaveletScale;
                            const float gf =
                                static_cast<float>(read_u16_le(px + 2)) * kHdrWaveletScale;
                            const float bf =
                                static_cast<float>(read_u16_le(px + 4)) * kHdrWaveletScale;
                            tile_y[idx] = 0.299000f * rf + 0.587000f * gf + 0.114000f * bf - 512.0f;
                            tile_cb[idx] = -0.168736f * rf - 0.331264f * gf + 0.500000f * bf;
                            tile_cr[idx] = 0.500000f * rf - 0.418688f * gf - 0.081312f * bf;
                            if (channels == 4) {
                                tile_a[idx] =
                                    static_cast<float>(read_u16_le(px + 6)) * kHdrWaveletScale -
                                    512.0f;
                            }
                        }
                    }
                    auto cy = oxadel::wavelet::forward_2d_f32(tile_y.data(), leaf.w, leaf.h, lvl);
                    auto ccb = oxadel::wavelet::forward_2d_f32(tile_cb.data(), leaf.w, leaf.h, lvl);
                    auto ccr = oxadel::wavelet::forward_2d_f32(tile_cr.data(), leaf.w, leaf.h, lvl);
                    std::vector<int32_t> qy(tile_px), qcb(tile_px), qcr(tile_px);
                    std::vector<float> y_deq(tile_px, 0.0f);
                    (void)oxadel::wavelet::quantize_subbands_f32(
                        cy.data(), qy.data(), bands, opt.quality, false, false, y_deq.data());
                    const int8_t acb = oxadel::wavelet::compute_wavelet_cfl_alpha(
                        y_deq.data(), bands, ccb.data(), bands);
                    const int8_t acr = oxadel::wavelet::compute_wavelet_cfl_alpha(
                        y_deq.data(), bands, ccr.data(), bands);
                    oxadel::wavelet::apply_wavelet_cfl_forward(y_deq.data(), bands, ccb.data(),
                                                               bands, acb);
                    oxadel::wavelet::apply_wavelet_cfl_forward(y_deq.data(), bands, ccr.data(),
                                                               bands, acr);
                    (void)oxadel::wavelet::quantize_subbands_f32(ccb.data(), qcb.data(), bands,
                                                                 opt.quality, true, false);
                    (void)oxadel::wavelet::quantize_subbands_f32(ccr.data(), qcr.data(), bands,
                                                                 opt.quality, true, false);
                    oxadel::entropy::tokenize_channel_subbands(qy.data(), bands, 0, ld.tokens,
                                                               ld.counts, extra_bits);
                    oxadel::entropy::tokenize_channel_subbands(qcb.data(), bands, 1, ld.tokens,
                                                               ld.counts, extra_bits);
                    oxadel::entropy::tokenize_channel_subbands(qcr.data(), bands, 2, ld.tokens,
                                                               ld.counts, extra_bits);
                    ld.has_cfl = true;
                    ld.cfl_alpha[0] = acb;
                    ld.cfl_alpha[1] = acr;
                    ld.num_wavelet_channels = 3;
                    if (channels == 4) {
                        auto ca =
                            oxadel::wavelet::forward_2d_f32(tile_a.data(), leaf.w, leaf.h, lvl);
                        std::vector<int32_t> qa(tile_px);
                        (void)oxadel::wavelet::quantize_subbands_f32(ca.data(), qa.data(), bands,
                                                                     opt.quality, false, false);
                        oxadel::entropy::tokenize_channel_subbands(qa.data(), bands, 3, ld.tokens,
                                                                   ld.counts, extra_bits);
                        ld.num_wavelet_channels = 4;
                    }
                } else {
                    std::vector<float> tile_g(tile_px), tile_a;
                    if (channels == 2) tile_a.resize(tile_px);
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const uint8_t* row = image->data +
                                             static_cast<size_t>(leaf.y + ly) * image->row_stride +
                                             static_cast<size_t>(leaf.x) * channels * 2u;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            const size_t idx = static_cast<size_t>(ly) * leaf.w + lx;
                            const uint8_t* px = row + static_cast<size_t>(lx) * channels * 2u;
                            tile_g[idx] =
                                static_cast<float>(read_u16_le(px + 0)) * kHdrWaveletScale - 512.0f;
                            if (channels == 2) {
                                tile_a[idx] =
                                    static_cast<float>(read_u16_le(px + 2)) * kHdrWaveletScale -
                                    512.0f;
                            }
                        }
                    }
                    auto cg = oxadel::wavelet::forward_2d_f32(tile_g.data(), leaf.w, leaf.h, lvl);
                    std::vector<int32_t> qg(tile_px);
                    (void)oxadel::wavelet::quantize_subbands_f32(cg.data(), qg.data(), bands,
                                                                 opt.quality, false, false);
                    oxadel::entropy::tokenize_channel_subbands(qg.data(), bands, 0, ld.tokens,
                                                               ld.counts, extra_bits);
                    ld.has_cfl = false;
                    ld.num_wavelet_channels = 1;
                    if (channels == 2) {
                        auto ca =
                            oxadel::wavelet::forward_2d_f32(tile_a.data(), leaf.w, leaf.h, lvl);
                        std::vector<int32_t> qa(tile_px);
                        (void)oxadel::wavelet::quantize_subbands_f32(ca.data(), qa.data(), bands,
                                                                     opt.quality, false, false);
                        oxadel::entropy::tokenize_channel_subbands(qa.data(), bands, 1, ld.tokens,
                                                                   ld.counts, extra_bits);
                        ld.num_wavelet_channels = 2;
                    }
                }
                return;
            }

            if (bps == 1 &&
                (tile_codec == OXADEL_CODEC_AUTO || tile_codec == OXADEL_CODEC_WAVELET ||
                 tile_codec == OXADEL_CODEC_PALETTE)) {
                ld.codec = OXADEL_CODEC_WAVELET;

                const double t_q = (100.0 - static_cast<double>(opt.quality)) / 100.0;
                const double base_step = 1.35 + 56.0 * std::pow(t_q, 1.85);
                const double lambda_rgb = 0.85 * base_step * base_step * 3.0;

                if (color_space == OXADEL_COLOR_YCBCR_420 && (channels == 3 || channels == 4)) {
                    const uint32_t cx0 = (leaf.x + 1u) / 2u;
                    const uint32_t cy0 = (leaf.y + 1u) / 2u;
                    const uint32_t cw_leaf = (leaf.x + leaf.w + 1u) / 2u - cx0;
                    const uint32_t ch_leaf = (leaf.y + leaf.h + 1u) / 2u - cy0;
                    const uint32_t total_cw = (width + 1u) / 2u;
                    const size_t y_px = static_cast<size_t>(leaf.w) * leaf.h;
                    const size_t c_px = static_cast<size_t>(cw_leaf) * ch_leaf;

                    std::vector<float> tile_y(y_px);
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                        std::memcpy(tile_y.data() + static_cast<size_t>(ly) * leaf.w,
                                    y_plane_f32.data() + s_off,
                                    static_cast<size_t>(leaf.w) * sizeof(float));
                    }

                    std::vector<float> tile_cb(c_px), tile_cr(c_px);
                    for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
                        const size_t s_off = static_cast<size_t>(cy0 + lcy) * total_cw + cx0;
                        std::memcpy(tile_cb.data() + static_cast<size_t>(lcy) * cw_leaf,
                                    co_plane_f32.data() + s_off,
                                    static_cast<size_t>(cw_leaf) * sizeof(float));
                        std::memcpy(tile_cr.data() + static_cast<size_t>(lcy) * cw_leaf,
                                    cg_plane_f32.data() + s_off,
                                    static_cast<size_t>(cw_leaf) * sizeof(float));
                    }

                    const unsigned lvl_y = calculate_levels(leaf.w, leaf.h, 5);
                    const unsigned lvl_c = calculate_levels(cw_leaf, ch_leaf, 4);

                    auto coefs_y_f =
                        oxadel::wavelet::forward_2d_f32(tile_y.data(), leaf.w, leaf.h, lvl_y);
                    auto coefs_cb_f =
                        oxadel::wavelet::forward_2d_f32(tile_cb.data(), cw_leaf, ch_leaf, lvl_c);
                    auto coefs_cr_f =
                        oxadel::wavelet::forward_2d_f32(tile_cr.data(), cw_leaf, ch_leaf, lvl_c);

                    auto bands_y = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                    auto bands_cb =
                        oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);
                    auto bands_cr =
                        oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);

                    std::vector<int32_t> q_y(y_px), q_cb(c_px), q_cr(c_px);
                    std::vector<float> y_deq(y_px, 0.0f);
                    const double sse_y = oxadel::wavelet::quantize_subbands_f32(
                        coefs_y_f.data(), q_y.data(), bands_y, opt.quality, false, false,
                        y_deq.data());

                    // Wavelet-domain Chroma-from-Luma (CfL) using dequantized Y
                    const int8_t alpha_cb = oxadel::wavelet::compute_wavelet_cfl_alpha(
                        y_deq.data(), bands_y, coefs_cb_f.data(), bands_cb);
                    const int8_t alpha_cr = oxadel::wavelet::compute_wavelet_cfl_alpha(
                        y_deq.data(), bands_y, coefs_cr_f.data(), bands_cr);

                    oxadel::wavelet::apply_wavelet_cfl_forward(
                        y_deq.data(), bands_y, coefs_cb_f.data(), bands_cb, alpha_cb);
                    oxadel::wavelet::apply_wavelet_cfl_forward(
                        y_deq.data(), bands_y, coefs_cr_f.data(), bands_cr, alpha_cr);

                    const double sse_cb = oxadel::wavelet::quantize_subbands_f32(
                        coefs_cb_f.data(), q_cb.data(), bands_cb, opt.quality, true, true);
                    const double sse_cr = oxadel::wavelet::quantize_subbands_f32(
                        coefs_cr_f.data(), q_cr.data(), bands_cr, opt.quality, true, true);

                    uint64_t extra_bits = 0;
                    ld.tokens.clear();
                    std::memset(ld.counts, 0, sizeof(ld.counts));
                    oxadel::entropy::tokenize_channel_subbands(q_y.data(), bands_y, 0, ld.tokens,
                                                               ld.counts, extra_bits);
                    oxadel::entropy::tokenize_channel_subbands(q_cb.data(), bands_cb, 1, ld.tokens,
                                                               ld.counts, extra_bits);
                    oxadel::entropy::tokenize_channel_subbands(q_cr.data(), bands_cr, 2, ld.tokens,
                                                               ld.counts, extra_bits);
                    uint8_t num_wv_ch = 3;
                    if (channels == 4) {
                        std::vector<int16_t> tile_a(y_px);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                tile_a[static_cast<size_t>(ly) * leaf.w + lx] =
                                    static_cast<int16_t>(alpha_plane[s_off + lx]);
                            }
                        }
                        auto coefs_a =
                            oxadel::wavelet::forward_2d(tile_a.data(), leaf.w, leaf.h, true, lvl_y);
                        auto bands_a =
                            oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                        oxadel::entropy::tokenize_channel_subbands(
                            coefs_a.data(), bands_a, 3, ld.tokens, ld.counts, extra_bits);
                        num_wv_ch = 4;
                    }

                    if (pal_ok || pred_ok) {
                        const double cb_amort =
                            oxadel::entropy::estimate_codebook_bytes(ld.counts) /
                            static_cast<double>(std::max<uint32_t>(1u, leaf_count));
                        const double est_wv_bytes =
                            oxadel::entropy::estimate_entropy_bytes(ld.counts, extra_bits) + 2.0 +
                            cb_amort;
                        const double sse_wv_rgb = 3.0 * sse_y + 13.0 * sse_cb + 9.9 * sse_cr;
                        double best_cost = sse_wv_rgb + lambda_rgb * (est_wv_bytes * 8.0);

                        if (pal_ok && (pal_sse == 0.0 ||
                                       static_cast<double>(pal_payload.size()) < est_wv_bytes)) {
                            const double cost_pal =
                                pal_sse + lambda_rgb * (pal_payload.size() * 8.0);
                            if (cost_pal < best_cost) {
                                best_cost = cost_pal;
                                ld.codec = OXADEL_CODEC_PALETTE;
                                ld.flags = 0;
                                ld.fallback_bytes = std::move(pal_payload);
                                ld.tokens.clear();
                            }
                        }
                        if (pred_ok && static_cast<double>(pred_payload.size()) < est_wv_bytes) {
                            const double cost_pred = lambda_rgb * (pred_payload.size() * 8.0);
                            if (cost_pred < best_cost) {
                                best_cost = cost_pred;
                                ld.codec = OXADEL_CODEC_PREDICTIVE;
                                ld.flags = 0;
                                ld.fallback_bytes = std::move(pred_payload);
                                ld.tokens.clear();
                            }
                        }
                        if (ld.codec == OXADEL_CODEC_PALETTE ||
                            ld.codec == OXADEL_CODEC_PREDICTIVE) {
                            std::memset(ld.counts, 0, sizeof(ld.counts));
                            return;
                        }
                    }

                    ld.codec = OXADEL_CODEC_WAVELET;
                    ld.flags = opt.quality;
                    ld.has_cfl = true;
                    ld.cfl_alpha[0] = alpha_cb;
                    ld.cfl_alpha[1] = alpha_cr;
                    ld.num_wavelet_channels = num_wv_ch;

                } else if ((color_space == OXADEL_COLOR_YCOCG_R ||
                            color_space == OXADEL_COLOR_RGB ||
                            color_space == OXADEL_COLOR_YCBCR_444 ||
                            color_space == OXADEL_COLOR_XYB) &&
                           (channels == 3 || channels == 4)) {
                    const size_t tile_px = static_cast<size_t>(leaf.w) * leaf.h;
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (opt.lossless != 0);

                    auto bands_y = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_co = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_cg = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    uint64_t extra_bits = 0;
                    ld.tokens.clear();
                    std::memset(ld.counts, 0, sizeof(ld.counts));

                    if (!rev) {
                        std::vector<float> tile_y(tile_px), tile_co(tile_px), tile_cg(tile_px);
                        std::vector<uint8_t> tile_a_u8;
                        if (color_space == OXADEL_COLOR_XYB) {
                            if (channels == 4) tile_a_u8.resize(tile_px);
                            const uint8_t* leaf_src =
                                image->data + static_cast<size_t>(leaf.y) * image->row_stride +
                                static_cast<size_t>(leaf.x) * channels;
                            oxadel::color::rgb_to_xyb_f32(
                                leaf_src, leaf.w, leaf.h, image->row_stride, channels,
                                tile_y.data(), tile_co.data(), tile_cg.data(),
                                channels == 4 ? tile_a_u8.data() : nullptr);
                        } else if (color_space == OXADEL_COLOR_YCBCR_444) {
                            for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                                const size_t s_off =
                                    static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                                const size_t d_off = static_cast<size_t>(ly) * leaf.w;
                                std::memcpy(tile_y.data() + d_off, y_plane_f32.data() + s_off,
                                            static_cast<size_t>(leaf.w) * sizeof(float));
                                std::memcpy(tile_co.data() + d_off, co_plane_f32.data() + s_off,
                                            static_cast<size_t>(leaf.w) * sizeof(float));
                                std::memcpy(tile_cg.data() + d_off, cg_plane_f32.data() + s_off,
                                            static_cast<size_t>(leaf.w) * sizeof(float));
                            }
                        } else {
                            for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                                const size_t s_off =
                                    static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                                for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                    const size_t idx = static_cast<size_t>(ly) * leaf.w + lx;
                                    tile_y[idx] = static_cast<float>(y_plane_i16[s_off + lx]);
                                    tile_co[idx] = static_cast<float>(co_plane[s_off + lx]);
                                    tile_cg[idx] = static_cast<float>(cg_plane[s_off + lx]);
                                }
                            }
                        }

                        auto coefs_y_f =
                            oxadel::wavelet::forward_2d_f32(tile_y.data(), leaf.w, leaf.h, lvl);
                        auto coefs_co_f =
                            oxadel::wavelet::forward_2d_f32(tile_co.data(), leaf.w, leaf.h, lvl);
                        auto coefs_cg_f =
                            oxadel::wavelet::forward_2d_f32(tile_cg.data(), leaf.w, leaf.h, lvl);

                        std::vector<int32_t> q_y(tile_px), q_co(tile_px), q_cg(tile_px);
                        std::vector<float> y_deq(tile_px, 0.0f);
                        const double sse_y = oxadel::wavelet::quantize_subbands_f32(
                            coefs_y_f.data(), q_y.data(), bands_y, opt.quality, false, false,
                            y_deq.data());

                        const int8_t alpha_co = oxadel::wavelet::compute_wavelet_cfl_alpha(
                            y_deq.data(), bands_y, coefs_co_f.data(), bands_co);
                        const int8_t alpha_cg = oxadel::wavelet::compute_wavelet_cfl_alpha(
                            y_deq.data(), bands_y, coefs_cg_f.data(), bands_cg);

                        oxadel::wavelet::apply_wavelet_cfl_forward(
                            y_deq.data(), bands_y, coefs_co_f.data(), bands_co, alpha_co);
                        oxadel::wavelet::apply_wavelet_cfl_forward(
                            y_deq.data(), bands_y, coefs_cg_f.data(), bands_cg, alpha_cg);

                        const bool is_rgb = (color_space == OXADEL_COLOR_RGB);
                        const double sse_co = oxadel::wavelet::quantize_subbands_f32(
                            coefs_co_f.data(), q_co.data(), bands_co, opt.quality, !is_rgb, false);
                        const double sse_cg = oxadel::wavelet::quantize_subbands_f32(
                            coefs_cg_f.data(), q_cg.data(), bands_cg, opt.quality, !is_rgb, false);

                        oxadel::entropy::tokenize_channel_subbands(
                            q_y.data(), bands_y, 0, ld.tokens, ld.counts, extra_bits);
                        oxadel::entropy::tokenize_channel_subbands(
                            q_co.data(), bands_co, 1, ld.tokens, ld.counts, extra_bits);
                        oxadel::entropy::tokenize_channel_subbands(
                            q_cg.data(), bands_cg, 2, ld.tokens, ld.counts, extra_bits);
                        uint8_t num_wv_ch = 3;
                        if (channels == 4) {
                            std::vector<int16_t> tile_a(tile_px);
                            if (color_space == OXADEL_COLOR_XYB) {
                                for (size_t k = 0; k < tile_px; ++k)
                                    tile_a[k] = static_cast<int16_t>(tile_a_u8[k]);
                            } else {
                                for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                                    const size_t s_off =
                                        static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                                    for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                        tile_a[static_cast<size_t>(ly) * leaf.w + lx] =
                                            alpha_plane[s_off + lx];
                                    }
                                }
                            }
                            auto coefs_a = oxadel::wavelet::forward_2d(tile_a.data(), leaf.w,
                                                                       leaf.h, true, lvl);
                            auto bands_a =
                                oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                            oxadel::entropy::tokenize_channel_subbands(
                                coefs_a.data(), bands_a, 3, ld.tokens, ld.counts, extra_bits);
                            num_wv_ch = 4;
                        }

                        if (pal_ok || pred_ok) {
                            const double cb_amort =
                                oxadel::entropy::estimate_codebook_bytes(ld.counts) /
                                static_cast<double>(std::max<uint32_t>(1u, leaf_count));
                            const double est_wv_bytes =
                                oxadel::entropy::estimate_entropy_bytes(ld.counts, extra_bits) +
                                2.0 + cb_amort;
                            const double sse_wv_rgb = is_rgb
                                                          ? (sse_y + sse_co + sse_cg)
                                                          : (3.0 * sse_y + 1.5 * (sse_co + sse_cg));
                            double best_cost = sse_wv_rgb + lambda_rgb * (est_wv_bytes * 8.0);

                            if (pred_ok &&
                                static_cast<double>(pred_payload.size()) < est_wv_bytes) {
                                const double cost_pred = lambda_rgb * (pred_payload.size() * 8.0);
                                if (cost_pred < best_cost) {
                                    best_cost = cost_pred;
                                    ld.codec = OXADEL_CODEC_PREDICTIVE;
                                    ld.flags = 0;
                                    ld.fallback_bytes = std::move(pred_payload);
                                    ld.tokens.clear();
                                }
                            }
                            if (pal_ok &&
                                (pal_sse == 0.0 ||
                                 static_cast<double>(pal_payload.size()) < est_wv_bytes)) {
                                const double cost_pal =
                                    pal_sse + lambda_rgb * (pal_payload.size() * 8.0);
                                if (cost_pal < best_cost) {
                                    best_cost = cost_pal;
                                    ld.codec = OXADEL_CODEC_PALETTE;
                                    ld.flags = 0;
                                    ld.fallback_bytes = std::move(pal_payload);
                                    ld.tokens.clear();
                                }
                            }
                            if (ld.codec == OXADEL_CODEC_PREDICTIVE ||
                                ld.codec == OXADEL_CODEC_PALETTE) {
                                std::memset(ld.counts, 0, sizeof(ld.counts));
                                return;
                            }
                        }

                        ld.codec = OXADEL_CODEC_WAVELET;
                        ld.flags = opt.quality;
                        ld.has_cfl = true;
                        ld.cfl_alpha[0] = alpha_co;
                        ld.cfl_alpha[1] = alpha_cg;
                        ld.num_wavelet_channels = num_wv_ch;
                    } else {
                        std::vector<int16_t> tile_y(tile_px), tile_co(tile_px), tile_cg(tile_px);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t s_off = static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const size_t idx = static_cast<size_t>(ly) * leaf.w + lx;
                                tile_y[idx] = y_plane_i16[s_off + lx];
                                tile_co[idx] = co_plane[s_off + lx];
                                tile_cg[idx] = cg_plane[s_off + lx];
                            }
                        }

                        auto coefs_y =
                            oxadel::wavelet::forward_2d(tile_y.data(), leaf.w, leaf.h, true, lvl);
                        auto coefs_co =
                            oxadel::wavelet::forward_2d(tile_co.data(), leaf.w, leaf.h, true, lvl);
                        auto coefs_cg =
                            oxadel::wavelet::forward_2d(tile_cg.data(), leaf.w, leaf.h, true, lvl);

                        oxadel::entropy::tokenize_channel_subbands(
                            coefs_y.data(), bands_y, 0, ld.tokens, ld.counts, extra_bits);
                        oxadel::entropy::tokenize_channel_subbands(
                            coefs_co.data(), bands_co, 1, ld.tokens, ld.counts, extra_bits);
                        oxadel::entropy::tokenize_channel_subbands(
                            coefs_cg.data(), bands_cg, 2, ld.tokens, ld.counts, extra_bits);

                        ld.flags = 0;
                        ld.has_cfl = false;
                        ld.num_wavelet_channels = 3;

                        if (channels == 4) {
                            std::vector<int16_t> tile_a(tile_px);
                            for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                                const size_t s_off =
                                    static_cast<size_t>(leaf.y + ly) * width + leaf.x;
                                for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                    tile_a[static_cast<size_t>(ly) * leaf.w + lx] =
                                        alpha_plane[s_off + lx];
                                }
                            }
                            auto coefs_a = oxadel::wavelet::forward_2d(tile_a.data(), leaf.w,
                                                                       leaf.h, true, lvl);
                            auto bands_a =
                                oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                            oxadel::entropy::tokenize_channel_subbands(
                                coefs_a.data(), bands_a, 3, ld.tokens, ld.counts, extra_bits);
                            ld.num_wavelet_channels = 4;
                        }
                    }

                    if (rev && (pal_ok || pred_ok)) {
                        const double cb_amort =
                            oxadel::entropy::estimate_codebook_bytes(ld.counts) /
                            static_cast<double>(std::max<uint32_t>(1u, leaf_count));
                        const double est_wv_sz =
                            oxadel::entropy::estimate_entropy_bytes(ld.counts, extra_bits) +
                            cb_amort;
                        const double pred_sz =
                            pred_ok ? static_cast<double>(pred_payload.size()) : 1e18;
                        const double pal_sz =
                            pal_ok ? static_cast<double>(pal_payload.size()) : 1e18;

                        if (pal_sz < est_wv_sz && pal_sz <= pred_sz) {
                            ld.codec = OXADEL_CODEC_PALETTE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pal_payload);
                            ld.tokens.clear();
                            std::memset(ld.counts, 0, sizeof(ld.counts));
                            return;
                        } else if (pred_sz < est_wv_sz && pred_sz < pal_sz) {
                            ld.codec = OXADEL_CODEC_PREDICTIVE;
                            ld.flags = 0;
                            ld.fallback_bytes = std::move(pred_payload);
                            ld.tokens.clear();
                            std::memset(ld.counts, 0, sizeof(ld.counts));
                            return;
                        }
                    }

                } else {
                    // Grayscale
                    const size_t tile_px = static_cast<size_t>(leaf.w) * leaf.h;
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (opt.lossless != 0);
                    auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    uint64_t extra_bits = 0;
                    ld.tokens.clear();
                    std::memset(ld.counts, 0, sizeof(ld.counts));

                    if (!rev) {
                        std::vector<float> tile_gray(tile_px);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const uint8_t* src_row =
                                image->data + static_cast<size_t>(leaf.y + ly) * image->row_stride +
                                static_cast<size_t>(leaf.x) * channels;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                tile_gray[static_cast<size_t>(ly) * leaf.w + lx] =
                                    static_cast<float>(src_row[lx * channels]) - 128.0f;
                            }
                        }
                        auto coefs_f =
                            oxadel::wavelet::forward_2d_f32(tile_gray.data(), leaf.w, leaf.h, lvl);
                        std::vector<int32_t> q_gray(tile_px);
                        (void)oxadel::wavelet::quantize_subbands_f32(
                            coefs_f.data(), q_gray.data(), bands, opt.quality, false, false);
                        oxadel::entropy::tokenize_channel_subbands(
                            q_gray.data(), bands, 0, ld.tokens, ld.counts, extra_bits);
                        ld.flags = opt.quality;
                    } else {
                        std::vector<int16_t> tile_gray(tile_px);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const uint8_t* src_row =
                                image->data + static_cast<size_t>(leaf.y + ly) * image->row_stride +
                                static_cast<size_t>(leaf.x) * channels;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                tile_gray[static_cast<size_t>(ly) * leaf.w + lx] =
                                    static_cast<int16_t>(src_row[lx * channels]) - 128;
                            }
                        }
                        auto coefs = oxadel::wavelet::forward_2d(tile_gray.data(), leaf.w, leaf.h,
                                                                 true, lvl);
                        oxadel::entropy::tokenize_channel_subbands(
                            coefs.data(), bands, 0, ld.tokens, ld.counts, extra_bits);
                        ld.flags = 0;
                    }
                    ld.has_cfl = false;
                    ld.num_wavelet_channels = 1;
                }

                // Retain the smallest zero-error lossless candidate (exact palette or predictive)
                // so Phase 2 can compare actual encoded wavelet bytes + shared codebook overhead.
                if (ld.codec == OXADEL_CODEC_WAVELET) {
                    const bool exact_pal = pal_ok && (pal_sse == 0.0);
                    if (exact_pal && (!pred_ok || pal_payload.size() <= pred_payload.size())) {
                        ld.alt_codec = OXADEL_CODEC_PALETTE;
                        ld.alt_bytes = std::move(pal_payload);
                    } else if (pred_ok) {
                        ld.alt_codec = OXADEL_CODEC_PREDICTIVE;
                        ld.alt_bytes = std::move(pred_payload);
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
        run_parallel_leaves("tokenize", phase1_tokenize);
        check_cancel();

        // Build global 20-context shared codebook across leaves
        bool has_wavelet = false;
        for (uint32_t i = 0; i < leaf_count; ++i) {
            if (leaf_data[i].codec == OXADEL_CODEC_WAVELET) {
                has_wavelet = true;
                break;
            }
        }
        std::vector<uint8_t> shared_cb;
        oxadel::entropy::EncodedCodebook precompiled_enc_cb{};
        const oxadel::entropy::EncodedCodebook* precompiled_enc_cb_ptr = nullptr;
        if (has_wavelet) {
            uint32_t global_counts[oxadel::entropy::kNumContexts][oxadel::entropy::kAlphabetSize] =
                {{0}};
            for (uint32_t i = 0; i < leaf_count; ++i) {
                if (leaf_data[i].codec == OXADEL_CODEC_WAVELET) {
                    for (int c = 0; c < oxadel::entropy::kNumContexts; ++c) {
                        for (int s = 0; s < oxadel::entropy::kAlphabetSize; ++s) {
                            global_counts[c][s] += leaf_data[i].counts[c][s];
                        }
                    }
                }
            }
            shared_cb = oxadel::entropy::build_shared_codebook(global_counts);
            if (oxadel::entropy::compile_encoded_codebook(shared_cb.data(), shared_cb.size(),
                                                          precompiled_enc_cb)) {
                precompiled_enc_cb_ptr = &precompiled_enc_cb;
            }
        }

        // Run Phase 2 (division-free rANS encode using precompiled shared codebook) across threads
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
                auto body =
                    oxadel::entropy::encode_tokens(ld.tokens, ld.counts, ld.num_wavelet_channels,
                                                   &shared_cb, precompiled_enc_cb_ptr);
                if (ld.has_cfl) {
                    lp.bytes.resize(2 + body.size());
                    lp.bytes[0] = static_cast<uint8_t>(ld.cfl_alpha[0]);
                    lp.bytes[1] = static_cast<uint8_t>(ld.cfl_alpha[1]);
                    std::memcpy(lp.bytes.data() + 2, body.data(), body.size());
                } else {
                    lp.bytes = std::move(body);
                }
            } else {
                lp.bytes = std::move(ld.fallback_bytes);
            }
            lp.crc = oxadel::core::crc32c(lp.bytes.data(), lp.bytes.size());
        };

        run_parallel_leaves("encode", phase2_encode);
        check_cancel();

        // Post-Phase-2 exact-size check against zero-error lossless candidates and
        // shared-codebook overhead: strictly Pareto-improving (<= bytes AND 0 error).
        if (!shared_cb.empty()) {
            uint32_t remaining_wv = 0;
            bool all_have_alt = true;
            uint64_t wv_sum = 0;
            uint64_t alt_sum = 0;
            for (uint32_t i = 0; i < leaf_count; ++i) {
                auto& lp = payloads[i];
                auto& ld = leaf_data[i];
                if (lp.codec != OXADEL_CODEC_WAVELET) continue;
                if (!ld.alt_bytes.empty() && lp.bytes.size() >= ld.alt_bytes.size()) {
                    lp.codec = ld.alt_codec;
                    lp.flags = 0;
                    lp.bytes = std::move(ld.alt_bytes);
                    lp.crc = oxadel::core::crc32c(lp.bytes.data(), lp.bytes.size());
                    continue;
                }
                ++remaining_wv;
                if (ld.alt_bytes.empty()) {
                    all_have_alt = false;
                } else {
                    wv_sum += lp.bytes.size();
                    alt_sum += ld.alt_bytes.size();
                }
            }
            if (remaining_wv == 0) {
                shared_cb.clear();
            } else if (all_have_alt && (wv_sum + shared_cb.size() >= alt_sum)) {
                for (uint32_t i = 0; i < leaf_count; ++i) {
                    auto& lp = payloads[i];
                    auto& ld = leaf_data[i];
                    if (lp.codec != OXADEL_CODEC_WAVELET) continue;
                    lp.codec = ld.alt_codec;
                    lp.flags = 0;
                    lp.bytes = std::move(ld.alt_bytes);
                    lp.crc = oxadel::core::crc32c(lp.bytes.data(), lp.bytes.size());
                }
                shared_cb.clear();
            }
        }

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
            std::memcpy(shared_section.data() + 4 + cb_sz, parity_bytes.data(),
                        parity_bytes.size());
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
        if (has_shared_cb) h.flags |= 4;  // shared codebook
        if (opt.anti_rot) h.flags |= 8;   // anti-rot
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
        const size_t total_wire_size = header_len + h.metadata_len + h.tree_len +
                                       h.shared_table_len + records_bytes + total_payload_bytes;

        uint8_t* wire_buf = static_cast<uint8_t*>(std::malloc(total_wire_size));
        if (!wire_buf) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                       "failed to allocate container wire buffer");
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
            r_ptr[17] = pl.flags;  // per-tile RDO quality or flags
            r_ptr[18] = 0;
            r_ptr[19] = 0;  // reserved
            write64(r_ptr + 20, current_payload_offset);
            write32(r_ptr + 28, static_cast<uint32_t>(pl.bytes.size()));
            write32(r_ptr + 32, pl.crc);
            r_ptr[36] = 0;
            r_ptr[37] = 0;
            r_ptr[38] = 0;
            r_ptr[39] = 0;  // 4 bytes padding

            std::memcpy(payload_ptr + current_payload_offset, pl.bytes.data(), pl.bytes.size());
            current_payload_offset += pl.bytes.size();
        }

        *out_data = wire_buf;
        *out_size = total_wire_size;
        report_progress("complete", leaf_count, leaf_count);

    } catch (const CancelledError& e) {
        set_status(&status, OXADEL_STATUS_CANCELLED, e.what());
    } catch (const std::exception& e) {
        set_status(&status, OXADEL_STATUS_INTERNAL_ERROR, e.what());
    }

    return status;
}

// ============================================================================
// Decoding Engine
// ============================================================================

oxadel_status oxadel_decode(const uint8_t* data, size_t size, const oxadel_decode_options* options,
                            oxadel_decoded_image* out_image) {
    oxadel_status status{OXADEL_STATUS_OK, ""};

    if (!data || !size || !out_image) {
        set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT, "invalid data or output pointer");
        return status;
    }

    oxadel_decode_options opt;
    if (options) {
        if (options->struct_size != 0 && options->struct_size != sizeof(*options)) {
            set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                       "decode options struct_size mismatch");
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
        const size_t bytes_per_sample = h.depth == 16 ? 2 : 1;

        auto check_cancel = [&]() {
            if (opt.is_cancelled && opt.is_cancelled(opt.operation_context)) {
                throw CancelledError();
            }
        };
        std::mutex prog_mtx;
        auto report_progress = [&](const char* stage, uint64_t completed, uint64_t total) {
            if (opt.on_progress) {
                std::lock_guard<std::mutex> lk(prog_mtx);
                opt.on_progress(opt.operation_context, stage, completed, total);
            }
        };
        check_cancel();

        // ROI validation & active leaf selection
        const bool use_roi = (opt.use_roi != 0);
        uint32_t roi_x = 0, roi_y = 0, roi_w = h.width, roi_h = h.height;
        if (use_roi) {
            if (opt.roi_width == 0 || opt.roi_height == 0 || opt.roi_x >= h.width ||
                opt.roi_y >= h.height || opt.roi_width > h.width - opt.roi_x ||
                opt.roi_height > h.height - opt.roi_y) {
                set_status(&status, OXADEL_STATUS_INVALID_ARGUMENT,
                           "ROI bounds out of image range");
                return status;
            }
            roi_x = opt.roi_x;
            roi_y = opt.roi_y;
            roi_w = opt.roi_width;
            roi_h = opt.roi_height;
        }

        const uint64_t out_pixels_64 = static_cast<uint64_t>(roi_w) * roi_h;
        if (out_pixels_64 == 0 ||
            out_pixels_64 > (UINT64_MAX / (static_cast<uint64_t>(h.channels) * bytes_per_sample))) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "decoded image dimensions overflow");
            return status;
        }
        const uint64_t out_pixel_bytes_64 = out_pixels_64 * h.channels * bytes_per_sample;
        if (out_pixel_bytes_64 > opt.max_output_bytes || out_pixel_bytes_64 > SIZE_MAX) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                       "decoded image exceeds max_output_bytes");
            return status;
        }

        std::vector<uint32_t> active_indices;
        active_indices.reserve(info.leaves.size());
        uint32_t bx0 = use_roi ? h.width : 0u;
        uint32_t by0 = use_roi ? h.height : 0u;
        uint32_t bx1 = use_roi ? 0u : h.width;
        uint32_t by1 = use_roi ? 0u : h.height;

        for (uint32_t i = 0; i < static_cast<uint32_t>(info.leaves.size()); ++i) {
            const auto& lf = info.leaves[i];
            if (!use_roi || (lf.x < roi_x + roi_w && lf.x + lf.w > roi_x && lf.y < roi_y + roi_h &&
                             lf.y + lf.h > roi_y)) {
                active_indices.push_back(i);
                if (use_roi) {
                    bx0 = std::min(bx0, lf.x);
                    by0 = std::min(by0, lf.y);
                    bx1 = std::max(bx1, lf.x + lf.w);
                    by1 = std::max(by1, lf.y + lf.h);
                }
            }
        }
        if (use_roi) {
            if (active_indices.empty()) {
                bx0 = roi_x;
                by0 = roi_y;
                bx1 = roi_x + roi_w;
                by1 = roi_y + roi_h;
            } else {
                bx0 = std::min(bx0, roi_x) & ~1u;
                by0 = std::min(by0, roi_y) & ~1u;
                bx1 = std::max(bx1, roi_x + roi_w);
                by1 = std::max(by1, roi_y + roi_h);
            }
        }

        const uint32_t box_w = bx1 - bx0;
        const uint32_t box_h = by1 - by0;
        const uint64_t box_pixels_64 = static_cast<uint64_t>(box_w) * box_h;
        if (box_pixels_64 == 0 ||
            box_pixels_64 > (UINT64_MAX / (static_cast<uint64_t>(h.channels) * bytes_per_sample))) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT, "decoded box dimensions overflow");
            return status;
        }
        const uint64_t box_bytes_64 = box_pixels_64 * h.channels * bytes_per_sample;
        if (box_bytes_64 > SIZE_MAX || (!use_roi && box_bytes_64 > opt.max_output_bytes)) {
            set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                       "decoded image exceeds max_output_bytes");
            return status;
        }

        const size_t total_pixels = static_cast<size_t>(box_pixels_64);
        const size_t pixel_bytes = static_cast<size_t>(box_bytes_64);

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
        const uint64_t payload_base =
            table_start + static_cast<uint64_t>(h.leaf_count) * oxadel::core::kRecordSize;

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
                    parsed_cb.assign(info.shared_table.data() + 4,
                                     info.shared_table.data() + 4 + cb_len);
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

        // Extract payloads & verify CRCs (only active ROI leaves unless Anti-Rot repair is needed)
        std::vector<std::vector<uint8_t>> leaf_payloads(info.leaves.size());
        std::vector<uint32_t> expected_crcs(info.leaves.size(), 0u);
        bool was_repaired = false;

        if (use_roi) {
            bool active_crc_fail = false;
            for (uint32_t idx : active_indices) {
                const auto& lf = info.leaves[idx];
                expected_crcs[idx] = lf.crc32c;
                const uint8_t* src = data + payload_base + lf.offset;
                leaf_payloads[idx].assign(src, src + lf.packed_size);
                const uint32_t actual_crc =
                    oxadel::core::crc32c(leaf_payloads[idx].data(), leaf_payloads[idx].size());
                if (actual_crc != lf.crc32c) {
                    active_crc_fail = true;
                    break;
                }
            }
            if (active_crc_fail) {
                if (h.flags & 8) {
                    for (size_t i = 0; i < info.leaves.size(); ++i) {
                        const auto& lf = info.leaves[i];
                        expected_crcs[i] = lf.crc32c;
                        const uint8_t* src = data + payload_base + lf.offset;
                        leaf_payloads[i].assign(src, src + lf.packed_size);
                    }
                    const bool ok = oxadel::anti_rot::check_and_repair(
                        leaf_payloads, expected_crcs, parity_ptr, parity_len, was_repaired);
                    if (!ok) {
                        set_status(&status, OXADEL_STATUS_CORRUPT_DATA,
                                   "fatal: unrecoverable bit-rot or tile corruption");
                        return status;
                    }
                } else {
                    set_status(&status, OXADEL_STATUS_CORRUPT_DATA, "tile payload CRC32C mismatch");
                    return status;
                }
            }
        } else {
            for (size_t i = 0; i < info.leaves.size(); ++i) {
                const auto& lf = info.leaves[i];
                expected_crcs[i] = lf.crc32c;
                const uint8_t* src = data + payload_base + lf.offset;
                leaf_payloads[i].assign(src, src + lf.packed_size);
            }
            if (h.flags & 8) {  // Anti-rot flag
                const bool ok = oxadel::anti_rot::check_and_repair(
                    leaf_payloads, expected_crcs, parity_ptr, parity_len, was_repaired);
                if (!ok) {
                    set_status(&status, OXADEL_STATUS_CORRUPT_DATA,
                               "fatal: unrecoverable bit-rot or tile corruption");
                    return status;
                }
            } else {
                for (size_t i = 0; i < leaf_payloads.size(); ++i) {
                    const uint32_t actual_crc =
                        oxadel::core::crc32c(leaf_payloads[i].data(), leaf_payloads[i].size());
                    if (actual_crc != expected_crcs[i]) {
                        set_status(&status, OXADEL_STATUS_CORRUPT_DATA,
                                   "tile payload CRC32C mismatch");
                        return status;
                    }
                }
            }
        }
        check_cancel();

        // Precompile shared decode codebook ONCE per image (avoids 80KB LUT rebuild per tile)
        std::unique_ptr<oxadel::entropy::DecodedCodebook> precompiled_dec_cb;
        if (shared_cb_ptr && !shared_cb_ptr->empty()) {
            auto dc = std::make_unique<oxadel::entropy::DecodedCodebook>();
            if (oxadel::entropy::compile_decoded_codebook(shared_cb_ptr->data(),
                                                          shared_cb_ptr->size(), *dc)) {
                precompiled_dec_cb = std::move(dc);
            }
        }
        const oxadel::entropy::DecodedCodebook* precompiled_dec_cb_ptr = precompiled_dec_cb.get();

        oxadel_color_space color_space = static_cast<oxadel_color_space>(h.color_space);

        // Multi-threaded decoding setup over active leaves only
        const uint32_t concurrency = std::thread::hardware_concurrency();
        const uint32_t num_threads = (opt.threads > 0) ? opt.threads : std::max(1u, concurrency);
        const uint32_t active_count = static_cast<uint32_t>(active_indices.size());

        auto run_decode_parallel = [&](auto fn) {
            if (active_count == 0) return;
            std::atomic<bool> stop_flag{false};
            std::atomic<uint64_t> done_count{0};
            auto run_one = [&](uint32_t pos) {
                if (stop_flag.load(std::memory_order_relaxed)) return;
                if (opt.is_cancelled && opt.is_cancelled(opt.operation_context)) {
                    stop_flag.store(true, std::memory_order_relaxed);
                    throw CancelledError();
                }
                fn(active_indices[pos]);
                const uint64_t d = done_count.fetch_add(1, std::memory_order_relaxed) + 1;
                if (opt.on_progress && (d == active_count || (d & 7u) == 0u)) {
                    report_progress("decode", d, active_count);
                }
            };
            if (num_threads <= 1 || active_count <= 1) {
                for (uint32_t p = 0; p < active_count; ++p) run_one(p);
            } else {
                const uint32_t actual_threads = std::min(num_threads, active_count);
                std::vector<std::thread> workers;
                workers.reserve(actual_threads);
                std::exception_ptr first_exc = nullptr;
                std::mutex exc_mtx;
                for (uint32_t t = 0; t < actual_threads; ++t) {
                    const uint32_t start_p = (active_count * t) / actual_threads;
                    const uint32_t end_p = (active_count * (t + 1)) / actual_threads;
                    workers.emplace_back([&, start_p, end_p]() {
                        try {
                            for (uint32_t p = start_p; p < end_p; ++p) run_one(p);
                        } catch (...) {
                            stop_flag.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) first_exc = std::current_exception();
                        }
                    });
                }
                for (auto& w : workers)
                    if (w.joinable()) w.join();
                if (first_exc) std::rethrow_exception(first_exc);
            }
        };

        // Validate active leaf codecs against container bit depth
        for (uint32_t idx : active_indices) {
            const auto& leaf = info.leaves[idx];
            if (bytes_per_sample > 1 && leaf.codec == OXADEL_CODEC_PALETTE) {
                throw std::runtime_error("palette tiles are only valid for 8-bit depth");
            }
            if (bytes_per_sample > 1 && (h.flags & 1) != 0 && leaf.codec == OXADEL_CODEC_WAVELET) {
                throw std::runtime_error("16-bit lossless wavelet tiles are not supported");
            }
            if (leaf.codec != OXADEL_CODEC_WAVELET && leaf.codec != OXADEL_CODEC_PALETTE &&
                leaf.codec != OXADEL_CODEC_PREDICTIVE && leaf.codec != OXADEL_CODEC_RAW) {
                throw std::runtime_error("unknown leaf tile codec");
            }
        }

        const size_t box_stride = static_cast<size_t>(box_w) * h.channels * bytes_per_sample;

        if (bytes_per_sample == 2) {
            // 16-bit HDR decode path (lossy CDF 9/7 float wavelets, lossless predictive, or raw)
            auto decode_leaf_16bit = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(ly0) * box_stride +
                                    static_cast<size_t>(lx0) * h.channels * 2u;

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    const size_t tile_px = static_cast<size_t>(leaf.w) * leaf.h;
                    const uint8_t leaf_q =
                        (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;

                    if (h.channels >= 3) {
                        if (pl.size() < 2)
                            throw std::runtime_error("truncated 16-bit wavelet CfL header");
                        const int8_t acb = static_cast<int8_t>(pl[0]);
                        const int8_t acr = static_cast<int8_t>(pl[1]);
                        std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {
                            bands, bands, bands};
                        std::vector<int32_t> cy(tile_px), ccb(tile_px), ccr(tile_px), ca;
                        std::vector<int32_t*> out_planes = {cy.data(), ccb.data(), ccr.data()};
                        if (h.channels == 4) {
                            ca.resize(tile_px);
                            all_bands.push_back(bands);
                            out_planes.push_back(ca.data());
                        }
                        if (!oxadel::entropy::decode_wavelet_planes(
                                pl.data() + 2, pl.size() - 2, all_bands, out_planes, shared_cb_ptr,
                                precompiled_dec_cb_ptr)) {
                            throw std::runtime_error("failed to decode 16-bit wavelet bitstream");
                        }
                        apply_target_layer_mask(cy.data(), bands, opt.target_layer);
                        apply_target_layer_mask(ccb.data(), bands, opt.target_layer);
                        apply_target_layer_mask(ccr.data(), bands, opt.target_layer);
                        if (h.channels == 4)
                            apply_target_layer_mask(ca.data(), bands, opt.target_layer);

                        std::vector<float> fy(tile_px), fcb(tile_px), fcr(tile_px), fa;
                        oxadel::wavelet::dequantize_subbands_f32(cy.data(), fy.data(), bands,
                                                                 leaf_q, false, false);
                        oxadel::wavelet::dequantize_subbands_f32(ccb.data(), fcb.data(), bands,
                                                                 leaf_q, true, false);
                        oxadel::wavelet::dequantize_subbands_f32(ccr.data(), fcr.data(), bands,
                                                                 leaf_q, true, false);
                        oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands, fcb.data(),
                                                                   bands, acb);
                        oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands, fcr.data(),
                                                                   bands, acr);
                        oxadel::wavelet::inverse_2d_f32(fy.data(), leaf.w, leaf.h, fy.data(), lvl);
                        oxadel::wavelet::inverse_2d_f32(fcb.data(), leaf.w, leaf.h, fcb.data(),
                                                        lvl);
                        oxadel::wavelet::inverse_2d_f32(fcr.data(), leaf.w, leaf.h, fcr.data(),
                                                        lvl);
                        if (h.channels == 4) {
                            fa.resize(tile_px);
                            oxadel::wavelet::dequantize_subbands_f32(ca.data(), fa.data(), bands,
                                                                     leaf_q, false, false);
                            oxadel::wavelet::inverse_2d_f32(fa.data(), leaf.w, leaf.h, fa.data(),
                                                            lvl);
                        }

                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            uint8_t* row = dst_tile + static_cast<size_t>(ly) * box_stride;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const size_t s = static_cast<size_t>(ly) * leaf.w + lx;
                                const float yv = fy[s] + 512.0f;
                                const float cbv = fcb[s];
                                const float crv = fcr[s];
                                const long r16 =
                                    std::lround((yv + 1.402000f * crv) * kHdrWaveletInvScale);
                                const long g16 = std::lround(
                                    (yv - 0.344136f * cbv - 0.714136f * crv) * kHdrWaveletInvScale);
                                const long b16 =
                                    std::lround((yv + 1.772000f * cbv) * kHdrWaveletInvScale);
                                uint8_t* px = row + static_cast<size_t>(lx) * h.channels * 2u;
                                write_u16_le(px + 0, static_cast<uint16_t>(
                                                         std::clamp<long>(r16, 0L, 65535L)));
                                write_u16_le(px + 2, static_cast<uint16_t>(
                                                         std::clamp<long>(g16, 0L, 65535L)));
                                write_u16_le(px + 4, static_cast<uint16_t>(
                                                         std::clamp<long>(b16, 0L, 65535L)));
                                if (h.channels == 4) {
                                    const long a16 =
                                        std::lround((fa[s] + 512.0f) * kHdrWaveletInvScale);
                                    write_u16_le(px + 6, static_cast<uint16_t>(
                                                             std::clamp<long>(a16, 0L, 65535L)));
                                }
                            }
                        }
                    } else {
                        std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {bands};
                        std::vector<int32_t> cg(tile_px), ca;
                        std::vector<int32_t*> out_planes = {cg.data()};
                        if (h.channels == 2) {
                            ca.resize(tile_px);
                            all_bands.push_back(bands);
                            out_planes.push_back(ca.data());
                        }
                        if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands,
                                                                    out_planes, shared_cb_ptr,
                                                                    precompiled_dec_cb_ptr)) {
                            throw std::runtime_error(
                                "failed to decode 16-bit grayscale wavelet bitstream");
                        }
                        apply_target_layer_mask(cg.data(), bands, opt.target_layer);
                        if (h.channels == 2)
                            apply_target_layer_mask(ca.data(), bands, opt.target_layer);

                        std::vector<float> fg(tile_px), fa;
                        oxadel::wavelet::dequantize_subbands_f32(cg.data(), fg.data(), bands,
                                                                 leaf_q, false, false);
                        oxadel::wavelet::inverse_2d_f32(fg.data(), leaf.w, leaf.h, fg.data(), lvl);
                        if (h.channels == 2) {
                            fa.resize(tile_px);
                            oxadel::wavelet::dequantize_subbands_f32(ca.data(), fa.data(), bands,
                                                                     leaf_q, false, false);
                            oxadel::wavelet::inverse_2d_f32(fa.data(), leaf.w, leaf.h, fa.data(),
                                                            lvl);
                        }
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            uint8_t* row = dst_tile + static_cast<size_t>(ly) * box_stride;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const size_t s = static_cast<size_t>(ly) * leaf.w + lx;
                                uint8_t* px = row + static_cast<size_t>(lx) * h.channels * 2u;
                                const long g16 =
                                    std::lround((fg[s] + 512.0f) * kHdrWaveletInvScale);
                                write_u16_le(px + 0, static_cast<uint16_t>(
                                                         std::clamp<long>(g16, 0L, 65535L)));
                                if (h.channels == 2) {
                                    const long a16 =
                                        std::lround((fa[s] + 512.0f) * kHdrWaveletInvScale);
                                    write_u16_le(px + 2, static_cast<uint16_t>(
                                                             std::clamp<long>(a16, 0L, 65535L)));
                                }
                            }
                        }
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT ||
                           leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w,
                                                         leaf.h, box_stride, h.channels, 2)) {
                        throw std::runtime_error("failed to decode 16-bit predictive tile");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels * 2u;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated 16-bit raw tile payload");
                    }
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * box_stride,
                                    pl.data() + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            };
            run_decode_parallel(decode_leaf_16bit);

        } else if (color_space == OXADEL_COLOR_XYB && (h.channels == 3 || h.channels == 4)) {
            auto decode_leaf_xyb = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(ly0) * box_stride +
                                    static_cast<size_t>(lx0) * h.channels;

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    auto bands_y = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_x = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_b = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {
                        bands_y, bands_x, bands_b};
                    const size_t tile_pixels = static_cast<size_t>(leaf.w) * leaf.h;

                    std::vector<int32_t> coefs_y(tile_pixels);
                    std::vector<int32_t> coefs_x(tile_pixels);
                    std::vector<int32_t> coefs_b(tile_pixels);
                    std::vector<int32_t> coefs_a;
                    std::vector<int32_t*> out_planes = {coefs_y.data(), coefs_x.data(),
                                                        coefs_b.data()};
                    if (h.channels == 4) {
                        coefs_a.resize(tile_pixels);
                        all_bands.push_back(
                            oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl));
                        out_planes.push_back(coefs_a.data());
                    }

                    if (pl.size() < 2) {
                        throw std::runtime_error("truncated XYB wavelet tile CfL header");
                    }
                    const int8_t alpha_x = static_cast<int8_t>(pl[0]);
                    const int8_t alpha_b = static_cast<int8_t>(pl[1]);
                    if (!oxadel::entropy::decode_wavelet_planes(
                            pl.data() + 2, pl.size() - 2, all_bands, out_planes, shared_cb_ptr,
                            precompiled_dec_cb_ptr)) {
                        throw std::runtime_error("failed to decode XYB wavelet bitstream");
                    }
                    apply_target_layer_mask(coefs_y.data(), bands_y, opt.target_layer);
                    apply_target_layer_mask(coefs_x.data(), bands_x, opt.target_layer);
                    apply_target_layer_mask(coefs_b.data(), bands_b, opt.target_layer);

                    const uint8_t leaf_q =
                        (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                    std::vector<float> fy(tile_pixels), fx(tile_pixels), fb(tile_pixels);
                    oxadel::wavelet::dequantize_subbands_f32(coefs_y.data(), fy.data(), bands_y,
                                                             leaf_q, false, false);
                    oxadel::wavelet::dequantize_subbands_f32(coefs_x.data(), fx.data(), bands_x,
                                                             leaf_q, true, false);
                    oxadel::wavelet::dequantize_subbands_f32(coefs_b.data(), fb.data(), bands_b,
                                                             leaf_q, true, false);

                    oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fx.data(),
                                                               bands_x, alpha_x);
                    oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fb.data(),
                                                               bands_b, alpha_b);

                    oxadel::wavelet::inverse_2d_f32(fy.data(), leaf.w, leaf.h, fy.data(), lvl);
                    oxadel::wavelet::inverse_2d_f32(fx.data(), leaf.w, leaf.h, fx.data(), lvl);
                    oxadel::wavelet::inverse_2d_f32(fb.data(), leaf.w, leaf.h, fb.data(), lvl);

                    std::vector<uint8_t> tile_a;
                    if (h.channels == 4) {
                        std::vector<int16_t> inv_a(tile_pixels);
                        oxadel::wavelet::inverse_2d(coefs_a.data(), leaf.w, leaf.h, true,
                                                    inv_a.data(), lvl);
                        tile_a.resize(tile_pixels);
                        for (size_t k = 0; k < tile_pixels; ++k) {
                            tile_a[k] = static_cast<uint8_t>(std::clamp<int16_t>(inv_a[k], 0, 255));
                        }
                    }

                    oxadel::color::xyb_to_rgb_f32(fy.data(), fx.data(), fb.data(),
                                                  h.channels == 4 ? tile_a.data() : nullptr, leaf.w,
                                                  leaf.h, h.channels, dst_tile, box_stride);
                } else if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile,
                                                              leaf.w, leaf.h, box_stride,
                                                              h.channels)) {
                        throw std::runtime_error("failed to decode palette tile in XYB");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT ||
                           leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w,
                                                         leaf.h, box_stride, h.channels, 1)) {
                        throw std::runtime_error("failed to decode predictive tile in XYB");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in XYB");
                    }
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * box_stride,
                                    pl.data() + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            };

            run_decode_parallel(decode_leaf_xyb);

        } else if ((color_space == OXADEL_COLOR_YCOCG_R || color_space == OXADEL_COLOR_RGB ||
                    color_space == OXADEL_COLOR_YCBCR_444) &&
                   (h.channels == 3 || h.channels == 4)) {
            std::vector<int16_t> y_plane(total_pixels);
            std::vector<int16_t> co_plane(total_pixels);
            std::vector<int16_t> cg_plane(total_pixels);
            std::vector<uint8_t> alpha_plane(h.channels == 4 ? total_pixels : 0);

            auto decode_leaf_ycocg = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (h.flags & 1) != 0;

                    auto bands_y = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_co = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                    auto bands_cg = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {
                        bands_y, bands_co, bands_cg};
                    const size_t tile_pixels = static_cast<size_t>(leaf.w) * leaf.h;

                    std::vector<int32_t> coefs_y(tile_pixels);
                    std::vector<int32_t> coefs_co(tile_pixels);
                    std::vector<int32_t> coefs_cg(tile_pixels);
                    std::vector<int32_t> coefs_a;

                    std::vector<int32_t*> out_planes = {coefs_y.data(), coefs_co.data(),
                                                        coefs_cg.data()};
                    if (h.channels == 4) {
                        coefs_a.resize(tile_pixels);
                        auto bands_a = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);
                        all_bands.push_back(bands_a);
                        out_planes.push_back(coefs_a.data());
                    }

                    if (!rev) {
                        if (pl.size() < 2) {
                            throw std::runtime_error("truncated lossy wavelet tile CfL header");
                        }
                        const int8_t alpha_co = static_cast<int8_t>(pl[0]);
                        const int8_t alpha_cg = static_cast<int8_t>(pl[1]);
                        if (!oxadel::entropy::decode_wavelet_planes(
                                pl.data() + 2, pl.size() - 2, all_bands, out_planes, shared_cb_ptr,
                                precompiled_dec_cb_ptr)) {
                            throw std::runtime_error("failed to decode wavelet bitstream");
                        }
                        apply_target_layer_mask(coefs_y.data(), bands_y, opt.target_layer);
                        apply_target_layer_mask(coefs_co.data(), bands_co, opt.target_layer);
                        apply_target_layer_mask(coefs_cg.data(), bands_cg, opt.target_layer);

                        const uint8_t leaf_q =
                            (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                        const bool is_rgb = (color_space == OXADEL_COLOR_RGB);
                        std::vector<float> fy(tile_pixels), fco(tile_pixels), fcg(tile_pixels);
                        oxadel::wavelet::dequantize_subbands_f32(coefs_y.data(), fy.data(), bands_y,
                                                                 leaf_q, false, false);
                        oxadel::wavelet::dequantize_subbands_f32(coefs_co.data(), fco.data(),
                                                                 bands_co, leaf_q, !is_rgb, false);
                        oxadel::wavelet::dequantize_subbands_f32(coefs_cg.data(), fcg.data(),
                                                                 bands_cg, leaf_q, !is_rgb, false);

                        oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fco.data(),
                                                                   bands_co, alpha_co);
                        oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fcg.data(),
                                                                   bands_cg, alpha_cg);

                        oxadel::wavelet::inverse_2d_f32(fy.data(), leaf.w, leaf.h, fy.data(), lvl);
                        oxadel::wavelet::inverse_2d_f32(fco.data(), leaf.w, leaf.h, fco.data(),
                                                        lvl);
                        oxadel::wavelet::inverse_2d_f32(fcg.data(), leaf.w, leaf.h, fcg.data(),
                                                        lvl);

                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(ly0 + ly) * box_w + lx0;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const size_t s_idx = static_cast<size_t>(ly) * leaf.w + lx;
                                y_plane[dst_start + lx] = static_cast<int16_t>(
                                    std::clamp<long>(std::lround(fy[s_idx]), -32768L, 32767L));
                                co_plane[dst_start + lx] = static_cast<int16_t>(
                                    std::clamp<long>(std::lround(fco[s_idx]), -32768L, 32767L));
                                cg_plane[dst_start + lx] = static_cast<int16_t>(
                                    std::clamp<long>(std::lround(fcg[s_idx]), -32768L, 32767L));
                            }
                        }
                    } else {
                        if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands,
                                                                    out_planes, shared_cb_ptr,
                                                                    precompiled_dec_cb_ptr)) {
                            throw std::runtime_error("failed to decode wavelet bitstream");
                        }
                        apply_target_layer_mask(coefs_y.data(), bands_y, opt.target_layer);
                        apply_target_layer_mask(coefs_co.data(), bands_co, opt.target_layer);
                        apply_target_layer_mask(coefs_cg.data(), bands_cg, opt.target_layer);

                        std::vector<int16_t> inv_y(tile_pixels);
                        std::vector<int16_t> inv_co(tile_pixels);
                        std::vector<int16_t> inv_cg(tile_pixels);

                        oxadel::wavelet::inverse_2d(coefs_y.data(), leaf.w, leaf.h, true,
                                                    inv_y.data(), lvl);
                        oxadel::wavelet::inverse_2d(coefs_co.data(), leaf.w, leaf.h, true,
                                                    inv_co.data(), lvl);
                        oxadel::wavelet::inverse_2d(coefs_cg.data(), leaf.w, leaf.h, true,
                                                    inv_cg.data(), lvl);

                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(ly0 + ly) * box_w + lx0;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const size_t s_idx = static_cast<size_t>(ly) * leaf.w + lx;
                                y_plane[dst_start + lx] = inv_y[s_idx];
                                co_plane[dst_start + lx] = inv_co[s_idx];
                                cg_plane[dst_start + lx] = inv_cg[s_idx];
                            }
                        }
                    }

                    if (h.channels == 4) {
                        std::vector<int16_t> inv_a(leaf.w * leaf.h);
                        oxadel::wavelet::inverse_2d(coefs_a.data(), leaf.w, leaf.h, true,
                                                    inv_a.data(), lvl);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(ly0 + ly) * box_w + lx0;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                alpha_plane[dst_start + lx] = static_cast<uint8_t>(
                                    std::clamp<int16_t>(inv_a[ly * leaf.w + lx], 0, 255));
                            }
                        }
                    }

                } else {
                    return;  // Palette, predictive, and raw tiles are restored directly to
                             // destination pixels
                }
            };

            run_decode_parallel(decode_leaf_ycocg);

            if (color_space == OXADEL_COLOR_YCOCG_R) {
                oxadel::color::ycocg_r_to_rgb(y_plane.data(), co_plane.data(), cg_plane.data(),
                                              h.channels == 4 ? alpha_plane.data() : nullptr,
                                              total_pixels, h.channels, pixel_buf);
            } else if (color_space == OXADEL_COLOR_RGB) {
                for (size_t p = 0; p < total_pixels; ++p) {
                    pixel_buf[p * h.channels + 0] =
                        static_cast<uint8_t>(std::clamp<int16_t>(y_plane[p] + 128, 0, 255));
                    pixel_buf[p * h.channels + 1] =
                        static_cast<uint8_t>(std::clamp<int16_t>(co_plane[p] + 128, 0, 255));
                    pixel_buf[p * h.channels + 2] =
                        static_cast<uint8_t>(std::clamp<int16_t>(cg_plane[p] + 128, 0, 255));
                    if (h.channels == 4) pixel_buf[p * h.channels + 3] = alpha_plane[p];
                }
            } else if (color_space == OXADEL_COLOR_YCBCR_444) {
                for (size_t p = 0; p < total_pixels; ++p) {
                    const int32_t y = static_cast<int32_t>(y_plane[p]) + 128;
                    const int32_t cb = static_cast<int32_t>(co_plane[p]);
                    const int32_t cr = static_cast<int32_t>(cg_plane[p]);
                    const int32_t ir = (65536 * y + 91881 * cr + 32768) >> 16;
                    const int32_t ig = (65536 * y - 22554 * cb - 46802 * cr + 32768) >> 16;
                    const int32_t ib = (65536 * y + 116130 * cb + 32768) >> 16;
                    pixel_buf[p * h.channels + 0] =
                        static_cast<uint8_t>(std::clamp<int32_t>(ir, 0, 255));
                    pixel_buf[p * h.channels + 1] =
                        static_cast<uint8_t>(std::clamp<int32_t>(ig, 0, 255));
                    pixel_buf[p * h.channels + 2] =
                        static_cast<uint8_t>(std::clamp<int32_t>(ib, 0, 255));
                    if (h.channels == 4) pixel_buf[p * h.channels + 3] = alpha_plane[p];
                }
            }

            // Restore exact palette, predictive, and raw tiles directly to destination pixels
            for (uint32_t idx : active_indices) {
                const auto& leaf = info.leaves[idx];
                const auto& pl = leaf_payloads[idx];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(ly0) * box_stride +
                                    static_cast<size_t>(lx0) * h.channels;

                if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile,
                                                              leaf.w, leaf.h, box_stride,
                                                              h.channels)) {
                        throw std::runtime_error(
                            "failed to decode palette tile in YCoCg-R/RGB/444");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT ||
                           leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w,
                                                         leaf.h, box_stride, h.channels, 1)) {
                        throw std::runtime_error(
                            "failed to decode predictive tile in YCoCg-R/RGB/444");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in YCoCg-R/RGB/444");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * box_stride,
                                    src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            }

        } else if (color_space == OXADEL_COLOR_YCBCR_420 && (h.channels == 3 || h.channels == 4)) {
            const uint32_t box_cx0 = bx0 / 2u;
            const uint32_t box_cy0 = by0 / 2u;
            const uint32_t box_cw = (box_w + 1u) / 2u;
            const uint32_t box_ch = (box_h + 1u) / 2u;
            std::vector<uint8_t> y_plane(total_pixels, 0);
            std::vector<uint8_t> cb_sub(static_cast<size_t>(box_cw) * box_ch, 128);
            std::vector<uint8_t> cr_sub(static_cast<size_t>(box_cw) * box_ch, 128);
            std::vector<uint8_t> alpha_plane(h.channels == 4 ? total_pixels : 0);

            auto decode_leaf_ycbcr = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const uint32_t gcx0 = (leaf.x + 1u) / 2u;
                    const uint32_t gcy0 = (leaf.y + 1u) / 2u;
                    const uint32_t cw_leaf = (leaf.x + leaf.w + 1u) / 2u - gcx0;
                    const uint32_t ch_leaf = (leaf.y + leaf.h + 1u) / 2u - gcy0;
                    const uint32_t lcx0 = gcx0 - box_cx0;
                    const uint32_t lcy0 = gcy0 - box_cy0;
                    if (cw_leaf == 0 || ch_leaf == 0 || lcx0 > box_cw || cw_leaf > box_cw - lcx0 ||
                        lcy0 > box_ch || ch_leaf > box_ch - lcy0) {
                        throw std::runtime_error("YCbCr 4:2:0 leaf chroma bounds overflow");
                    }

                    const unsigned lvl_y = calculate_levels(leaf.w, leaf.h, 5);
                    const unsigned lvl_c = calculate_levels(cw_leaf, ch_leaf, 4);

                    auto bands_y = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                    auto bands_cb =
                        oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);
                    auto bands_cr =
                        oxadel::wavelet::compute_subband_layout(cw_leaf, ch_leaf, lvl_c);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {
                        bands_y, bands_cb, bands_cr};
                    std::vector<int32_t> coefs_y(static_cast<size_t>(leaf.w) * leaf.h);
                    std::vector<int32_t> coefs_cb(static_cast<size_t>(cw_leaf) * ch_leaf);
                    std::vector<int32_t> coefs_cr(static_cast<size_t>(cw_leaf) * ch_leaf);
                    std::vector<int32_t> coefs_a;

                    std::vector<int32_t*> out_planes = {coefs_y.data(), coefs_cb.data(),
                                                        coefs_cr.data()};
                    if (h.channels == 4) {
                        coefs_a.resize(static_cast<size_t>(leaf.w) * leaf.h);
                        auto bands_a =
                            oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl_y);
                        all_bands.push_back(bands_a);
                        out_planes.push_back(coefs_a.data());
                    }

                    if (pl.size() < 2) {
                        throw std::runtime_error("truncated YCbCr420 wavelet CfL header");
                    }
                    const int8_t alpha_cb = static_cast<int8_t>(pl[0]);
                    const int8_t alpha_cr = static_cast<int8_t>(pl[1]);

                    if (!oxadel::entropy::decode_wavelet_planes(
                            pl.data() + 2, pl.size() - 2, all_bands, out_planes, shared_cb_ptr,
                            precompiled_dec_cb_ptr)) {
                        throw std::runtime_error("failed to decode wavelet planes");
                    }
                    apply_target_layer_mask(coefs_y.data(), bands_y, opt.target_layer);
                    apply_target_layer_mask(coefs_cb.data(), bands_cb, opt.target_layer);
                    apply_target_layer_mask(coefs_cr.data(), bands_cr, opt.target_layer);

                    const uint8_t leaf_q =
                        (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                    const size_t y_px = static_cast<size_t>(leaf.w) * leaf.h;
                    const size_t c_px = static_cast<size_t>(cw_leaf) * ch_leaf;
                    std::vector<float> fy(y_px), fcb(c_px), fcr(c_px);

                    oxadel::wavelet::dequantize_subbands_f32(coefs_y.data(), fy.data(), bands_y,
                                                             leaf_q, false, false);
                    oxadel::wavelet::dequantize_subbands_f32(coefs_cb.data(), fcb.data(), bands_cb,
                                                             leaf_q, true, true);
                    oxadel::wavelet::dequantize_subbands_f32(coefs_cr.data(), fcr.data(), bands_cr,
                                                             leaf_q, true, true);

                    oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fcb.data(),
                                                               bands_cb, alpha_cb);
                    oxadel::wavelet::apply_wavelet_cfl_inverse(fy.data(), bands_y, fcr.data(),
                                                               bands_cr, alpha_cr);

                    oxadel::wavelet::inverse_2d_f32(fy.data(), leaf.w, leaf.h, fy.data(), lvl_y);
                    oxadel::wavelet::inverse_2d_f32(fcb.data(), cw_leaf, ch_leaf, fcb.data(),
                                                    lvl_c);
                    oxadel::wavelet::inverse_2d_f32(fcr.data(), cw_leaf, ch_leaf, fcr.data(),
                                                    lvl_c);

                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        const size_t dst_start = static_cast<size_t>(ly0 + ly) * box_w + lx0;
                        for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                            const long v =
                                std::lround(fy[static_cast<size_t>(ly) * leaf.w + lx] + 128.0f);
                            y_plane[dst_start + lx] =
                                static_cast<uint8_t>(std::clamp<long>(v, 0L, 255L));
                        }
                    }

                    for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
                        const size_t dst_start = static_cast<size_t>(lcy0 + lcy) * box_cw + lcx0;
                        for (uint32_t lcx = 0; lcx < cw_leaf; ++lcx) {
                            const long vcb =
                                std::lround(fcb[static_cast<size_t>(lcy) * cw_leaf + lcx] + 128.0f);
                            const long vcr =
                                std::lround(fcr[static_cast<size_t>(lcy) * cw_leaf + lcx] + 128.0f);
                            cb_sub[dst_start + lcx] =
                                static_cast<uint8_t>(std::clamp<long>(vcb, 0L, 255L));
                            cr_sub[dst_start + lcx] =
                                static_cast<uint8_t>(std::clamp<long>(vcr, 0L, 255L));
                        }
                    }

                    if (h.channels == 4) {
                        std::vector<int16_t> inv_a(static_cast<size_t>(leaf.w) * leaf.h);
                        oxadel::wavelet::inverse_2d(coefs_a.data(), leaf.w, leaf.h, true,
                                                    inv_a.data(), lvl_y);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            const size_t dst_start = static_cast<size_t>(ly0 + ly) * box_w + lx0;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                alpha_plane[dst_start + lx] = static_cast<uint8_t>(
                                    std::clamp<int16_t>(inv_a[ly * leaf.w + lx], 0, 255));
                            }
                        }
                    }

                } else {
                    return;  // Palette, predictive, and raw tiles are restored directly to
                             // destination pixels
                }
            };

            run_decode_parallel(decode_leaf_ycbcr);

            oxadel::color::ycbcr420_to_rgb(y_plane.data(), cb_sub.data(), cr_sub.data(),
                                           h.channels == 4 ? alpha_plane.data() : nullptr, box_w,
                                           box_h, h.channels, pixel_buf, box_stride);

            // Restore exact palette, predictive, and raw tiles directly to destination pixels
            for (uint32_t idx : active_indices) {
                const auto& leaf = info.leaves[idx];
                const auto& pl = leaf_payloads[idx];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(ly0) * box_stride +
                                    static_cast<size_t>(lx0) * h.channels;

                if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile,
                                                              leaf.w, leaf.h, box_stride,
                                                              h.channels)) {
                        throw std::runtime_error("failed to decode palette tile in YCbCr420");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT ||
                           leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w,
                                                         leaf.h, box_stride, h.channels, 1)) {
                        throw std::runtime_error("failed to decode predictive tile in YCbCr420");
                    }
                } else if (leaf.codec == OXADEL_CODEC_RAW) {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in YCbCr420");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * box_stride,
                                    src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            }

        } else {
            // 8-bit Grayscale / Direct
            auto decode_leaf_gray = [&](size_t i) {
                const auto& leaf = info.leaves[i];
                const auto& pl = leaf_payloads[i];
                const uint32_t lx0 = leaf.x - bx0;
                const uint32_t ly0 = leaf.y - by0;
                uint8_t* dst_tile = pixel_buf + static_cast<size_t>(ly0) * box_stride +
                                    static_cast<size_t>(lx0) * h.channels;

                if (leaf.codec == OXADEL_CODEC_WAVELET) {
                    const unsigned lvl = calculate_levels(leaf.w, leaf.h, 5);
                    const bool rev = (h.flags & 1) != 0;
                    auto bands = oxadel::wavelet::compute_subband_layout(leaf.w, leaf.h, lvl);

                    std::vector<std::vector<oxadel::wavelet::SubbandRect>> all_bands = {bands};
                    std::vector<int32_t> coefs(static_cast<size_t>(leaf.w) * leaf.h);
                    std::vector<int32_t*> out_planes = {coefs.data()};

                    if (!oxadel::entropy::decode_wavelet_planes(pl.data(), pl.size(), all_bands,
                                                                out_planes, shared_cb_ptr,
                                                                precompiled_dec_cb_ptr)) {
                        throw std::runtime_error("failed to decode grayscale wavelet planes");
                    }
                    apply_target_layer_mask(coefs.data(), bands, opt.target_layer);

                    if (!rev) {
                        const uint8_t leaf_q =
                            (leaf.flags > 0 && leaf.flags <= 100) ? leaf.flags : h.quality;
                        std::vector<float> fgray(static_cast<size_t>(leaf.w) * leaf.h);
                        oxadel::wavelet::dequantize_subbands_f32(coefs.data(), fgray.data(), bands,
                                                                 leaf_q, false, false);
                        oxadel::wavelet::inverse_2d_f32(fgray.data(), leaf.w, leaf.h, fgray.data(),
                                                        lvl);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            uint8_t* dst_row = dst_tile + static_cast<size_t>(ly) * box_stride;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                const long v = std::lround(
                                    fgray[static_cast<size_t>(ly) * leaf.w + lx] + 128.0f);
                                dst_row[lx * h.channels] =
                                    static_cast<uint8_t>(std::clamp<long>(v, 0L, 255L));
                            }
                        }
                    } else {
                        std::vector<int16_t> inv(static_cast<size_t>(leaf.w) * leaf.h);
                        oxadel::wavelet::inverse_2d(coefs.data(), leaf.w, leaf.h, true, inv.data(),
                                                    lvl);
                        for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                            uint8_t* dst_row = dst_tile + static_cast<size_t>(ly) * box_stride;
                            for (uint32_t lx = 0; lx < leaf.w; ++lx) {
                                dst_row[lx * h.channels] = static_cast<uint8_t>(std::clamp<int16_t>(
                                    inv[static_cast<size_t>(ly) * leaf.w + lx] + 128, 0, 255));
                            }
                        }
                    }
                } else if (leaf.codec == OXADEL_CODEC_PALETTE) {
                    if (!oxadel::palette::decode_palette_tile(pl.data(), pl.size(), dst_tile,
                                                              leaf.w, leaf.h, box_stride,
                                                              h.channels)) {
                        throw std::runtime_error(
                            "failed to decode palette tile in direct/grayscale");
                    }
                } else if (leaf.codec == OXADEL_CODEC_INTRA_DCT ||
                           leaf.codec == OXADEL_CODEC_PREDICTIVE) {
                    if (!oxadel::predictive::decode_tile(pl.data(), pl.size(), dst_tile, leaf.w,
                                                         leaf.h, box_stride, h.channels, 1)) {
                        throw std::runtime_error(
                            "failed to decode predictive tile in direct/grayscale");
                    }
                } else {
                    const size_t row_bytes = static_cast<size_t>(leaf.w) * h.channels;
                    if (pl.size() < row_bytes * leaf.h) {
                        throw std::runtime_error("truncated raw tile payload in direct/grayscale");
                    }
                    const uint8_t* src = pl.data();
                    for (uint32_t ly = 0; ly < leaf.h; ++ly) {
                        std::memcpy(dst_tile + static_cast<size_t>(ly) * box_stride,
                                    src + static_cast<size_t>(ly) * row_bytes, row_bytes);
                    }
                }
            };
            run_decode_parallel(decode_leaf_gray);
        }
        check_cancel();

        // In-Loop Post-Processing for 8-bit lossy images (scoped to active box):
        if (bytes_per_sample == 1 && (h.flags & 1) == 0 && !active_indices.empty()) {
            std::vector<oxadel::core::LeafRecord> box_leaves;
            box_leaves.reserve(active_indices.size());
            bool any_wavelet = false;
            for (uint32_t idx : active_indices) {
                auto lf = info.leaves[idx];
                lf.x -= bx0;
                lf.y -= by0;
                if (lf.codec == OXADEL_CODEC_WAVELET) any_wavelet = true;
                box_leaves.push_back(lf);
            }
            if (opt.deblock != 0 || (h.flags & 2) != 0 || h.quality < 65) {
                oxadel::core::apply_deblock_filter(pixel_buf, box_w, box_h, h.channels, box_leaves,
                                                   h.quality);
            }
            if (any_wavelet && h.quality < 78) {
                oxadel::core::apply_epf_filter(pixel_buf, box_w, box_h, h.channels, box_leaves,
                                               h.quality, num_threads);
            }
        }

        // Crop union box down to exact ROI rectangle when use_roi != 0
        if (use_roi && (bx0 != roi_x || by0 != roi_y || box_w != roi_w || box_h != roi_h)) {
            const size_t roi_bytes = static_cast<size_t>(out_pixel_bytes_64);
            std::unique_ptr<uint8_t, decltype(&std::free)> roi_guard(
                static_cast<uint8_t*>(std::malloc(roi_bytes)), &std::free);
            if (!roi_guard) {
                set_status(&status, OXADEL_STATUS_RESOURCE_LIMIT,
                           "failed to allocate ROI pixel memory");
                return status;
            }
            const size_t px_bytes = static_cast<size_t>(h.channels) * bytes_per_sample;
            const size_t roi_row_bytes = static_cast<size_t>(roi_w) * px_bytes;
            const uint32_t crop_x = roi_x - bx0;
            const uint32_t crop_y = roi_y - by0;
            for (uint32_t y = 0; y < roi_h; ++y) {
                std::memcpy(roi_guard.get() + static_cast<size_t>(y) * roi_row_bytes,
                            pixel_buf + static_cast<size_t>(crop_y + y) * box_stride +
                                static_cast<size_t>(crop_x) * px_bytes,
                            roi_row_bytes);
            }
            out_image->pixels = roi_guard.release();
            out_image->pixel_bytes = roi_bytes;
        } else {
            out_image->pixels = pixel_buf_guard.release();
            out_image->pixel_bytes = pixel_bytes;
        }
        out_image->width = roi_w;
        out_image->height = roi_h;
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
        report_progress("complete", active_count, active_count);

    } catch (const CancelledError& e) {
        set_status(&status, OXADEL_STATUS_CANCELLED, e.what());
    } catch (const std::exception& e) {
        set_status(&status, OXADEL_STATUS_CORRUPT_DATA, e.what());
    }

    return status;
}

}  // extern "C"
