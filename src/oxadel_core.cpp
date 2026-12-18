/*
 * Oxadel Core Container & Tiling Engine Implementation
 */

#include "oxadel_core.hpp"

#include <atomic>

#include "oxadel_simd_avx2.hpp"
#if defined(OXADEL_ENABLE_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OXADEL_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define OXADEL_SSE2 1
#endif

namespace oxadel::core {

namespace {

inline uint16_t read16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read64(const uint8_t* p) {
    return static_cast<uint64_t>(read32(p)) | (static_cast<uint64_t>(read32(p + 4)) << 32);
}

inline void write16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

inline void write32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

inline void write64(uint8_t* p, uint64_t v) {
    write32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    write32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
}

}  // namespace

// crc32c() is implemented in src/oxadel_crc.cpp with runtime-dispatched
// ARMv8 CRC-32C / x86-64 SSE4.2 hardware acceleration and scalar fallback.

void build_quadtree(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree, uint32_t x,
                    uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile) {
    const bool split_w = (w > max_tile);
    const bool split_h = (h > max_tile);

    if (!split_w && !split_h) {
        tree.push_back(0);  // leaf node
        leaves.push_back({x, y, w, h});
        return;
    }

    if (split_w && split_h) {
        tree.push_back(3);  // 4-way quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;

        build_quadtree(leaves, tree, x, y, w1, h1, max_tile);
        build_quadtree(leaves, tree, x + w1, y, w2, h1, max_tile);
        build_quadtree(leaves, tree, x, y + h1, w1, h2, max_tile);
        build_quadtree(leaves, tree, x + w1, y + h1, w2, h2, max_tile);
    } else if (split_w) {
        tree.push_back(1);  // vertical split (left/right)
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        build_quadtree(leaves, tree, x, y, w1, h, max_tile);
        build_quadtree(leaves, tree, x + w1, y, w2, h, max_tile);
    } else {
        tree.push_back(2);  // horizontal split (top/bottom)
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        build_quadtree(leaves, tree, x, y, w, h1, max_tile);
        build_quadtree(leaves, tree, x, y + h1, w, h2, max_tile);
    }
}

void build_quadtree_adaptive(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree, uint32_t x,
                             uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile,
                             uint16_t min_tile, const uint8_t* img_data, uint32_t img_stride,
                             uint8_t channels) {
    if (!img_data) {
        build_quadtree(leaves, tree, x, y, w, h, max_tile);
        return;
    }

    // 1. Fast check if block is completely solid
    bool solid = true;
    const uint8_t* p0 =
        img_data + static_cast<size_t>(y) * img_stride + static_cast<size_t>(x) * channels;
    for (uint32_t ly = 0; ly < h; ++ly) {
        const uint8_t* row =
            img_data + static_cast<size_t>(y + ly) * img_stride + static_cast<size_t>(x) * channels;
        for (uint32_t lx = 0; lx < w; ++lx) {
            if (std::memcmp(row + static_cast<size_t>(lx) * channels, p0, channels) != 0) {
                solid = false;
                break;
            }
        }
        if (!solid) break;
    }

    if (solid) {
        // Solid tiles encode in 5 bytes regardless of size - never split them!
        tree.push_back(0);
        leaves.push_back({x, y, w, h});
        return;
    }

    const bool split_w = (w > max_tile);
    const bool split_h = (h > max_tile);

    if (!split_w && !split_h) {
        // Within max_tile. If min_tile >= max_tile or dimension <= min_tile, finish as leaf.
        if (min_tile >= max_tile || w <= min_tile || h <= min_tile) {
            tree.push_back(0);
            leaves.push_back({x, y, w, h});
            return;
        }

        // Subsampled variance check
        uint64_t sum = 0, sum_sq = 0, count = 0;
        const uint32_t step = 4;
        for (uint32_t ly = 0; ly < h; ly += step) {
            const uint8_t* row = img_data + static_cast<size_t>(y + ly) * img_stride +
                                 static_cast<size_t>(x) * channels;
            for (uint32_t lx = 0; lx < w; lx += step) {
                const uint32_t lum =
                    (channels >= 3) ? ((row[lx * channels] * 77 + row[lx * channels + 1] * 150 +
                                        row[lx * channels + 2] * 29) >>
                                       8)
                                    : row[lx * channels];
                sum += lum;
                sum_sq += lum * lum;
                count++;
            }
        }
        if (count > 0) {
            const double mean = static_cast<double>(sum) / count;
            const double var = (static_cast<double>(sum_sq) / count) - (mean * mean);
            // Wavelet transform compresses large smooth/textured tiles best.
            // Only split sub-max_tile blocks when there is extreme contrast/disparity (> 1500)
            if (var < 1500.0) {
                tree.push_back(0);
                leaves.push_back({x, y, w, h});
                return;
            }
        }
    }

    const bool can_split_w = split_w || (w > min_tile);
    const bool can_split_h = split_h || (h > min_tile);

    if (can_split_w && can_split_h) {
        tree.push_back(3);  // Quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;

        build_quadtree_adaptive(leaves, tree, x, y, w1, h1, max_tile, min_tile, img_data,
                                img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y, w2, h1, max_tile, min_tile, img_data,
                                img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x, y + h1, w1, h2, max_tile, min_tile, img_data,
                                img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y + h1, w2, h2, max_tile, min_tile, img_data,
                                img_stride, channels);
    } else if (can_split_w) {
        tree.push_back(1);  // Vertical split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        build_quadtree_adaptive(leaves, tree, x, y, w1, h, max_tile, min_tile, img_data, img_stride,
                                channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y, w2, h, max_tile, min_tile, img_data,
                                img_stride, channels);
    } else if (can_split_h) {
        tree.push_back(2);  // Horizontal split
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        build_quadtree_adaptive(leaves, tree, x, y, w, h1, max_tile, min_tile, img_data, img_stride,
                                channels);
        build_quadtree_adaptive(leaves, tree, x, y + h1, w, h2, max_tile, min_tile, img_data,
                                img_stride, channels);
    } else {
        tree.push_back(0);
        leaves.push_back({x, y, w, h});
    }
}

namespace {

void decode_tree_node(const uint8_t*& p, const uint8_t* end, uint32_t x, uint32_t y, uint32_t w,
                      uint32_t h, std::vector<QuadNode>& leaves) {
    if (p >= end) throw std::runtime_error("truncated quadtree bitstream");
    const uint8_t type = *p++;

    switch (type) {
        case 0:  // Leaf
            leaves.push_back({x, y, w, h});
            break;
        case 1: {  // Vertical split
            const uint32_t w1 = (w + 1) / 2;
            const uint32_t w2 = w - w1;
            decode_tree_node(p, end, x, y, w1, h, leaves);
            decode_tree_node(p, end, x + w1, y, w2, h, leaves);
            break;
        }
        case 2: {  // Horizontal split
            const uint32_t h1 = (h + 1) / 2;
            const uint32_t h2 = h - h1;
            decode_tree_node(p, end, x, y, w, h1, leaves);
            decode_tree_node(p, end, x, y + h1, w, h2, leaves);
            break;
        }
        case 3: {  // Quad split
            const uint32_t w1 = (w + 1) / 2;
            const uint32_t w2 = w - w1;
            const uint32_t h1 = (h + 1) / 2;
            const uint32_t h2 = h - h1;
            decode_tree_node(p, end, x, y, w1, h1, leaves);
            decode_tree_node(p, end, x + w1, y, w2, h1, leaves);
            decode_tree_node(p, end, x, y + h1, w1, h2, leaves);
            decode_tree_node(p, end, x + w1, y + h1, w2, h2, leaves);
            break;
        }
        default:
            throw std::runtime_error("invalid quadtree node type");
    }
}

}  // namespace

std::vector<QuadNode> deserialize_quadtree(const uint8_t* tree_data, size_t tree_size,
                                           uint32_t width, uint32_t height) {
    std::vector<QuadNode> leaves;
    if (!tree_data || tree_size == 0) {
        leaves.push_back({0, 0, width, height});
        return leaves;
    }
    const uint8_t* p = tree_data;
    const uint8_t* end = tree_data + tree_size;
    decode_tree_node(p, end, 0, 0, width, height, leaves);
    return leaves;
}

std::vector<uint8_t> write_header(const Header& h) {
    std::vector<uint8_t> buf(kHeaderSize, 0);

    // Oxadel container magic "OXAD"
    std::memcpy(buf.data(), "OXAD", 4);
    buf[4] = 1;  // version
    buf[5] = h.profile;
    buf[6] = h.color_space;
    buf[7] = h.depth;
    buf[8] = h.channels;
    buf[9] = h.flags;

    write32(buf.data() + 10, h.width);
    write32(buf.data() + 14, h.height);
    write16(buf.data() + 18, h.max_tile);
    buf[20] = h.quality;

    write32(buf.data() + 21, h.leaf_count);
    write32(buf.data() + 25, h.metadata_len);
    write32(buf.data() + 29, h.tree_len);
    write32(buf.data() + 33, h.shared_table_len);
    write64(buf.data() + 37, h.payload_len);

    std::memcpy(buf.data() + 45, h.reserved, 15);

    // Header CRC-32C over first 60 bytes
    const uint32_t crc = crc32c(buf.data(), 60);
    write32(buf.data() + 60, crc);

    return buf;
}

Header read_header(const uint8_t* data, size_t size) {
    if (!data || size < kHeaderSize) {
        throw std::runtime_error("Oxadel header truncated");
    }

    if (std::memcmp(data, "OXAD", 4) != 0) {
        throw std::runtime_error("not a valid Oxadel container");
    }

    // Verify header CRC-32C
    const uint32_t expected_crc = read32(data + 60);
    const uint32_t computed_crc = crc32c(data, 60);
    if (expected_crc != computed_crc) {
        throw std::runtime_error("Oxadel header CRC32C mismatch (corrupted header)");
    }

    Header h{};
    std::memcpy(h.magic, data, 4);
    h.version = data[4];
    h.profile = data[5];
    h.color_space = data[6];
    h.depth = data[7];
    h.channels = data[8];
    h.flags = data[9];

    h.width = read32(data + 10);
    h.height = read32(data + 14);
    h.max_tile = read16(data + 18);
    h.quality = data[20];

    h.leaf_count = read32(data + 21);
    h.metadata_len = read32(data + 25);
    h.tree_len = read32(data + 29);
    h.shared_table_len = read32(data + 33);
    h.payload_len = read64(data + 37);

    std::memcpy(h.reserved, data + 45, 15);
    h.header_crc32c = expected_crc;

    // Structural sanity bounds
    if (h.version != 1) throw std::runtime_error("unsupported Oxadel version");
    if (!h.width || !h.height || !h.channels || h.channels > 4) {
        throw std::runtime_error("invalid image dimensions or channels");
    }
    if (h.depth != 8 && h.depth != 10 && h.depth != 12 && h.depth != 16) {
        throw std::runtime_error("invalid bit depth");
    }
    if (h.color_space > OXADEL_COLOR_XYB) {
        throw std::runtime_error("invalid color space");
    }
    if (h.quality < 1 || h.quality > 100) {
        throw std::runtime_error("invalid quality value");
    }
    if (h.max_tile < 16 || h.max_tile > 4096) {
        throw std::runtime_error("invalid max_tile");
    }
    if (h.leaf_count > kMaxLeaves) {
        throw std::runtime_error("leaf count exceeds safety limit");
    }

    return h;
}

ContainerInfo parse_container(const uint8_t* data, size_t size) {
    Header h = read_header(data, size);

    auto checked_advance = [size](uint64_t cur, uint64_t delta) -> uint64_t {
        if (delta > size || cur > size - delta) {
            throw std::runtime_error("Oxadel container payload truncated or section overflow");
        }
        return cur + delta;
    };

    const uint64_t meta_start = kHeaderSize;
    const uint64_t tree_start = checked_advance(meta_start, h.metadata_len);
    const uint64_t shared_start = checked_advance(tree_start, h.tree_len);
    const uint64_t table_start = checked_advance(shared_start, h.shared_table_len);
    const uint64_t records_bytes = static_cast<uint64_t>(h.leaf_count) * kRecordSize;
    const uint64_t payload_start = checked_advance(table_start, records_bytes);
    (void)checked_advance(payload_start, h.payload_len);

    ContainerInfo info;
    info.header = h;

    if (h.metadata_len > 0) {
        info.metadata.assign(reinterpret_cast<const char*>(data + meta_start), h.metadata_len);
    }
    if (h.tree_len > 0) {
        info.split_tree.assign(data + tree_start, data + tree_start + h.tree_len);
    }
    if (h.shared_table_len > 0) {
        info.shared_table.assign(data + shared_start, data + shared_start + h.shared_table_len);
    }

    info.leaves.resize(h.leaf_count);
    for (uint32_t i = 0; i < h.leaf_count; ++i) {
        const uint8_t* r_ptr = data + table_start + static_cast<uint64_t>(i) * kRecordSize;
        auto& lf = info.leaves[i];

        lf.x = read32(r_ptr);
        lf.y = read32(r_ptr + 4);
        lf.w = read32(r_ptr + 8);
        lf.h = read32(r_ptr + 12);
        lf.codec = r_ptr[16];
        lf.flags = r_ptr[17];
        lf.reserved = read16(r_ptr + 18);
        lf.offset = read64(r_ptr + 20);
        lf.packed_size = read32(r_ptr + 28);
        lf.crc32c = read32(r_ptr + 32);

        if (lf.w == 0 || lf.h == 0 || lf.x >= h.width || lf.y >= h.height ||
            lf.w > h.width - lf.x || lf.h > h.height - lf.y) {
            throw std::runtime_error("leaf record geometry out of image bounds");
        }
        if (lf.offset > h.payload_len || lf.packed_size > h.payload_len - lf.offset) {
            throw std::runtime_error("leaf record payload bounds overflow");
        }
    }

    return info;
}

bool walk_quadtree(const uint8_t* tree, size_t tree_len, size_t& pos, uint32_t x, uint32_t y,
                   uint32_t w, uint32_t h, uint16_t max_tile, std::vector<QuadNode>& leaves,
                   uint32_t expected_count) {
    if (!tree || pos >= tree_len) return false;
    const uint8_t tag = tree[pos++];

    if (tag == 0) {
        if (leaves.size() >= expected_count) return false;
        leaves.push_back({x, y, w, h});
        return true;
    }
    if (tag == 1) {  // vertical split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        return walk_quadtree(tree, tree_len, pos, x, y, w1, h, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y, w2, h, max_tile, leaves,
                             expected_count);
    }
    if (tag == 2) {  // horizontal split
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        return walk_quadtree(tree, tree_len, pos, x, y, w, h1, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x, y + h1, w, h2, max_tile, leaves,
                             expected_count);
    }
    if (tag == 3) {  // quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        return walk_quadtree(tree, tree_len, pos, x, y, w1, h1, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y, w2, h1, max_tile, leaves,
                             expected_count) &&
               walk_quadtree(tree, tree_len, pos, x, y + h1, w1, h2, max_tile, leaves,
                             expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y + h1, w2, h2, max_tile, leaves,
                             expected_count);
    }
    return false;
}

FormatType detect_format(const uint8_t* data, size_t size) {
    if (!data || size < 4) return FORMAT_UNKNOWN;
    if (std::memcmp(data, "OXAD", 4) == 0) return FORMAT_OXAD;
    return FORMAT_UNKNOWN;
}

namespace {

inline void deblock_vertical_seam(uint8_t* pixels, uint32_t width, uint8_t channels,
                                  uint8_t active_ch, uint32_t bx, uint32_t y_start, uint32_t y_end,
                                  int32_t thresh, int32_t max_tc) {
    if (bx < 2 || bx + 1 >= width) return;
    for (uint32_t y = y_start; y < y_end; ++y) {
        uint8_t* row = pixels + (static_cast<size_t>(y) * width + bx) * channels;
        for (uint8_t c = 0; c < active_ch; ++c) {
            const int32_t p1 = row[-2 * static_cast<ptrdiff_t>(channels) + c];
            const int32_t p0 = row[-1 * static_cast<ptrdiff_t>(channels) + c];
            const int32_t q0 = row[0 * static_cast<ptrdiff_t>(channels) + c];
            const int32_t q1 = row[1 * static_cast<ptrdiff_t>(channels) + c];

            const int32_t d = q0 - p0;
            if (std::abs(d) < thresh && std::abs(p1 - p0) < thresh / 2 &&
                std::abs(q1 - q0) < thresh / 2) {
                const int32_t delta = std::clamp(d / 4, -max_tc, max_tc);
                row[-1 * static_cast<ptrdiff_t>(channels) + c] =
                    static_cast<uint8_t>(std::clamp(p0 + delta, 0, 255));
                row[0 * static_cast<ptrdiff_t>(channels) + c] =
                    static_cast<uint8_t>(std::clamp(q0 - delta, 0, 255));
            }
        }
    }
}

inline void deblock_horizontal_seam(uint8_t* pixels, uint32_t width, uint32_t height,
                                    uint8_t channels, uint8_t active_ch, uint32_t by,
                                    uint32_t x_start, uint32_t x_end, int32_t thresh,
                                    int32_t max_tc) {
    if (by < 2 || by + 1 >= height) return;
    for (uint32_t x = x_start; x < x_end; ++x) {
        uint8_t* col_top1 = pixels + (static_cast<size_t>(by - 2) * width + x) * channels;
        uint8_t* col_top0 = pixels + (static_cast<size_t>(by - 1) * width + x) * channels;
        uint8_t* col_bot0 = pixels + (static_cast<size_t>(by) * width + x) * channels;
        uint8_t* col_bot1 = pixels + (static_cast<size_t>(by + 1) * width + x) * channels;

        for (uint8_t c = 0; c < active_ch; ++c) {
            const int32_t p1 = col_top1[c];
            const int32_t p0 = col_top0[c];
            const int32_t q0 = col_bot0[c];
            const int32_t q1 = col_bot1[c];

            const int32_t d = q0 - p0;
            if (std::abs(d) < thresh && std::abs(p1 - p0) < thresh / 2 &&
                std::abs(q1 - q0) < thresh / 2) {
                const int32_t delta = std::clamp(d / 4, -max_tc, max_tc);
                col_top0[c] = static_cast<uint8_t>(std::clamp(p0 + delta, 0, 255));
                col_bot0[c] = static_cast<uint8_t>(std::clamp(q0 - delta, 0, 255));
            }
        }
    }
}

}  // namespace

void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          uint16_t max_tile, uint8_t quality) {
    if (!pixels || quality >= 75 || width < 4 || height < 4 || max_tile < 16 || channels == 0)
        return;

    const int32_t thresh = 12 + (100 - quality) / 3;
    const int32_t max_tc = std::max(1, (100 - quality) / 8);
    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);

    for (uint32_t bx = max_tile; bx + 1 < width; bx += max_tile) {
        deblock_vertical_seam(pixels, width, channels, active_ch, bx, 0, height, thresh, max_tc);
    }
    for (uint32_t by = max_tile; by + 1 < height; by += max_tile) {
        deblock_horizontal_seam(pixels, width, height, channels, active_ch, by, 0, width, thresh,
                                max_tc);
    }
}

void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          const std::vector<LeafRecord>& leaves, uint8_t quality) {
    if (!pixels || quality >= 75 || width < 4 || height < 4 || channels == 0 || leaves.size() <= 1)
        return;

    const int32_t thresh = 12 + (100 - quality) / 3;
    const int32_t max_tc = std::max(1, (100 - quality) / 8);
    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);

    // Every internal seam between tiles is the left edge (leaf.x > 0) or top edge (leaf.y > 0)
    // of a leaf, so iterating over leaf left/top edges filters each actual tile seam once.
    for (const auto& leaf : leaves) {
        const uint32_t y_end = std::min(height, leaf.y + leaf.h);
        const uint32_t x_end = std::min(width, leaf.x + leaf.w);
        if (leaf.x >= 2 && leaf.x + 1 < width) {
            deblock_vertical_seam(pixels, width, channels, active_ch, leaf.x, leaf.y, y_end, thresh,
                                  max_tc);
        }
        if (leaf.y >= 2 && leaf.y + 1 < height) {
            deblock_horizontal_seam(pixels, width, height, channels, active_ch, leaf.y, leaf.x,
                                    x_end, thresh, max_tc);
        }
    }
}

namespace {

inline void epf_filter_span(uint8_t* dst_row, const uint8_t* up_row, const uint8_t* mid_row,
                            const uint8_t* next_row, uint32_t x_start, uint32_t x_end,
                            uint8_t channels, uint8_t active_ch, int32_t sigma, int32_t center_w,
                            const uint32_t* rcp_lut) {
    uint32_t x = x_start;
#if defined(OXADEL_NEON)
    if (channels == 3) {
        const int16x8_t v_sigma = vdupq_n_s16(static_cast<int16_t>(sigma));
        const int16x8_t v_cw = vdupq_n_s16(static_cast<int16_t>(center_w));
        const int16x8_t v_zero = vdupq_n_s16(0);
        const float32x4_t v_one = vdupq_n_f32(1.0f);

        auto edge_diff_rgb_neon = [](const uint8x8x3_t& pn, const uint8x8x3_t& pc) -> int16x8_t {
            const uint16x8_t dr = vabdl_u8(pn.val[0], pc.val[0]);
            const uint16x8_t dg = vabdl_u8(pn.val[1], pc.val[1]);
            const uint16x8_t db = vabdl_u8(pn.val[2], pc.val[2]);
            const uint16x8_t sum = vaddq_u16(vaddq_u16(dr, db), vshlq_n_u16(dg, 1));
            return vreinterpretq_s16_u16(vshrq_n_u16(sum, 2));
        };

        for (; x + 8 <= x_end; x += 8) {
            const size_t off = static_cast<size_t>(x) * 3;
            const uint8x8x3_t pc = vld3_u8(mid_row + off);
            const uint8x8x3_t pl = vld3_u8(mid_row + off - 3);
            const uint8x8x3_t pr = vld3_u8(mid_row + off + 3);
            const uint8x8x3_t pu = vld3_u8(up_row + off);
            const uint8x8x3_t pd = vld3_u8(next_row + off);

            const int16x8_t wl = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pl, pc)), v_zero);
            const int16x8_t wr = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pr, pc)), v_zero);
            const int16x8_t wu = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pu, pc)), v_zero);
            const int16x8_t wd = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pd, pc)), v_zero);

            const int16x8_t wsum_v =
                vaddq_s16(v_cw, vaddq_s16(vaddq_s16(wl, wr), vaddq_s16(wu, wd)));
            const float32x4_t inv_lo =
                vdivq_f32(v_one, vcvtq_f32_s32(vmovl_s16(vget_low_s16(wsum_v))));
            const float32x4_t inv_hi =
                vdivq_f32(v_one, vcvtq_f32_s32(vmovl_s16(vget_high_s16(wsum_v))));

            uint8x8x3_t out;
            for (int c = 0; c < 3; ++c) {
                const int16x8_t cc = vreinterpretq_s16_u16(vmovl_u8(pc.val[c]));
                const int16x8_t cl = vreinterpretq_s16_u16(vmovl_u8(pl.val[c]));
                const int16x8_t cr = vreinterpretq_s16_u16(vmovl_u8(pr.val[c]));
                const int16x8_t cu = vreinterpretq_s16_u16(vmovl_u8(pu.val[c]));
                const int16x8_t cd = vreinterpretq_s16_u16(vmovl_u8(pd.val[c]));

                int32x4_t acc_lo =
                    vmlal_s16(vmlal_s16(vmull_s16(vget_low_s16(v_cw), vget_low_s16(cc)),
                                        vget_low_s16(wl), vget_low_s16(cl)),
                              vget_low_s16(wr), vget_low_s16(cr));
                acc_lo = vmlal_s16(vmlal_s16(acc_lo, vget_low_s16(wu), vget_low_s16(cu)),
                                   vget_low_s16(wd), vget_low_s16(cd));

                int32x4_t acc_hi =
                    vmlal_s16(vmlal_s16(vmull_s16(vget_high_s16(v_cw), vget_high_s16(cc)),
                                        vget_high_s16(wl), vget_high_s16(cl)),
                              vget_high_s16(wr), vget_high_s16(cr));
                acc_hi = vmlal_s16(vmlal_s16(acc_hi, vget_high_s16(wu), vget_high_s16(cu)),
                                   vget_high_s16(wd), vget_high_s16(cd));

                const int32x4_t res_lo = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(acc_lo), inv_lo));
                const int32x4_t res_hi = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(acc_hi), inv_hi));
                const int16x8_t res16 = vcombine_s16(vqmovn_s32(res_lo), vqmovn_s32(res_hi));
                out.val[c] = vqmovun_s16(res16);
            }
            vst3_u8(dst_row + off, out);
        }
    }
#elif defined(OXADEL_SSE2)
    if (channels == 3) {
#if defined(OXADEL_ENABLE_AVX2)
        if (x + 16 <= x_end && oxadel::simd::has_avx2()) {
            x = oxadel::simd::epf_filter_span_rgb_avx2(dst_row, up_row, mid_row, next_row, x, x_end,
                                                       sigma, center_w);
        }
#endif
        const __m128i v_sigma = _mm_set1_epi16(static_cast<int16_t>(sigma));
        const __m128i v_cw = _mm_set1_epi16(static_cast<int16_t>(center_w));
        const __m128i v_zero = _mm_setzero_si128();
        const __m128 v_one = _mm_set1_ps(1.0f);

        auto abs_diff_s16 = [](__m128i a, __m128i b) -> __m128i {
            return _mm_sub_epi16(_mm_max_epi16(a, b), _mm_min_epi16(a, b));
        };
        auto edge_weight = [&](__m128i nr, __m128i ng, __m128i nb, __m128i cr, __m128i cg,
                               __m128i cb) -> __m128i {
            const __m128i dr = abs_diff_s16(nr, cr);
            const __m128i dg = abs_diff_s16(ng, cg);
            const __m128i db = abs_diff_s16(nb, cb);
            const __m128i sum = _mm_add_epi16(_mm_add_epi16(dr, db), _mm_slli_epi16(dg, 1));
            const __m128i d = _mm_srai_epi16(sum, 2);
            return _mm_max_epi16(_mm_sub_epi16(v_sigma, d), v_zero);
        };

        alignas(16) int16_t mr[10], mg[10], mb[10];
        alignas(16) int16_t ur[8], ug[8], ub[8];
        alignas(16) int16_t dr_arr[8], dg_arr[8], db_arr[8];
        alignas(16) uint8_t out_r[16], out_g[16], out_b[16];

        for (; x + 8 <= x_end; x += 8) {
            const uint8_t* pm = mid_row + static_cast<size_t>(x - 1) * 3;
            for (int k = 0; k < 10; ++k) {
                mr[k] = pm[k * 3 + 0];
                mg[k] = pm[k * 3 + 1];
                mb[k] = pm[k * 3 + 2];
            }
            const uint8_t* pu_p = up_row + static_cast<size_t>(x) * 3;
            const uint8_t* pd_p = next_row + static_cast<size_t>(x) * 3;
            for (int k = 0; k < 8; ++k) {
                ur[k] = pu_p[k * 3 + 0];
                ug[k] = pu_p[k * 3 + 1];
                ub[k] = pu_p[k * 3 + 2];
                dr_arr[k] = pd_p[k * 3 + 0];
                dg_arr[k] = pd_p[k * 3 + 1];
                db_arr[k] = pd_p[k * 3 + 2];
            }

            const __m128i cr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mr + 1));
            const __m128i cg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mg + 1));
            const __m128i cb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mb + 1));
            const __m128i lr = _mm_load_si128(reinterpret_cast<const __m128i*>(mr));
            const __m128i lg = _mm_load_si128(reinterpret_cast<const __m128i*>(mg));
            const __m128i lb = _mm_load_si128(reinterpret_cast<const __m128i*>(mb));
            const __m128i rr = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mr + 2));
            const __m128i rg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mg + 2));
            const __m128i rb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mb + 2));
            const __m128i vur = _mm_load_si128(reinterpret_cast<const __m128i*>(ur));
            const __m128i vug = _mm_load_si128(reinterpret_cast<const __m128i*>(ug));
            const __m128i vub = _mm_load_si128(reinterpret_cast<const __m128i*>(ub));
            const __m128i vdr = _mm_load_si128(reinterpret_cast<const __m128i*>(dr_arr));
            const __m128i vdg = _mm_load_si128(reinterpret_cast<const __m128i*>(dg_arr));
            const __m128i vdb = _mm_load_si128(reinterpret_cast<const __m128i*>(db_arr));

            const __m128i wl = edge_weight(lr, lg, lb, cr, cg, cb);
            const __m128i wr = edge_weight(rr, rg, rb, cr, cg, cb);
            const __m128i wu = edge_weight(vur, vug, vub, cr, cg, cb);
            const __m128i wd = edge_weight(vdr, vdg, vdb, cr, cg, cb);

            const __m128i wsum =
                _mm_add_epi16(v_cw, _mm_add_epi16(_mm_add_epi16(wl, wr), _mm_add_epi16(wu, wd)));
            const __m128 inv_lo =
                _mm_div_ps(v_one, _mm_cvtepi32_ps(_mm_unpacklo_epi16(wsum, v_zero)));
            const __m128 inv_hi =
                _mm_div_ps(v_one, _mm_cvtepi32_ps(_mm_unpackhi_epi16(wsum, v_zero)));

            auto blend_ch = [&](__m128i vc, __m128i vl, __m128i vr, __m128i vu, __m128i vd,
                                uint8_t* dst_buf) {
                // sigma <= 32 => wsum <= 256 => acc <= 255*256 = 65280 <= 65535 (fits exact uint16)
                __m128i acc = _mm_mullo_epi16(v_cw, vc);
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(wl, vl));
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(wr, vr));
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(wu, vu));
                acc = _mm_add_epi16(acc, _mm_mullo_epi16(wd, vd));
                const __m128i r_lo = _mm_cvtps_epi32(
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(acc, v_zero)), inv_lo));
                const __m128i r_hi = _mm_cvtps_epi32(
                    _mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(acc, v_zero)), inv_hi));
                const __m128i packed = _mm_packus_epi16(_mm_packs_epi32(r_lo, r_hi), v_zero);
                _mm_store_si128(reinterpret_cast<__m128i*>(dst_buf), packed);
            };

            blend_ch(cr, lr, rr, vur, vdr, out_r);
            blend_ch(cg, lg, rg, vug, vdg, out_g);
            blend_ch(cb, lb, rb, vub, vdb, out_b);

            uint8_t* dst_p = dst_row + static_cast<size_t>(x) * 3;
            for (int k = 0; k < 8; ++k) {
                dst_p[k * 3 + 0] = out_r[k];
                dst_p[k * 3 + 1] = out_g[k];
                dst_p[k * 3 + 2] = out_b[k];
            }
        }
    }
#endif
    for (; x < x_end; ++x) {
        const size_t off = static_cast<size_t>(x) * channels;
        const uint8_t* pc = mid_row + off;
        const uint8_t* pl = pc - channels;
        const uint8_t* pr = pc + channels;
        const uint8_t* pu = up_row + off;
        const uint8_t* pd = next_row + off;

        auto edge_diff = [&](const uint8_t* pn) -> int32_t {
            if (active_ch >= 3) {
                const int32_t dr = std::abs(static_cast<int32_t>(pn[0]) - pc[0]);
                const int32_t dg = std::abs(static_cast<int32_t>(pn[1]) - pc[1]);
                const int32_t db = std::abs(static_cast<int32_t>(pn[2]) - pc[2]);
                return (dr + (dg << 1) + db) >> 2;
            }
            return std::abs(static_cast<int32_t>(pn[0]) - pc[0]);
        };

        const int32_t dl = edge_diff(pl);
        const int32_t dr = edge_diff(pr);
        const int32_t du = edge_diff(pu);
        const int32_t dd = edge_diff(pd);

        const int32_t wl = (dl < sigma) ? (sigma - dl) : 0;
        const int32_t wr = (dr < sigma) ? (sigma - dr) : 0;
        const int32_t wu = (du < sigma) ? (sigma - du) : 0;
        const int32_t wd = (dd < sigma) ? (sigma - dd) : 0;
        const int32_t wsum = center_w + wl + wr + wu + wd;
        if (wsum == center_w) continue;

        const int32_t half = wsum >> 1;
        const uint64_t rcp = rcp_lut[wsum];
        for (uint8_t c = 0; c < active_ch; ++c) {
            const int32_t acc =
                center_w * pc[c] + wl * pl[c] + wr * pr[c] + wu * pu[c] + wd * pd[c];
            dst_row[off + c] =
                static_cast<uint8_t>((static_cast<uint64_t>(acc + half) * rcp) >> 28);
        }
    }
}

}  // namespace

void apply_epf_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                      const std::vector<LeafRecord>& leaves, uint8_t quality, uint32_t threads) {
    // Edge-Preserving Loop Filter: active at low-to-mid lossy qualities (Q < 72) on wavelet tiles
    // only
    if (!pixels || quality >= 72 || width < 3 || height < 3 || channels == 0 || leaves.empty())
        return;

    const double t = (100.0 - static_cast<double>(quality)) / 100.0;
    const double base_step = 1.35 + 56.0 * std::pow(t, 1.85);
    const double fade = std::min(1.0, (72.0 - static_cast<double>(quality)) / 24.0);
    const int32_t sigma =
        std::min<int32_t>(32, static_cast<int32_t>(std::lround(base_step * 0.55 * fade)));
    if (sigma < 3) return;

    bool all_wavelet = true;
    bool any_wavelet = false;
    for (const auto& leaf : leaves) {
        if (leaf.codec == OXADEL_CODEC_WAVELET)
            any_wavelet = true;
        else
            all_wavelet = false;
    }
    if (!any_wavelet) return;

    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);
    const size_t row_bytes = static_cast<size_t>(width) * channels;
    const int32_t center_w = sigma * 4;  // Preserve subtle micro-detail while damping ringing
    const int32_t max_wsum = center_w + 4 * sigma;

    // Precompute exact 28-bit reciprocals for scalar/tail path
    std::vector<uint32_t> rcp_lut(static_cast<size_t>(max_wsum) + 1u, 0u);
    for (int32_t w = center_w; w <= max_wsum; ++w) {
        rcp_lut[w] = static_cast<uint32_t>(((1ULL << 28) + static_cast<uint64_t>(w) - 1ULL) /
                                           static_cast<uint64_t>(w));
    }

    // Partition interior rows [1, height - 1) into fixed deterministic strips so output
    // is 100% bit-identical regardless of thread count.
    static constexpr uint32_t kStripH = 128;
    const uint32_t interior_h = height - 2u;
    const uint32_t num_strips = (interior_h + kStripH - 1u) / kStripH;

    // Pre-snapshot the 1-row top and bottom boundary of every strip before writing pixels
    std::vector<std::vector<uint8_t>> strip_top(num_strips);
    std::vector<std::vector<uint8_t>> strip_bot(num_strips);
    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint32_t sy0 = 1u + s * kStripH;
        const uint32_t sy1 = std::min<uint32_t>(height - 1u, sy0 + kStripH);
        strip_top[s].assign(pixels + static_cast<size_t>(sy0 - 1u) * row_bytes,
                            pixels + static_cast<size_t>(sy0) * row_bytes);
        strip_bot[s].assign(pixels + static_cast<size_t>(sy1) * row_bytes,
                            pixels + static_cast<size_t>(sy1 + 1u) * row_bytes);
    }

    auto process_strip = [&](uint32_t s) {
        const uint32_t sy0 = 1u + s * kStripH;
        const uint32_t sy1 = std::min<uint32_t>(height - 1u, sy0 + kStripH);

        std::vector<const LeafRecord*> strip_leaves;
        if (!all_wavelet) {
            for (const auto& leaf : leaves) {
                if (leaf.codec != OXADEL_CODEC_WAVELET) continue;
                const uint32_t ly0 = std::max<uint32_t>(1u, leaf.y);
                const uint32_t ly1 = std::min<uint32_t>(height - 1u, leaf.y + leaf.h);
                if (ly1 > sy0 && ly0 < sy1) {
                    strip_leaves.push_back(&leaf);
                }
            }
            if (strip_leaves.empty()) return;
        }

        std::vector<uint8_t> prev_orig = strip_top[s];
        std::vector<uint8_t> cur_orig(row_bytes);

        for (uint32_t y = sy0; y < sy1; ++y) {
            uint8_t* dst_row = pixels + static_cast<size_t>(y) * row_bytes;
            const uint8_t* next_row = (y + 1u == sy1)
                                          ? strip_bot[s].data()
                                          : (pixels + static_cast<size_t>(y + 1u) * row_bytes);
            std::memcpy(cur_orig.data(), dst_row, row_bytes);

            const uint8_t* up_row = prev_orig.data();
            const uint8_t* mid_row = cur_orig.data();

            if (all_wavelet) {
                epf_filter_span(dst_row, up_row, mid_row, next_row, 1u, width - 1u, channels,
                                active_ch, sigma, center_w, rcp_lut.data());
            } else {
                for (const LeafRecord* leaf : strip_leaves) {
                    if (y < leaf->y || y >= leaf->y + leaf->h) continue;
                    const uint32_t x_start = std::max<uint32_t>(1u, leaf->x);
                    const uint32_t x_end = std::min<uint32_t>(width - 1u, leaf->x + leaf->w);
                    if (x_start < x_end) {
                        epf_filter_span(dst_row, up_row, mid_row, next_row, x_start, x_end,
                                        channels, active_ch, sigma, center_w, rcp_lut.data());
                    }
                }
            }
            prev_orig.swap(cur_orig);
        }
    };

    const uint32_t actual_threads = std::min(std::max(1u, threads), num_strips);
    if (actual_threads <= 1) {
        for (uint32_t s = 0; s < num_strips; ++s) process_strip(s);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(actual_threads);
        for (uint32_t tid = 0; tid < actual_threads; ++tid) {
            const uint32_t s0 = (num_strips * tid) / actual_threads;
            const uint32_t s1 = (num_strips * (tid + 1)) / actual_threads;
            workers.emplace_back([&, s0, s1]() {
                for (uint32_t s = s0; s < s1; ++s) process_strip(s);
            });
        }
        for (auto& w : workers)
            if (w.joinable()) w.join();
    }
}

}  // namespace oxadel::core

namespace oxadel::simd {

namespace {

std::atomic<int> g_avx2_override{-1};

bool detect_avx2_hw() {
#if defined(OXADEL_ENABLE_AVX2)
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

}  // namespace

bool has_avx2() {
    static const bool hw = detect_avx2_hw();
    const int ov = g_avx2_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov > 0) return hw;
    return hw;
}

void set_avx2_override(int mode) { g_avx2_override.store(mode, std::memory_order_relaxed); }

}  // namespace oxadel::simd
