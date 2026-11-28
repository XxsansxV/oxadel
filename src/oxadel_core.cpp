/*
 * Oxadel Core Container & Tiling Engine Implementation
 */

#include "oxadel_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define OXADEL_NEON 1
#endif

namespace oxadel::core {

namespace {

inline uint16_t read16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
          (static_cast<uint32_t>(p[1]) << 8) |
          (static_cast<uint32_t>(p[2]) << 16) |
          (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read64(const uint8_t* p) {
    return static_cast<uint64_t>(read32(p)) |
          (static_cast<uint64_t>(read32(p + 4)) << 32);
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

} // namespace

// crc32c() is implemented in src/oxadel_crc.cpp with runtime-dispatched
// ARMv8 CRC-32C / x86-64 SSE4.2 hardware acceleration and scalar fallback.

void build_quadtree(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree,
                    uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile) {
    const bool split_w = (w > max_tile);
    const bool split_h = (h > max_tile);

    if (!split_w && !split_h) {
        tree.push_back(0); // leaf node
        leaves.push_back({x, y, w, h});
        return;
    }

    if (split_w && split_h) {
        tree.push_back(3); // 4-way quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;

        build_quadtree(leaves, tree, x,      y,      w1, h1, max_tile);
        build_quadtree(leaves, tree, x + w1, y,      w2, h1, max_tile);
        build_quadtree(leaves, tree, x,      y + h1, w1, h2, max_tile);
        build_quadtree(leaves, tree, x + w1, y + h1, w2, h2, max_tile);
    } else if (split_w) {
        tree.push_back(1); // vertical split (left/right)
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        build_quadtree(leaves, tree, x,      y, w1, h, max_tile);
        build_quadtree(leaves, tree, x + w1, y, w2, h, max_tile);
    } else {
        tree.push_back(2); // horizontal split (top/bottom)
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        build_quadtree(leaves, tree, x, y,      w, h1, max_tile);
        build_quadtree(leaves, tree, x, y + h1, w, h2, max_tile);
    }
}

void build_quadtree_adaptive(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree,
                             uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                             uint16_t max_tile, uint16_t min_tile,
                             const uint8_t* img_data, uint32_t img_stride, uint8_t channels) {
    if (!img_data) {
        build_quadtree(leaves, tree, x, y, w, h, max_tile);
        return;
    }

    // 1. Fast check if block is completely solid
    bool solid = true;
    const uint8_t* p0 = img_data + static_cast<size_t>(y) * img_stride + static_cast<size_t>(x) * channels;
    for (uint32_t ly = 0; ly < h; ++ly) {
        const uint8_t* row = img_data + static_cast<size_t>(y + ly) * img_stride + static_cast<size_t>(x) * channels;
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
            const uint8_t* row = img_data + static_cast<size_t>(y + ly) * img_stride + static_cast<size_t>(x) * channels;
            for (uint32_t lx = 0; lx < w; lx += step) {
                const uint32_t lum = (channels >= 3)
                    ? ((row[lx * channels] * 77 + row[lx * channels + 1] * 150 + row[lx * channels + 2] * 29) >> 8)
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
        tree.push_back(3); // Quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;

        build_quadtree_adaptive(leaves, tree, x,      y,      w1, h1, max_tile, min_tile, img_data, img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y,      w2, h1, max_tile, min_tile, img_data, img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x,      y + h1, w1, h2, max_tile, min_tile, img_data, img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y + h1, w2, h2, max_tile, min_tile, img_data, img_stride, channels);
    } else if (can_split_w) {
        tree.push_back(1); // Vertical split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        build_quadtree_adaptive(leaves, tree, x,      y, w1, h, max_tile, min_tile, img_data, img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x + w1, y, w2, h, max_tile, min_tile, img_data, img_stride, channels);
    } else if (can_split_h) {
        tree.push_back(2); // Horizontal split
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        build_quadtree_adaptive(leaves, tree, x, y,      w, h1, max_tile, min_tile, img_data, img_stride, channels);
        build_quadtree_adaptive(leaves, tree, x, y + h1, w, h2, max_tile, min_tile, img_data, img_stride, channels);
    } else {
        tree.push_back(0);
        leaves.push_back({x, y, w, h});
    }
}

namespace {

void decode_tree_node(const uint8_t*& p, const uint8_t* end,
                      uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                      std::vector<QuadNode>& leaves) {
    if (p >= end) throw std::runtime_error("truncated quadtree bitstream");
    const uint8_t type = *p++;

    switch (type) {
        case 0: // Leaf
            leaves.push_back({x, y, w, h});
            break;
        case 1: { // Vertical split
            const uint32_t w1 = (w + 1) / 2;
            const uint32_t w2 = w - w1;
            decode_tree_node(p, end, x,      y, w1, h, leaves);
            decode_tree_node(p, end, x + w1, y, w2, h, leaves);
            break;
        }
        case 2: { // Horizontal split
            const uint32_t h1 = (h + 1) / 2;
            const uint32_t h2 = h - h1;
            decode_tree_node(p, end, x, y,      w, h1, leaves);
            decode_tree_node(p, end, x, y + h1, w, h2, leaves);
            break;
        }
        case 3: { // Quad split
            const uint32_t w1 = (w + 1) / 2;
            const uint32_t w2 = w - w1;
            const uint32_t h1 = (h + 1) / 2;
            const uint32_t h2 = h - h1;
            decode_tree_node(p, end, x,      y,      w1, h1, leaves);
            decode_tree_node(p, end, x + w1, y,      w2, h1, leaves);
            decode_tree_node(p, end, x,      y + h1, w1, h2, leaves);
            decode_tree_node(p, end, x + w1, y + h1, w2, h2, leaves);
            break;
        }
        default:
            throw std::runtime_error("invalid quadtree node type");
    }
}

} // namespace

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
    buf[4] = 1; // version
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

    // Accept Oxadel (OXAD) and legacy OXIF containers
    const bool is_oxad = (std::memcmp(data, "OXAD", 4) == 0);
    const bool is_oxif = (std::memcmp(data, "OXIF", 4) == 0);

    if (!is_oxad && !is_oxif) {
        throw std::runtime_error("not a valid Oxadel / OXIF container");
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
    if (h.color_space > OXADEL_COLOR_YCBCR_420) {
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

    const uint64_t meta_start    = kHeaderSize;
    const uint64_t tree_start    = checked_advance(meta_start, h.metadata_len);
    const uint64_t shared_start  = checked_advance(tree_start, h.tree_len);
    const uint64_t table_start   = checked_advance(shared_start, h.shared_table_len);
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

bool walk_quadtree(const uint8_t* tree, size_t tree_len, size_t& pos,
                   uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile,
                   std::vector<QuadNode>& leaves, uint32_t expected_count) {
    if (!tree || pos >= tree_len) return false;
    const uint8_t tag = tree[pos++];

    if (tag == 0) {
        if (leaves.size() >= expected_count) return false;
        leaves.push_back({x, y, w, h});
        return true;
    }
    if (tag == 1) { // vertical split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        return walk_quadtree(tree, tree_len, pos, x,      y, w1, h, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y, w2, h, max_tile, leaves, expected_count);
    }
    if (tag == 2) { // horizontal split
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        return walk_quadtree(tree, tree_len, pos, x, y,      w, h1, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x, y + h1, w, h2, max_tile, leaves, expected_count);
    }
    if (tag == 3) { // quad split
        const uint32_t w1 = (w + 1) / 2;
        const uint32_t w2 = w - w1;
        const uint32_t h1 = (h + 1) / 2;
        const uint32_t h2 = h - h1;
        return walk_quadtree(tree, tree_len, pos, x,      y,      w1, h1, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y,      w2, h1, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x,      y + h1, w1, h2, max_tile, leaves, expected_count) &&
               walk_quadtree(tree, tree_len, pos, x + w1, y + h1, w2, h2, max_tile, leaves, expected_count);
    }
    return false;
}

FormatType detect_format(const uint8_t* data, size_t size) {
    if (!data || size < 4) return FORMAT_UNKNOWN;
    if (std::memcmp(data, "OXAD", 4) == 0) return FORMAT_OXAD;
    if (std::memcmp(data, "OXIF", 4) == 0) return FORMAT_OXIF;
    if (std::memcmp(data, "WIM3", 4) == 0) return FORMAT_WIM3;
    if (std::memcmp(data, "WIM2", 4) == 0) return FORMAT_WIM2;
    return FORMAT_UNKNOWN;
}

namespace {

inline void deblock_vertical_seam(uint8_t* pixels, uint32_t width, uint8_t channels, uint8_t active_ch,
                                  uint32_t bx, uint32_t y_start, uint32_t y_end,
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
            if (std::abs(d) < thresh && std::abs(p1 - p0) < thresh / 2 && std::abs(q1 - q0) < thresh / 2) {
                const int32_t delta = std::clamp(d / 4, -max_tc, max_tc);
                row[-1 * static_cast<ptrdiff_t>(channels) + c] = static_cast<uint8_t>(std::clamp(p0 + delta, 0, 255));
                row[0 * static_cast<ptrdiff_t>(channels) + c]  = static_cast<uint8_t>(std::clamp(q0 - delta, 0, 255));
            }
        }
    }
}

inline void deblock_horizontal_seam(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels, uint8_t active_ch,
                                    uint32_t by, uint32_t x_start, uint32_t x_end,
                                    int32_t thresh, int32_t max_tc) {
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
            if (std::abs(d) < thresh && std::abs(p1 - p0) < thresh / 2 && std::abs(q1 - q0) < thresh / 2) {
                const int32_t delta = std::clamp(d / 4, -max_tc, max_tc);
                col_top0[c] = static_cast<uint8_t>(std::clamp(p0 + delta, 0, 255));
                col_bot0[c] = static_cast<uint8_t>(std::clamp(q0 - delta, 0, 255));
            }
        }
    }
}

} // namespace

void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          uint16_t max_tile, uint8_t quality) {
    if (!pixels || quality >= 75 || width < 4 || height < 4 || max_tile < 16 || channels == 0) return;

    const int32_t thresh = 12 + (100 - quality) / 3;
    const int32_t max_tc = std::max(1, (100 - quality) / 8);
    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);

    for (uint32_t bx = max_tile; bx + 1 < width; bx += max_tile) {
        deblock_vertical_seam(pixels, width, channels, active_ch, bx, 0, height, thresh, max_tc);
    }
    for (uint32_t by = max_tile; by + 1 < height; by += max_tile) {
        deblock_horizontal_seam(pixels, width, height, channels, active_ch, by, 0, width, thresh, max_tc);
    }
}

void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          const std::vector<LeafRecord>& leaves, uint8_t quality) {
    if (!pixels || quality >= 75 || width < 4 || height < 4 || channels == 0 || leaves.size() <= 1) return;

    const int32_t thresh = 12 + (100 - quality) / 3;
    const int32_t max_tc = std::max(1, (100 - quality) / 8);
    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);

    // Every internal seam between tiles is the left edge (leaf.x > 0) or top edge (leaf.y > 0)
    // of a leaf, so iterating over leaf left/top edges filters each actual tile seam once.
    for (const auto& leaf : leaves) {
        const uint32_t y_end = std::min(height, leaf.y + leaf.h);
        const uint32_t x_end = std::min(width, leaf.x + leaf.w);
        if (leaf.x >= 2 && leaf.x + 1 < width) {
            deblock_vertical_seam(pixels, width, channels, active_ch, leaf.x, leaf.y, y_end, thresh, max_tc);
        }
        if (leaf.y >= 2 && leaf.y + 1 < height) {
            deblock_horizontal_seam(pixels, width, height, channels, active_ch, leaf.y, leaf.x, x_end, thresh, max_tc);
        }
    }
}

void apply_epf_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                      const std::vector<LeafRecord>& leaves, uint8_t quality) {
    // Edge-Preserving Loop Filter: active at low-to-mid lossy qualities (Q < 78) on wavelet tiles only
    if (!pixels || quality >= 78 || width < 3 || height < 3 || channels == 0 || leaves.empty()) return;

    const double t = (100.0 - static_cast<double>(quality)) / 100.0;
    const double base_step = 1.35 + 56.0 * std::pow(t, 1.85);
    const double fade = std::min(1.0, (78.0 - static_cast<double>(quality)) / 24.0);
    const int32_t sigma = static_cast<int32_t>(std::lround(base_step * 0.85 * fade));
    if (sigma < 3) return;

    const uint8_t active_ch = (channels == 4) ? 3 : ((channels == 2) ? 1 : channels);
    const size_t row_bytes = static_cast<size_t>(width) * channels;
    const int32_t center_w = sigma * 3; // Preserve subtle micro-detail while damping ringing
    const int32_t max_wsum = center_w + 4 * sigma;

    // Precompute exact 28-bit reciprocals to eliminate per-pixel integer division
    std::vector<uint32_t> rcp_lut(static_cast<size_t>(max_wsum) + 1u, 0u);
    for (int32_t w = center_w; w <= max_wsum; ++w) {
        rcp_lut[w] = static_cast<uint32_t>(((1ULL << 28) + static_cast<uint64_t>(w) - 1ULL) / static_cast<uint64_t>(w));
    }

    std::vector<uint8_t> prev_orig;
    std::vector<uint8_t> cur_orig;

    for (const auto& leaf : leaves) {
        if (leaf.codec != OXADEL_CODEC_WAVELET) continue;
        const uint32_t y_start = std::max<uint32_t>(1u, leaf.y);
        const uint32_t y_end   = std::min<uint32_t>(height - 1u, leaf.y + leaf.h);
        const uint32_t x_start = std::max<uint32_t>(1u, leaf.x);
        const uint32_t x_end   = std::min<uint32_t>(width - 1u, leaf.x + leaf.w);
        if (y_start >= y_end || x_start >= x_end) continue;

        const uint32_t span_x0 = x_start - 1u;
        const uint32_t span_w  = (x_end - x_start) + 2u;
        const size_t span_bytes = static_cast<size_t>(span_w) * channels;
        prev_orig.resize(span_bytes);
        cur_orig.resize(span_bytes);

        std::memcpy(prev_orig.data(),
                    pixels + static_cast<size_t>(y_start - 1u) * row_bytes + static_cast<size_t>(span_x0) * channels,
                    span_bytes);

        for (uint32_t y = y_start; y < y_end; ++y) {
            uint8_t* dst_row = pixels + static_cast<size_t>(y) * row_bytes;
            const uint8_t* next_row = pixels + static_cast<size_t>(y + 1u) * row_bytes;
            std::memcpy(cur_orig.data(), dst_row + static_cast<size_t>(span_x0) * channels, span_bytes);

            const uint8_t* up_row = prev_orig.data();
            const uint8_t* mid_row = cur_orig.data();

            uint32_t x = x_start;
#if defined(OXADEL_NEON)
            if (channels == 3) {
                const int16x8_t v_sigma = vdupq_n_s16(static_cast<int16_t>(sigma));
                const int16x8_t v_cw = vdupq_n_s16(static_cast<int16_t>(center_w));
                const int16x8_t v_zero = vdupq_n_s16(0);

                auto edge_diff_rgb_neon = [](const uint8x8x3_t& pn, const uint8x8x3_t& pc) -> int16x8_t {
                    const uint16x8_t dr = vabdl_u8(pn.val[0], pc.val[0]);
                    const uint16x8_t dg = vabdl_u8(pn.val[1], pc.val[1]);
                    const uint16x8_t db = vabdl_u8(pn.val[2], pc.val[2]);
                    const uint16x8_t sum = vaddq_u16(vaddq_u16(dr, db), vshlq_n_u16(dg, 1));
                    return vreinterpretq_s16_u16(vshrq_n_u16(sum, 2));
                };

                for (; x + 8 <= x_end; x += 8) {
                    const size_t loc = static_cast<size_t>(x - span_x0) * 3;
                    const uint8x8x3_t pc = vld3_u8(mid_row + loc);
                    const uint8x8x3_t pl = vld3_u8(mid_row + loc - 3);
                    const uint8x8x3_t pr = vld3_u8(mid_row + loc + 3);
                    const uint8x8x3_t pu = vld3_u8(up_row + loc);
                    const uint8x8x3_t pd = vld3_u8(next_row + static_cast<size_t>(x) * 3);

                    const int16x8_t wl = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pl, pc)), v_zero);
                    const int16x8_t wr = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pr, pc)), v_zero);
                    const int16x8_t wu = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pu, pc)), v_zero);
                    const int16x8_t wd = vmaxq_s16(vsubq_s16(v_sigma, edge_diff_rgb_neon(pd, pc)), v_zero);

                    const int16x8_t wsum_v = vaddq_s16(v_cw, vaddq_s16(vaddq_s16(wl, wr), vaddq_s16(wu, wd)));
                    int16_t wsum_arr[8];
                    vst1q_s16(wsum_arr, wsum_v);

                    uint32_t rcp_arr[8];
                    for (int k = 0; k < 8; ++k) rcp_arr[k] = rcp_lut[wsum_arr[k]];
                    const int32x4_t half_lo = vshrq_n_s32(vmovl_s16(vget_low_s16(wsum_v)), 1);
                    const int32x4_t half_hi = vshrq_n_s32(vmovl_s16(vget_high_s16(wsum_v)), 1);

                    uint8x8x3_t out;
                    for (int c = 0; c < 3; ++c) {
                        const int16x8_t cc = vreinterpretq_s16_u16(vmovl_u8(pc.val[c]));
                        const int16x8_t cl = vreinterpretq_s16_u16(vmovl_u8(pl.val[c]));
                        const int16x8_t cr = vreinterpretq_s16_u16(vmovl_u8(pr.val[c]));
                        const int16x8_t cu = vreinterpretq_s16_u16(vmovl_u8(pu.val[c]));
                        const int16x8_t cd = vreinterpretq_s16_u16(vmovl_u8(pd.val[c]));

                        int32x4_t acc_lo = vmlal_s16(vmlal_s16(vmull_s16(vget_low_s16(v_cw), vget_low_s16(cc)),
                                                               vget_low_s16(wl), vget_low_s16(cl)),
                                                     vget_low_s16(wr), vget_low_s16(cr));
                        acc_lo = vmlal_s16(vmlal_s16(acc_lo, vget_low_s16(wu), vget_low_s16(cu)),
                                           vget_low_s16(wd), vget_low_s16(cd));
                        acc_lo = vaddq_s32(acc_lo, half_lo);

                        int32x4_t acc_hi = vmlal_s16(vmlal_s16(vmull_s16(vget_high_s16(v_cw), vget_high_s16(cc)),
                                                               vget_high_s16(wl), vget_high_s16(cl)),
                                                     vget_high_s16(wr), vget_high_s16(cr));
                        acc_hi = vmlal_s16(vmlal_s16(acc_hi, vget_high_s16(wu), vget_high_s16(cu)),
                                           vget_high_s16(wd), vget_high_s16(cd));
                        acc_hi = vaddq_s32(acc_hi, half_hi);

                        int32_t acc_arr[8];
                        vst1q_s32(acc_arr, acc_lo);
                        vst1q_s32(acc_arr + 4, acc_hi);
                        uint8_t ch_out[8];
                        for (int k = 0; k < 8; ++k) {
                            ch_out[k] = static_cast<uint8_t>((static_cast<uint64_t>(acc_arr[k]) * rcp_arr[k]) >> 28);
                        }
                        out.val[c] = vld1_u8(ch_out);
                    }
                    vst3_u8(dst_row + static_cast<size_t>(x) * 3, out);
                }
            }
#endif
            for (; x < x_end; ++x) {
                const size_t loc = static_cast<size_t>(x - span_x0) * channels;
                const uint8_t* pc = mid_row + loc;
                const uint8_t* pl = pc - channels;
                const uint8_t* pr = pc + channels;
                const uint8_t* pu = up_row + loc;
                const uint8_t* pd = next_row + static_cast<size_t>(x) * channels;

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
                const size_t dst_idx = static_cast<size_t>(x) * channels;
                for (uint8_t c = 0; c < active_ch; ++c) {
                    const int32_t acc = center_w * pc[c] + wl * pl[c] + wr * pr[c] + wu * pu[c] + wd * pd[c];
                    dst_row[dst_idx + c] = static_cast<uint8_t>((static_cast<uint64_t>(acc + half) * rcp) >> 28);
                }
            }

            prev_orig.swap(cur_orig);
        }
    }
}

} // namespace oxadel::core
