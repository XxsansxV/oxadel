/*
 * Oxadel Core Container & Tiling Engine Implementation
 */

#include "oxadel_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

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

uint32_t crc32c(const uint8_t* data, size_t size) {
    static const uint32_t table[256] = {
        0x00000000, 0xF26B8303, 0xE13B70F7, 0x1350F3F4, 0xC79A971F, 0x35F1141C, 0x26A1E7E8, 0xD4CA64EB,
        0x8AD958CF, 0x78B2DBCC, 0x6BE22838, 0x9989AB3B, 0x4D43CFD0, 0xBF284CD3, 0xAC78BF27, 0x5E133C24,
        0x105EC76F, 0xE235446C, 0xF165B798, 0x030E349B, 0xD7C45070, 0x25AFD373, 0x36FF2087, 0xC494A384,
        0x9A879FA0, 0x68EC1CA3, 0x7BBCEF57, 0x89D76C54, 0x5D1D08BF, 0xAF768BBC, 0xBC267848, 0x4E4DFB4B,
        0x20BD8EDE, 0xD2D60DDD, 0xC186FE29, 0x33ED7D2A, 0xE72719C1, 0x154C9AC2, 0x061C6936, 0xF477EA35,
        0xAA64D611, 0x580F5512, 0x4B5FA6E6, 0xB93425E5, 0x6DFE410E, 0x9F95C20D, 0x8CC531F9, 0x7EAEB2FA,
        0x30E349B1, 0xC288CAB2, 0xD1D83946, 0x23B3BA45, 0xF779DEAE, 0x05125DAD, 0x1642AE59, 0xE4292D5A,
        0xBA3A117E, 0x4851927D, 0x5B016189, 0xA96AE28A, 0x7DA08661, 0x8FCB0562, 0x9C9BF696, 0x6EF07595,
        0x417B1DBC, 0xB3109EBF, 0xA0406D4B, 0x522BEE48, 0x86E18AA3, 0x748A09A0, 0x67DAFA54, 0x95B17957,
        0xCBA24573, 0x39C9C670, 0x2A993584, 0xD8F2B687, 0x0C38D26C, 0xFE53516F, 0xED03A29B, 0x1F682198,
        0x5125DAD3, 0xA34E59D0, 0xB01EA224, 0x42752127, 0x96BF4DCC, 0x64D4CECF, 0x77843D3B, 0x85EFBE38,
        0xDBFC821C, 0x2997011F, 0x3AC7F2EB, 0xC8AC71E8, 0x1C661503, 0xEE0D9600, 0xFD5D65F4, 0x0F36E6F7,
        0x61C69362, 0x93AD1061, 0x80FDE395, 0x72966096, 0xA65C047D, 0x5437877E, 0x4767748A, 0xB50CF789,
        0xEB1FCBAD, 0x197448AE, 0x0A24BB5A, 0xF84F3859, 0x2C855CB2, 0xDEEEDFB1, 0xCDBE2C45, 0x3FD5AF46,
        0x7198540D, 0x83F3D70E, 0x90A324FA, 0x62C8A7F9, 0xB602C312, 0x44694011, 0x5739B3E5, 0xA55230E6,
        0xFB410CC2, 0x092A8FC1, 0x1A7A7C35, 0xE811FF36, 0x3CDB9BDD, 0xCEB018DE, 0xDDE0EB2A, 0x2F8B6829,
        0x82F63B78, 0x709DB87B, 0x63CD4B8F, 0x91A6C88C, 0x456CAC67, 0xB7072F64, 0xA457DC90, 0x563C5F93,
        0x082F63B7, 0xFA44E0B4, 0xE9141340, 0x1B7F9043, 0xCFB5F4A8, 0x3DDE77AB, 0x2E8E845F, 0xDCE5075C,
        0x92A8FC17, 0x60C37F14, 0x73938CE0, 0x81F80FE3, 0x55326B08, 0xA759E80B, 0xB4091BFF, 0x466298FC,
        0x1871A4D8, 0xEA1A27DB, 0xF94AD42F, 0x0B21572C, 0xDFEB33C7, 0x2D80B0C4, 0x3ED04330, 0xCCBBC033,
        0xA24BB5A6, 0x502036A5, 0x4370C551, 0xB11B4652, 0x65D122B9, 0x97BAA1BA, 0x84EA524E, 0x7681D14D,
        0x2892ED69, 0xDAF96E6A, 0xC9A99D9E, 0x3BC21E9D, 0xEF087A76, 0x1D63F975, 0x0E330A81, 0xFC588982,
        0xB21572C9, 0x407EF1CA, 0x532E023E, 0xA145813D, 0x758FE5D6, 0x87E466D5, 0x94B49521, 0x66DF1622,
        0x38CC2A06, 0xCAA7A905, 0xD9F75AF1, 0x2B9CD9F2, 0xFF56BD19, 0x0D3D3E1A, 0x1E6DCDEE, 0xEC064EED,
        0xC38D26C4, 0x31E6A5C7, 0x22B65633, 0xD0DDD530, 0x0417B1DB, 0xF67C32D8, 0xE52CC12C, 0x1747422F,
        0x49547E0B, 0xBB3FFD08, 0xA86F0EFC, 0x5A048DFF, 0x8ECEE914, 0x7CA56A17, 0x6FF599E3, 0x9D9E1AE0,
        0xD3D3E1AB, 0x21B862A8, 0x32E8915C, 0xC083125F, 0x144976B4, 0xE622F5B7, 0xF5720643, 0x07198540,
        0x590AB964, 0xAB613A67, 0xB831C993, 0x4A5A4A90, 0x9E902E7B, 0x6CFBAD78, 0x7FAB5E8C, 0x8DC0DD8F,
        0xE330A81A, 0x115B2B19, 0x020BD8ED, 0xF0605BEE, 0x24AA3F05, 0xD6C1BC06, 0xC5914FF2, 0x37FACCF1,
        0x69E9F0D5, 0x9B8273D6, 0x88D28022, 0x7AB90321, 0xAE7367CA, 0x5C18E4C9, 0x4F48173D, 0xBD23943E,
        0xF36E6F75, 0x0105EC76, 0x12551F82, 0xE03E9C81, 0x34F4F86A, 0xC69F7B69, 0xD5CF889D, 0x27A40B9E,
        0x79B737BA, 0x8BDCB4B9, 0x988C474D, 0x6AE7C44E, 0xBE2DA0A5, 0x4C4623A6, 0x5F16D052, 0xAD7D5351
    };

    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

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

            for (uint32_t x = x_start; x < x_end; ++x) {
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
                const size_t dst_idx = static_cast<size_t>(x) * channels;
                for (uint8_t c = 0; c < active_ch; ++c) {
                    const int32_t acc = center_w * pc[c] + wl * pl[c] + wr * pr[c] + wu * pu[c] + wd * pd[c];
                    dst_row[dst_idx + c] = static_cast<uint8_t>((acc + half) / wsum);
                }
            }

            prev_orig.swap(cur_orig);
        }
    }
}

} // namespace oxadel::core
