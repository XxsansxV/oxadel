/*
 * Oxadel Core Container & Tiling Engine
 *
 * Magic: "OXAD" (0x4F, 0x58, 0x41, 0x44)
 * Version: 1
 * Fixed Header: 64 bytes
 * Fixed Leaf Record: 40 bytes
 */

#ifndef OXADEL_CORE_HPP
#define OXADEL_CORE_HPP

#include "oxadel.h"
#include "oxif.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace oxadel::core {

constexpr size_t kHeaderSize = 64;
constexpr size_t kRecordSize = 40;
constexpr uint32_t kMaxLeaves = 1u << 22;

enum FormatType {
    FORMAT_UNKNOWN = 0,
    FORMAT_OXAD = 1,
    FORMAT_OXIF = 2,
    FORMAT_WIM3 = 3,
    FORMAT_WIM2 = 4
};

// Fast Castagnoli CRC-32C table-driven implementation
uint32_t crc32c(const uint8_t* data, size_t size);

struct Header {
    uint8_t magic[4];          // "OXAD"
    uint8_t version;           // 1
    uint8_t profile;           // 0 = Standard, 1 = Progressive, 2 = Resilient
    uint8_t color_space;       // oxadel_color_space
    uint8_t depth;             // 8, 10, 12, 16
    uint8_t channels;          // 1, 2, 3, 4
    uint8_t flags;             // bit 0: lossless, bit 1: deblock, bit 2: shared codebook, bit 3: anti-rot
    uint32_t width;
    uint32_t height;
    uint16_t max_tile;         // 64..1024
    uint8_t quality;           // 1..100
    uint32_t leaf_count;
    uint32_t metadata_len;
    uint32_t tree_len;
    uint32_t shared_table_len;
    uint64_t payload_len;
    uint8_t reserved[15];
    uint32_t header_crc32c;
};

struct LeafRecord {
    uint32_t x;
    uint32_t y;
    uint32_t w;
    uint32_t h;
    uint8_t codec;             // oxadel_tile_codec
    uint8_t flags;
    uint16_t reserved;
    uint64_t offset;
    uint32_t packed_size;
    uint32_t crc32c;
};

struct ContainerInfo {
    Header header;
    std::string metadata;
    std::vector<uint8_t> split_tree;
    std::vector<uint8_t> shared_table;
    std::vector<LeafRecord> leaves;
};

struct QuadNode {
    uint32_t x;
    uint32_t y;
    uint32_t w;
    uint32_t h;
};

void build_quadtree(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree,
                    uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile);

void build_quadtree_adaptive(std::vector<QuadNode>& leaves, std::vector<uint8_t>& tree,
                             uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                             uint16_t max_tile, uint16_t min_tile,
                             const uint8_t* img_data, uint32_t img_stride, uint8_t channels);

bool walk_quadtree(const uint8_t* tree, size_t tree_len, size_t& pos,
                   uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint16_t max_tile,
                   std::vector<QuadNode>& leaves, uint32_t expected_count);

std::vector<QuadNode> deserialize_quadtree(const uint8_t* tree_data, size_t tree_size,
                                           uint32_t width, uint32_t height);

FormatType detect_format(const uint8_t* data, size_t size);

// Boundary deblocking filter for suppressing tile seam artifacts at low-to-mid qualities
void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          uint16_t max_tile, uint8_t quality);

void apply_deblock_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                          const std::vector<LeafRecord>& leaves, uint8_t quality);

// Edge-Preserving Loop Filter (EPF) for suppressing wavelet ringing while preserving sharp edges
void apply_epf_filter(uint8_t* pixels, uint32_t width, uint32_t height, uint8_t channels,
                      const std::vector<LeafRecord>& leaves, uint8_t quality, uint32_t threads = 1);

std::vector<uint8_t> write_header(const Header& h);
Header read_header(const uint8_t* data, size_t size);

ContainerInfo parse_container(const uint8_t* data, size_t size);

} // namespace oxadel::core

namespace oxif {
    namespace core = ::oxadel::core;
}

#endif // OXADEL_CORE_HPP
