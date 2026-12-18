#include "oxadel_palette.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>

namespace oxadel::palette {

bool is_solid_tile(const uint8_t* src, uint32_t w, uint32_t h, uint32_t stride, uint8_t channels,
                   uint8_t* out_color) {
    if (!src || w == 0 || h == 0 || channels == 0) return false;

    const uint8_t* first_px = src;
    if (out_color) {
        std::memcpy(out_color, first_px, channels);
    }

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * channels;
            if (std::memcmp(px, first_px, channels) != 0) {
                return false;
            }
        }
    }
    return true;
}

namespace {

namespace lz {

bool encode(const uint8_t* src, size_t src_size, std::vector<uint8_t>& dst) {
    if (!src || src_size == 0) return false;
    dst.clear();
    dst.reserve(src_size);

    static constexpr size_t kHashBits = 16;
    static constexpr size_t kHashSize = 1 << kHashBits;
    thread_local static std::vector<int32_t> head(kHashSize, -1);
    std::fill(head.begin(), head.end(), -1);

    auto hash4 = [](const uint8_t* p) -> uint32_t {
        uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        return (v * 2654435761u) >> (32 - kHashBits);
    };

    size_t anchor = 0;
    size_t ip = 0;

    while (ip + 4 <= src_size) {
        uint32_t h = hash4(src + ip);
        int32_t ref = head[h];
        head[h] = static_cast<int32_t>(ip);

        if (ref >= 0 && (ip - ref) <= 65535 && (ip - ref) > 0 && src[ref + 0] == src[ip + 0] &&
            src[ref + 1] == src[ip + 1] && src[ref + 2] == src[ip + 2] &&
            src[ref + 3] == src[ip + 3]) {
            size_t match_len = 4;
            while (ip + match_len < src_size && src[ref + match_len] == src[ip + match_len]) {
                match_len++;
            }

            size_t lit_len = ip - anchor;
            uint16_t offset = static_cast<uint16_t>(ip - ref);

            uint8_t token = static_cast<uint8_t>((std::min<size_t>(lit_len, 15) << 4) |
                                                 std::min<size_t>(match_len - 4, 15));
            dst.push_back(token);

            if (lit_len >= 15) {
                size_t rem_lit = lit_len - 15;
                while (rem_lit >= 255) {
                    dst.push_back(255);
                    rem_lit -= 255;
                }
                dst.push_back(static_cast<uint8_t>(rem_lit));
            }
            if (lit_len > 0) {
                dst.insert(dst.end(), src + anchor, src + anchor + lit_len);
            }

            dst.push_back(static_cast<uint8_t>(offset & 0xFF));
            dst.push_back(static_cast<uint8_t>((offset >> 8) & 0xFF));

            if (match_len - 4 >= 15) {
                size_t rem_match = match_len - 4 - 15;
                while (rem_match >= 255) {
                    dst.push_back(255);
                    rem_match -= 255;
                }
                dst.push_back(static_cast<uint8_t>(rem_match));
            }

            ip += match_len;
            anchor = ip;
        } else {
            ip++;
        }
    }

    size_t lit_len = src_size - anchor;
    if (lit_len > 0) {
        uint8_t token = static_cast<uint8_t>(std::min<size_t>(lit_len, 15) << 4);
        dst.push_back(token);
        if (lit_len >= 15) {
            size_t rem_lit = lit_len - 15;
            while (rem_lit >= 255) {
                dst.push_back(255);
                rem_lit -= 255;
            }
            dst.push_back(static_cast<uint8_t>(rem_lit));
        }
        dst.insert(dst.end(), src + anchor, src + anchor + lit_len);
    }

    return true;
}

bool decode(const uint8_t* in, size_t in_size, uint8_t* out, size_t out_size) {
    if (!in || in_size == 0 || !out || out_size == 0) return false;
    size_t ip = 0;
    size_t op = 0;

    while (ip < in_size && op < out_size) {
        uint8_t token = in[ip++];
        size_t lit_len = token >> 4;
        if (lit_len == 15) {
            while (ip < in_size && in[ip] == 255) {
                lit_len += 255;
                ip++;
            }
            if (ip >= in_size) return false;
            lit_len += in[ip++];
        }
        if (ip + lit_len > in_size || op + lit_len > out_size) return false;
        std::memcpy(out + op, in + ip, lit_len);
        op += lit_len;
        ip += lit_len;

        if (op >= out_size) break;

        if (ip + 2 > in_size) return false;
        uint16_t offset = static_cast<uint16_t>(in[ip]) | (static_cast<uint16_t>(in[ip + 1]) << 8);
        ip += 2;
        if (offset == 0 || offset > op) return false;

        size_t match_len = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15) {
            while (ip < in_size && in[ip] == 255) {
                match_len += 255;
                ip++;
            }
            if (ip >= in_size) return false;
            match_len += in[ip++];
        }
        if (op + match_len > out_size) return false;

        for (size_t m = 0; m < match_len; ++m) {
            out[op + m] = out[op + m - offset];
        }
        op += match_len;
    }

    return (op == out_size);
}

}  // namespace lz

namespace ctx_rc {

struct BinModel {
    uint16_t prob = 2048;  // P(bit == 0) in [1, 4095]
    inline void update(int bit) {
        if (!bit) {
            const uint16_t d = static_cast<uint16_t>((4096u - prob) >> 5);
            const uint32_t next = static_cast<uint32_t>(prob) + (d ? d : 1u);
            prob = static_cast<uint16_t>(next < 4095u ? next : 4095u);
        } else {
            const uint16_t d = static_cast<uint16_t>(prob >> 5);
            const int32_t next = static_cast<int32_t>(prob) - static_cast<int32_t>(d ? d : 1u);
            prob = static_cast<uint16_t>(next > 1 ? next : 1);
        }
    }
};

struct BinRangeEncoder {
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFu;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> output;

    inline void shift_low() {
        if ((low >> 32) != 0 || low < 0xFF000000ull) {
            const uint8_t carry = static_cast<uint8_t>((low >> 32) & 1u);
            output.push_back(static_cast<uint8_t>(cache + carry));
            for (; cache_size > 1; --cache_size) {
                output.push_back(static_cast<uint8_t>(0xFFu + carry));
            }
            cache = static_cast<uint8_t>((low >> 24) & 0xFFu);
        } else {
            ++cache_size;
        }
        low = (low & 0x00FFFFFFull) << 8;
    }

    inline void encode(int bit, BinModel& m) {
        const uint32_t bound = (range >> 12) * m.prob;
        if (!bit) {
            range = bound;
        } else {
            low += bound;
            range -= bound;
        }
        m.update(bit);
        while (range < (1u << 24)) {
            shift_low();
            range <<= 8;
        }
    }

    void flush() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

struct BinRangeDecoder {
    uint32_t range = 0xFFFFFFFFu;
    uint32_t code = 0;
    const uint8_t* data = nullptr;
    size_t pos = 0;
    size_t limit = 0;
    bool error = false;

    bool init(const uint8_t* d, size_t sz) {
        if (!d || sz < 5) {
            error = true;
            return false;
        }
        data = d;
        limit = sz;
        pos = 1;  // skip initial cache byte
        code = 0;
        for (int i = 0; i < 4; ++i) {
            code = (code << 8) | data[pos++];
        }
        return true;
    }

    inline int decode(BinModel& m) {
        const uint32_t bound = (range >> 12) * m.prob;
        int bit;
        if (code < bound) {
            range = bound;
            bit = 0;
        } else {
            code -= bound;
            range -= bound;
            bit = 1;
        }
        m.update(bit);
        while (range < (1u << 24)) {
            if (pos >= limit) {
                error = true;
                return 0;
            }
            code = (code << 8) | data[pos++];
            range <<= 8;
        }
        return bit;
    }
};

inline int tree_bits_for(uint16_t num_cols) {
    int bits = 1;
    while ((1u << bits) < num_cols) ++bits;
    return bits;
}

bool encode(const uint8_t* indices, uint32_t w, uint32_t h, uint16_t num_cols,
            std::vector<uint8_t>& dst) {
    if (!indices || w == 0 || h == 0 || num_cols < 2 || num_cols > 256) return false;
    BinRangeEncoder enc;
    enc.output.reserve(std::max<size_t>(64, (static_cast<size_t>(w) * h) / 8));

    if (num_cols == 2) {
        // 8-neighbor (256-context) JBIG-style adaptive binary range coder
        std::array<BinModel, 256> models;
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* row = indices + static_cast<size_t>(y) * w;
            const uint8_t* row_n = (y >= 1) ? (indices + static_cast<size_t>(y - 1) * w) : nullptr;
            const uint8_t* row_nn = (y >= 2) ? (indices + static_cast<size_t>(y - 2) * w) : nullptr;
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t b0 = (x >= 1) ? (row[x - 1] & 1u) : 0u;
                const uint32_t b1 = (x >= 2) ? (row[x - 2] & 1u) : b0;
                const uint32_t b2 = row_n ? (row_n[x] & 1u) : 0u;
                const uint32_t b3 = row_nn ? (row_nn[x] & 1u) : b2;
                const uint32_t b4 = (row_n && x >= 1) ? (row_n[x - 1] & 1u) : b2;
                const uint32_t b5 = (row_n && x + 1 < w) ? (row_n[x + 1] & 1u) : b2;
                const uint32_t b6 = (row_n && x >= 2) ? (row_n[x - 2] & 1u) : b4;
                const uint32_t b7 = (row_n && x + 2 < w) ? (row_n[x + 2] & 1u) : b5;
                const uint32_t ctx = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3) | (b4 << 4) |
                                     (b5 << 5) | (b6 << 6) | (b7 << 7);
                enc.encode(row[x] & 1, models[ctx]);
            }
        }
    } else {
        // Multi-color 2D causal neighbor-match + adaptive binary-tree index coder
        std::array<BinModel, 8> m_w, m_n, m_nw, m_ne;
        std::array<BinModel, 256> tree;
        const int bits = tree_bits_for(num_cols);

        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* row = indices + static_cast<size_t>(y) * w;
            const uint8_t* row_n = (y >= 1) ? (indices + static_cast<size_t>(y - 1) * w) : nullptr;
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t val = row[x];
                const uint8_t cW = (x >= 1) ? row[x - 1] : 0;
                const uint8_t cN = row_n ? row_n[x] : cW;
                const uint8_t cNW = (row_n && x >= 1) ? row_n[x - 1] : cN;
                const uint8_t cNE = (row_n && x + 1 < w) ? row_n[x + 1] : cN;
                const uint32_t mctx =
                    ((cW == cN) ? 0u : 1u) | ((cNW == cW) ? 0u : 2u) | ((cNE == cN) ? 0u : 4u);

                if (val == cW) {
                    enc.encode(1, m_w[mctx]);
                    continue;
                }
                enc.encode(0, m_w[mctx]);

                if (cN != cW) {
                    if (val == cN) {
                        enc.encode(1, m_n[mctx]);
                        continue;
                    }
                    enc.encode(0, m_n[mctx]);
                }
                if (cNW != cW && cNW != cN) {
                    if (val == cNW) {
                        enc.encode(1, m_nw[mctx]);
                        continue;
                    }
                    enc.encode(0, m_nw[mctx]);
                }
                if (cNE != cW && cNE != cN && cNE != cNW) {
                    if (val == cNE) {
                        enc.encode(1, m_ne[mctx]);
                        continue;
                    }
                    enc.encode(0, m_ne[mctx]);
                }

                uint32_t node = 1;
                uint32_t prefix = 0;
                for (int b = bits - 1; b >= 0; --b) {
                    if ((prefix | (1u << b)) >= num_cols) {
                        node = (node << 1);
                        continue;
                    }
                    const int bit = (val >> b) & 1;
                    enc.encode(bit, tree[node]);
                    if (bit) prefix |= (1u << b);
                    node = (node << 1) | static_cast<uint32_t>(bit);
                }
            }
        }
    }

    enc.flush();
    dst = std::move(enc.output);
    return true;
}

bool decode(const uint8_t* in, size_t in_size, uint32_t w, uint32_t h, uint16_t num_cols,
            uint8_t* out) {
    if (!in || !out || w == 0 || h == 0 || num_cols < 2 || num_cols > 256) return false;
    BinRangeDecoder dec;
    if (!dec.init(in, in_size)) return false;

    if (num_cols == 2) {
        std::array<BinModel, 256> models;
        for (uint32_t y = 0; y < h; ++y) {
            uint8_t* row = out + static_cast<size_t>(y) * w;
            const uint8_t* row_n = (y >= 1) ? (out + static_cast<size_t>(y - 1) * w) : nullptr;
            const uint8_t* row_nn = (y >= 2) ? (out + static_cast<size_t>(y - 2) * w) : nullptr;
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t b0 = (x >= 1) ? (row[x - 1] & 1u) : 0u;
                const uint32_t b1 = (x >= 2) ? (row[x - 2] & 1u) : b0;
                const uint32_t b2 = row_n ? (row_n[x] & 1u) : 0u;
                const uint32_t b3 = row_nn ? (row_nn[x] & 1u) : b2;
                const uint32_t b4 = (row_n && x >= 1) ? (row_n[x - 1] & 1u) : b2;
                const uint32_t b5 = (row_n && x + 1 < w) ? (row_n[x + 1] & 1u) : b2;
                const uint32_t b6 = (row_n && x >= 2) ? (row_n[x - 2] & 1u) : b4;
                const uint32_t b7 = (row_n && x + 2 < w) ? (row_n[x + 2] & 1u) : b5;
                const uint32_t ctx = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3) | (b4 << 4) |
                                     (b5 << 5) | (b6 << 6) | (b7 << 7);
                row[x] = static_cast<uint8_t>(dec.decode(models[ctx]));
                if (dec.error) return false;
            }
        }
    } else {
        std::array<BinModel, 8> m_w, m_n, m_nw, m_ne;
        std::array<BinModel, 256> tree;
        const int bits = tree_bits_for(num_cols);

        for (uint32_t y = 0; y < h; ++y) {
            uint8_t* row = out + static_cast<size_t>(y) * w;
            const uint8_t* row_n = (y >= 1) ? (out + static_cast<size_t>(y - 1) * w) : nullptr;
            for (uint32_t x = 0; x < w; ++x) {
                const uint8_t cW = (x >= 1) ? row[x - 1] : 0;
                const uint8_t cN = row_n ? row_n[x] : cW;
                const uint8_t cNW = (row_n && x >= 1) ? row_n[x - 1] : cN;
                const uint8_t cNE = (row_n && x + 1 < w) ? row_n[x + 1] : cN;
                const uint32_t mctx =
                    ((cW == cN) ? 0u : 1u) | ((cNW == cW) ? 0u : 2u) | ((cNE == cN) ? 0u : 4u);

                if (dec.decode(m_w[mctx])) {
                    if (dec.error) return false;
                    row[x] = cW;
                    continue;
                }
                if (cN != cW) {
                    if (dec.decode(m_n[mctx])) {
                        if (dec.error) return false;
                        row[x] = cN;
                        continue;
                    }
                }
                if (cNW != cW && cNW != cN) {
                    if (dec.decode(m_nw[mctx])) {
                        if (dec.error) return false;
                        row[x] = cNW;
                        continue;
                    }
                }
                if (cNE != cW && cNE != cN && cNE != cNW) {
                    if (dec.decode(m_ne[mctx])) {
                        if (dec.error) return false;
                        row[x] = cNE;
                        continue;
                    }
                }

                uint32_t node = 1;
                uint32_t val = 0;
                for (int b = bits - 1; b >= 0; --b) {
                    if ((val | (1u << b)) >= num_cols) {
                        node = (node << 1);
                        continue;
                    }
                    const int bit = dec.decode(tree[node]);
                    if (dec.error) return false;
                    if (bit) val |= (1u << b);
                    node = (node << 1) | static_cast<uint32_t>(bit);
                }
                if (val >= num_cols) return false;
                row[x] = static_cast<uint8_t>(val);
            }
        }
    }

    return !dec.error;
}

}  // namespace ctx_rc

}  // anonymous namespace

bool encode_palette_tile(const uint8_t* src, uint32_t w, uint32_t h, uint32_t stride,
                         uint8_t channels, std::vector<uint8_t>& out_payload,
                         size_t max_allowed_bytes, uint8_t quality, double* out_sse) {
    out_payload.clear();
    if (out_sse) *out_sse = 0.0;
    if (!src || w == 0 || h == 0 || channels == 0 || channels > 4) return false;

    // Check if solid tile (1 color)
    uint8_t first_color[4] = {0};
    if (is_solid_tile(src, w, h, stride, channels, first_color)) {
        out_payload.resize(2 + channels);
        out_payload[0] = 1;
        out_payload[1] = 0;
        std::memcpy(out_payload.data() + 2, first_color, channels);
        return true;
    }

    struct ColorStat {
        uint64_t key;
        uint32_t count;
        uint8_t c[4];
    };
    std::unordered_map<uint64_t, uint32_t> col_to_stat;
    std::vector<ColorStat> stats;
    stats.reserve(512);

    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < w; ++x) {
            uint64_t key = 0;
            std::memcpy(&key, row + static_cast<size_t>(x) * channels, channels);
            auto it = col_to_stat.find(key);
            if (it == col_to_stat.end()) {
                if (quality >= 95 && stats.size() >= 256) return false;
                if (stats.size() >= 1024) return false;  // Too many colors: photographic content
                uint32_t idx = static_cast<uint32_t>(stats.size());
                col_to_stat[key] = idx;
                ColorStat cs{key, 1, {0}};
                std::memcpy(cs.c, row + static_cast<size_t>(x) * channels, channels);
                stats.push_back(cs);
            } else {
                stats[it->second].count++;
            }
        }
    }

    // Sort colors by frequency descending once
    std::sort(stats.begin(), stats.end(),
              [](const ColorStat& a, const ColorStat& b) { return a.count > b.count; });

    auto build_payload_for_k = [&](uint16_t K, std::vector<uint8_t>& payload, double& sse) -> bool {
        std::unordered_map<uint64_t, uint8_t> col_to_idx;
        col_to_idx.reserve(stats.size());
        std::vector<std::vector<uint8_t>> palette;
        sse = 0.0;

        if (stats.size() <= K) {
            palette.reserve(stats.size());
            for (size_t i = 0; i < stats.size(); ++i) {
                col_to_idx[stats[i].key] = static_cast<uint8_t>(i);
                std::vector<uint8_t> c(channels);
                std::memcpy(c.data(), stats[i].c, channels);
                palette.push_back(std::move(c));
            }
        } else {
            palette.reserve(K);
            for (uint16_t i = 0; i < K; ++i) {
                col_to_idx[stats[i].key] = static_cast<uint8_t>(i);
                std::vector<uint8_t> c(channels);
                std::memcpy(c.data(), stats[i].c, channels);
                palette.push_back(std::move(c));
            }

            for (size_t j = K; j < stats.size(); ++j) {
                uint32_t best_dist = UINT32_MAX;
                uint8_t best_idx = 0;
                for (uint16_t k = 0; k < K; ++k) {
                    uint32_t dist = 0;
                    for (uint8_t ch = 0; ch < channels; ++ch) {
                        int32_t d = static_cast<int32_t>(stats[j].c[ch]) - stats[k].c[ch];
                        dist += d * d;
                    }
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_idx = static_cast<uint8_t>(k);
                        if (dist == 0) break;
                    }
                }
                col_to_idx[stats[j].key] = best_idx;
                sse += static_cast<double>(best_dist) * stats[j].count;
            }
        }

        const size_t total_px = static_cast<size_t>(w) * h;
        std::vector<uint8_t> indices(total_px);
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* row = src + static_cast<size_t>(y) * stride;
            for (uint32_t x = 0; x < w; ++x) {
                uint64_t key = 0;
                std::memcpy(&key, row + static_cast<size_t>(x) * channels, channels);
                indices[static_cast<size_t>(y) * w + x] = col_to_idx[key];
            }
        }

        const uint16_t num_cols = static_cast<uint16_t>(palette.size());
        if (num_cols == 0) return false;

        // Mode 0: RLE compression
        std::vector<uint8_t> rle_bytes;
        rle_bytes.reserve(indices.size());
        size_t i = 0;
        while (i < total_px) {
            uint8_t idx = indices[i];
            size_t run = 1;
            while (i + run < total_px && indices[i + run] == idx && run < 256) {
                run++;
            }
            rle_bytes.push_back(static_cast<uint8_t>(run - 1));
            rle_bytes.push_back(idx);
            i += run;
        }

        // Mode 2: Row-Copy Match Packed
        std::vector<uint8_t> match_bytes;
        match_bytes.reserve(indices.size() / 2 + 16);
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* cur_row = indices.data() + static_cast<size_t>(y) * w;
            if (y > 0 &&
                std::memcmp(cur_row, indices.data() + static_cast<size_t>(y - 1) * w, w) == 0) {
                match_bytes.push_back(0xFF);  // TAG: MATCH_PREV_ROW
            } else {
                match_bytes.push_back(0x00);  // TAG: LITERAL_ROW
                if (num_cols <= 4) {
                    uint32_t x = 0;
                    while (x + 4 <= w) {
                        uint8_t b = (cur_row[x] & 3) | ((cur_row[x + 1] & 3) << 2) |
                                    ((cur_row[x + 2] & 3) << 4) | ((cur_row[x + 3] & 3) << 6);
                        match_bytes.push_back(b);
                        x += 4;
                    }
                    while (x < w) match_bytes.push_back(cur_row[x++]);
                } else if (num_cols <= 16) {
                    uint32_t x = 0;
                    while (x + 2 <= w) {
                        uint8_t b = (cur_row[x] & 0xF) | ((cur_row[x + 1] & 0xF) << 4);
                        match_bytes.push_back(b);
                        x += 2;
                    }
                    while (x < w) match_bytes.push_back(cur_row[x++]);
                } else {
                    match_bytes.insert(match_bytes.end(), cur_row, cur_row + w);
                }
            }
        }

        // Mode 3: LZ Match Coder
        std::vector<uint8_t> lz_bytes;
        bool lz_ok = lz::encode(indices.data(), indices.size(), lz_bytes);

        // Mode 4: 2D Contextual Adaptive Range Coder (JBIG-style binary / neighbor-match
        // multi-color)
        std::vector<uint8_t> rc_bytes;
        bool rc_ok = ctx_rc::encode(indices.data(), w, h, num_cols, rc_bytes);

        const size_t pal_table_bytes = static_cast<size_t>(num_cols) * channels;
        const size_t rle_total = 2 + pal_table_bytes + 1 + rle_bytes.size();
        const size_t raw_total = 2 + pal_table_bytes + 1 + indices.size();
        const size_t match_total = 2 + pal_table_bytes + 1 + match_bytes.size();
        const size_t lz_total = lz_ok ? (2 + pal_table_bytes + 1 + lz_bytes.size()) : SIZE_MAX;
        const size_t rc_total = rc_ok ? (2 + pal_table_bytes + 1 + rc_bytes.size()) : SIZE_MAX;
        const size_t best_total = std::min({rle_total, raw_total, match_total, lz_total, rc_total});

        if (max_allowed_bytes > 0 && best_total >= max_allowed_bytes) {
            return false;
        }

        payload.clear();
        payload.reserve(best_total);
        payload.push_back(static_cast<uint8_t>(num_cols & 0xFF));
        payload.push_back(static_cast<uint8_t>((num_cols >> 8) & 0xFF));

        for (const auto& c : palette) {
            payload.insert(payload.end(), c.begin(), c.end());
        }

        if (best_total == rc_total) {
            payload.push_back(4);  // 4 = 2D Contextual Adaptive Range Coder
            payload.insert(payload.end(), rc_bytes.begin(), rc_bytes.end());
        } else if (best_total == lz_total) {
            payload.push_back(3);  // 3 = LZ Match Coder (Deflate/LZ4 style)
            payload.insert(payload.end(), lz_bytes.begin(), lz_bytes.end());
        } else if (best_total == match_total) {
            payload.push_back(2);  // 2 = Row-Copy Match Packed (Screen Content)
            payload.insert(payload.end(), match_bytes.begin(), match_bytes.end());
        } else if (best_total == rle_total) {
            payload.push_back(0);  // 0 = RLE
            payload.insert(payload.end(), rle_bytes.begin(), rle_bytes.end());
        } else {
            payload.push_back(1);  // 1 = Raw indices
            payload.insert(payload.end(), indices.begin(), indices.end());
        }

        return true;
    };

    uint16_t target_k = 256;
    if (quality < 95) {
        if (quality <= 35)
            target_k = 16;
        else if (quality <= 55)
            target_k = 32;
        else if (quality <= 75)
            target_k = 64;
        else if (quality <= 88)
            target_k = 128;
        else
            target_k = 256;
    }

    std::vector<uint16_t> k_cands = {target_k};
    if (target_k < 32 && stats.size() > target_k) {
        k_cands.push_back(32);
    }
    if (target_k < 256 && stats.size() > target_k) {
        k_cands.push_back(256);
    }

    const double base_step = (quality >= 80) ? (0.35 + (100.0 - quality) / 20.0 * 1.65)
                                             : std::max(2.0, (100.0 - quality) / 10.0);
    const double lambda = 0.85 * base_step * base_step;

    double best_rd_cost = 1e18;
    double chosen_sse = 0.0;
    bool any_ok = false;

    for (uint16_t K : k_cands) {
        std::vector<uint8_t> cand_payload;
        double cand_sse = 0.0;
        if (build_payload_for_k(K, cand_payload, cand_sse)) {
            double cost = cand_sse + lambda * (cand_payload.size() * 8.0);
            if (cost < best_rd_cost) {
                best_rd_cost = cost;
                out_payload = std::move(cand_payload);
                chosen_sse = cand_sse;
                any_ok = true;
            }
        }
    }

    if (!any_ok) return false;
    if (out_sse) *out_sse = chosen_sse;
    return true;
}

namespace {

bool unpack_palette_indices(const uint8_t* body, size_t body_size, uint16_t num_cols, uint32_t w,
                            uint32_t h, uint8_t* out_indices) {
    if (!body || body_size < 1 || !out_indices) return false;
    const uint8_t enc_mode = body[0];
    const size_t total_px = static_cast<size_t>(w) * h;
    const uint8_t* const body_end = body + body_size;

    if (enc_mode == 0) {
        // Mode 0: RLE
        const uint8_t* rle_ptr = body + 1;
        size_t out_px = 0;
        while (rle_ptr + 2 <= body_end && out_px < total_px) {
            const size_t count = static_cast<size_t>(*rle_ptr++) + 1;
            const uint8_t idx = *rle_ptr++;
            if (idx >= num_cols) return false;
            const size_t to_write = std::min<size_t>(count, total_px - out_px);
            std::memset(out_indices + out_px, idx, to_write);
            out_px += to_write;
        }
        return (out_px == total_px);
    } else if (enc_mode == 1) {
        // Mode 1: Raw
        if (body_size - 1 < total_px) return false;
        std::memcpy(out_indices, body + 1, total_px);
    } else if (enc_mode == 2) {
        // Mode 2: Row-Copy Match Packed (Screen Content Mode)
        const uint8_t* p = body + 1;
        for (uint32_t y = 0; y < h; ++y) {
            if (p >= body_end) return false;
            const uint8_t tag = *p++;
            uint8_t* cur_row = out_indices + static_cast<size_t>(y) * w;
            if (tag == 0xFF) {
                if (y == 0) return false;
                std::memcpy(cur_row, out_indices + static_cast<size_t>(y - 1) * w, w);
            } else {
                if (num_cols <= 4) {
                    uint32_t x = 0;
                    while (x + 4 <= w) {
                        if (p >= body_end) return false;
                        const uint8_t b = *p++;
                        cur_row[x + 0] = b & 3;
                        cur_row[x + 1] = (b >> 2) & 3;
                        cur_row[x + 2] = (b >> 4) & 3;
                        cur_row[x + 3] = (b >> 6) & 3;
                        x += 4;
                    }
                    while (x < w) {
                        if (p >= body_end) return false;
                        cur_row[x++] = *p++;
                    }
                } else if (num_cols <= 16) {
                    uint32_t x = 0;
                    while (x + 2 <= w) {
                        if (p >= body_end) return false;
                        const uint8_t b = *p++;
                        cur_row[x + 0] = b & 0xF;
                        cur_row[x + 1] = (b >> 4) & 0xF;
                        x += 2;
                    }
                    while (x < w) {
                        if (p >= body_end) return false;
                        cur_row[x++] = *p++;
                    }
                } else {
                    if (static_cast<size_t>(body_end - p) < w) return false;
                    std::memcpy(cur_row, p, w);
                    p += w;
                }
            }
        }
    } else if (enc_mode == 3) {
        // Mode 3: LZ Match Coder (Screen Content Mode)
        if (!lz::decode(body + 1, body_size - 1, out_indices, total_px)) {
            return false;
        }
    } else if (enc_mode == 4) {
        // Mode 4: 2D Contextual Adaptive Range Coder
        if (!ctx_rc::decode(body + 1, body_size - 1, w, h, num_cols, out_indices)) {
            return false;
        }
    } else {
        return false;
    }

    for (size_t i = 0; i < total_px; ++i) {
        if (out_indices[i] >= num_cols) return false;
    }
    return true;
}

}  // namespace

bool decode_palette_tile(const uint8_t* data, size_t size, uint8_t* dst, uint32_t w, uint32_t h,
                         uint32_t stride, uint8_t channels) {
    if (!data || channels == 0 || channels > 4 || size < static_cast<size_t>(2) + channels ||
        !dst || w == 0 || h == 0)
        return false;

    const uint16_t num_cols =
        static_cast<uint16_t>(data[0]) | (static_cast<uint16_t>(data[1]) << 8);
    if (num_cols == 0 || num_cols > 256) return false;

    const size_t pal_bytes = static_cast<size_t>(num_cols) * channels;
    if (size < 2 + pal_bytes) return false;

    const uint8_t* pal_ptr = data + 2;

    if (num_cols == 1) {
        // Solid flat tile
        for (uint32_t y = 0; y < h; ++y) {
            uint8_t* row = dst + static_cast<size_t>(y) * stride;
            for (uint32_t x = 0; x < w; ++x) {
                std::memcpy(row + static_cast<size_t>(x) * channels, pal_ptr, channels);
            }
        }
        return true;
    }

    const uint8_t* body = data + 2 + pal_bytes;
    const size_t body_size = size - (2 + pal_bytes);
    if (body_size < 1) return false;

    const size_t total_px = static_cast<size_t>(w) * h;
    std::vector<uint8_t> indices(total_px);
    if (!unpack_palette_indices(body, body_size, num_cols, w, h, indices.data())) {
        return false;
    }

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = dst + static_cast<size_t>(y) * stride;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t idx = indices[static_cast<size_t>(y) * w + x];
            if (idx >= num_cols) return false;
            std::memcpy(row + static_cast<size_t>(x) * channels,
                        pal_ptr + static_cast<size_t>(idx) * channels, channels);
        }
    }

    return true;
}

bool decode_palette_tile_ycocg(const uint8_t* data, size_t size, int16_t* y_plane,
                               int16_t* co_plane, int16_t* cg_plane, uint8_t* a_plane, uint32_t x0,
                               uint32_t y0, uint32_t w, uint32_t h, uint32_t full_w,
                               uint8_t channels) {
    if (!data || channels < 3 || channels > 4 || size < static_cast<size_t>(2) + channels ||
        !y_plane || !co_plane || !cg_plane || w == 0 || h == 0)
        return false;

    const uint16_t num_cols =
        static_cast<uint16_t>(data[0]) | (static_cast<uint16_t>(data[1]) << 8);
    if (num_cols == 0 || num_cols > 256) return false;

    const size_t pal_bytes = static_cast<size_t>(num_cols) * channels;
    if (size < 2 + pal_bytes) return false;

    const uint8_t* pal_ptr = data + 2;

    struct YCoCgColor {
        int16_t y;
        int16_t co;
        int16_t cg;
        uint8_t a;
    };
    std::vector<YCoCgColor> pal_converted(num_cols);
    for (uint16_t k = 0; k < num_cols; ++k) {
        const int16_t r = pal_ptr[k * channels + 0];
        const int16_t g = pal_ptr[k * channels + 1];
        const int16_t b = pal_ptr[k * channels + 2];
        const int16_t co = r - b;
        const int16_t t = b + (co >> 1);
        const int16_t cg = g - t;
        const int16_t y = t + (cg >> 1);
        pal_converted[k].y = y;
        pal_converted[k].co = co;
        pal_converted[k].cg = cg;
        pal_converted[k].a = (channels == 4 && a_plane) ? pal_ptr[k * channels + 3] : 255;
    }

    if (num_cols == 1) {
        const auto& col = pal_converted[0];
        for (uint32_t ly = 0; ly < h; ++ly) {
            const size_t row_start = static_cast<size_t>(y0 + ly) * full_w + x0;
            for (uint32_t lx = 0; lx < w; ++lx) {
                const size_t idx = row_start + lx;
                y_plane[idx] = col.y;
                co_plane[idx] = col.co;
                cg_plane[idx] = col.cg;
                if (channels == 4 && a_plane) a_plane[idx] = col.a;
            }
        }
        return true;
    }

    const uint8_t* body = data + 2 + pal_bytes;
    const size_t body_size = size - (2 + pal_bytes);
    if (body_size < 1) return false;

    const size_t total_px = static_cast<size_t>(w) * h;
    std::vector<uint8_t> indices(total_px);
    if (!unpack_palette_indices(body, body_size, num_cols, w, h, indices.data())) {
        return false;
    }

    for (uint32_t ly = 0; ly < h; ++ly) {
        const size_t row_start = static_cast<size_t>(y0 + ly) * full_w + x0;
        for (uint32_t lx = 0; lx < w; ++lx) {
            const size_t idx = row_start + lx;
            const uint8_t c_idx = indices[static_cast<size_t>(ly) * w + lx];
            if (c_idx >= num_cols) return false;
            const auto& col = pal_converted[c_idx];
            y_plane[idx] = col.y;
            co_plane[idx] = col.co;
            cg_plane[idx] = col.cg;
            if (channels == 4 && a_plane) a_plane[idx] = col.a;
        }
    }

    return true;
}

bool decode_palette_tile_ycbcr420(const uint8_t* data, size_t size, uint8_t* y_plane,
                                  uint8_t* cb_sub, uint8_t* cr_sub, uint8_t* a_plane, uint32_t x0,
                                  uint32_t y0, uint32_t w, uint32_t h, uint32_t full_w,
                                  uint32_t full_cw, uint8_t channels) {
    if (!data || channels < 3 || channels > 4 || size < static_cast<size_t>(2) + channels ||
        !y_plane || !cb_sub || !cr_sub || w == 0 || h == 0)
        return false;

    const uint16_t num_cols =
        static_cast<uint16_t>(data[0]) | (static_cast<uint16_t>(data[1]) << 8);
    if (num_cols == 0 || num_cols > 256) return false;

    const size_t pal_bytes = static_cast<size_t>(num_cols) * channels;
    if (size < 2 + pal_bytes) return false;

    const uint8_t* pal_ptr = data + 2;

    if (num_cols == 1) {
        // Fast path for solid tile
        const int32_t r = pal_ptr[0];
        const int32_t g = pal_ptr[1];
        const int32_t b = pal_ptr[2];

        // BT.601 integer transform
        const uint8_t y_val = static_cast<uint8_t>(
            std::clamp((19595 * r + 38470 * g + 7471 * b + 32768) >> 16, 0, 255));
        const uint8_t cb_val = static_cast<uint8_t>(
            std::clamp((-11059 * r - 21709 * g + 32768 * b + 8388608) >> 16, 0, 255));
        const uint8_t cr_val = static_cast<uint8_t>(
            std::clamp((32768 * r - 27439 * g - 5329 * b + 8388608) >> 16, 0, 255));
        const uint8_t a_val = (channels == 4 && a_plane && pal_bytes >= 4) ? pal_ptr[3] : 255;

        // Fill Y
        for (uint32_t ly = 0; ly < h; ++ly) {
            const size_t row_start = static_cast<size_t>(y0 + ly) * full_w + x0;
            std::memset(y_plane + row_start, y_val, w);
            if (channels == 4 && a_plane) {
                std::memset(a_plane + row_start, a_val, w);
            }
        }

        // Fill Cb and Cr in subsampled chroma (exact non-overlapping 4:2:0 ownership)
        const uint32_t cx0 = (x0 + 1u) / 2u;
        const uint32_t cy0 = (y0 + 1u) / 2u;
        const uint32_t cw_leaf = (x0 + w + 1u) / 2u - cx0;
        const uint32_t ch_leaf = (y0 + h + 1u) / 2u - cy0;

        for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
            const size_t c_row_start = static_cast<size_t>(cy0 + lcy) * full_cw + cx0;
            std::memset(cb_sub + c_row_start, cb_val, cw_leaf);
            std::memset(cr_sub + c_row_start, cr_val, cw_leaf);
        }

        return true;
    }

    // General indexed palette tile in 4:2:0
    const uint8_t* body = data + 2 + pal_bytes;
    const size_t body_size = size - (2 + pal_bytes);
    if (body_size < 1) return false;

    const size_t total_px = static_cast<size_t>(w) * h;
    std::vector<uint8_t> indices(total_px);
    if (!unpack_palette_indices(body, body_size, num_cols, w, h, indices.data())) {
        return false;
    }

    // Precompute BT.601 Y, Cb, Cr LUT for palette entries
    struct YCbCrA {
        uint8_t y, cb, cr, a;
    };
    std::array<YCbCrA, 256> lut;
    for (uint32_t i = 0; i < num_cols; ++i) {
        const uint8_t* c = pal_ptr + static_cast<size_t>(i) * channels;
        const int32_t r = c[0];
        const int32_t g = c[1];
        const int32_t b = c[2];
        lut[i].y = static_cast<uint8_t>(
            std::clamp((19595 * r + 38470 * g + 7471 * b + 32768) >> 16, 0, 255));
        lut[i].cb = static_cast<uint8_t>(
            std::clamp((-11059 * r - 21709 * g + 32768 * b + 8388608) >> 16, 0, 255));
        lut[i].cr = static_cast<uint8_t>(
            std::clamp((32768 * r - 27439 * g - 5329 * b + 8388608) >> 16, 0, 255));
        lut[i].a = (channels == 4) ? c[3] : 255;
    }

    // Write Y plane (and alpha if present)
    for (uint32_t ly = 0; ly < h; ++ly) {
        const size_t row_start = static_cast<size_t>(y0 + ly) * full_w + x0;
        const uint8_t* idx_row = indices.data() + static_cast<size_t>(ly) * w;
        for (uint32_t lx = 0; lx < w; ++lx) {
            const auto& entry = lut[idx_row[lx]];
            y_plane[row_start + lx] = entry.y;
            if (channels == 4 && a_plane) {
                a_plane[row_start + lx] = entry.a;
            }
        }
    }

    // Write 4:2:0 subsampled chroma (downsample 2x2 with averaging, exact non-overlapping
    // ownership)
    const uint32_t cx0 = (x0 + 1u) / 2u;
    const uint32_t cy0 = (y0 + 1u) / 2u;
    const uint32_t cw_leaf = (x0 + w + 1u) / 2u - cx0;
    const uint32_t ch_leaf = (y0 + h + 1u) / 2u - cy0;

    for (uint32_t lcy = 0; lcy < ch_leaf; ++lcy) {
        const size_t c_row_start = static_cast<size_t>(cy0 + lcy) * full_cw + cx0;
        const uint32_t ly0 = (cy0 + lcy) * 2u - y0;
        const uint32_t ly1 = std::min(ly0 + 1u, h - 1u);
        const uint8_t* idx_row0 = indices.data() + static_cast<size_t>(ly0) * w;
        const uint8_t* idx_row1 = indices.data() + static_cast<size_t>(ly1) * w;

        for (uint32_t lcx = 0; lcx < cw_leaf; ++lcx) {
            const uint32_t lx0 = (cx0 + lcx) * 2u - x0;
            const uint32_t lx1 = std::min(lx0 + 1u, w - 1u);

            const auto& e00 = lut[idx_row0[lx0]];
            const auto& e01 = lut[idx_row0[lx1]];
            const auto& e10 = lut[idx_row1[lx0]];
            const auto& e11 = lut[idx_row1[lx1]];

            cb_sub[c_row_start + lcx] = static_cast<uint8_t>(
                (static_cast<uint32_t>(e00.cb) + e01.cb + e10.cb + e11.cb + 2) >> 2);
            cr_sub[c_row_start + lcx] = static_cast<uint8_t>(
                (static_cast<uint32_t>(e00.cr) + e01.cr + e10.cr + e11.cr + 2) >> 2);
        }
    }

    return true;
}

}  // namespace oxadel::palette
