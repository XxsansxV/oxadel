/*
 * Oxadel High-Speed Context-Modeled Entropy Engine Implementation
 */

#include "oxadel_entropy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxadel::entropy {

namespace {

constexpr uint32_t RANS_BYTE_L = 1u << 23;
constexpr uint32_t SCALE_BITS = 12;
constexpr uint32_t SCALE = 1u << SCALE_BITS;
constexpr uint8_t kSymEOB = 24;
constexpr uint8_t kCodebookTag = static_cast<uint8_t>(kNumContexts);

// Hybrid-uint magnitude table:
//   sym 0     -> 0 (0 extra bits)
//   sym 1..23 -> nonzero magnitude + 1 sign bit (covers |v| up to 540,672)
//   sym 24    -> EOB (end of 4x4 block)
constexpr uint32_t kSymBase[24] = {
    0,
    1, 2, 3, 4,
    5, 7,
    9, 13,
    17, 25,
    33, 49,
    65, 97,
    129, 193,
    257, 513, 1025, 2049, 4097, 8193, 16385
};

constexpr uint8_t kSymMagBits[24] = {
    0,
    0, 0, 0, 0,
    1, 1,
    2, 2,
    3, 3,
    4, 4,
    5, 5,
    6, 6,
    8, 9, 10, 11, 12, 13, 19
};

struct RansSymbol {
    uint16_t start;
    uint16_t freq;
};

inline int32_t paeth_pred(int32_t a, int32_t b, int32_t c) {
    const int64_t p = static_cast<int64_t>(a) + b - c;
    const int64_t pa = std::abs(p - a);
    const int64_t pb = std::abs(p - b);
    const int64_t pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

inline void encode_signed_value(int32_t val, uint8_t ctx, Token& tok) {
    tok.context = ctx;
    if (val == 0) {
        tok.symbol = 0;
        tok.extra_bits = 0;
        tok.extra_bits_count = 0;
        return;
    }

    const uint8_t sign_bit = (val < 0) ? 1u : 0u;
    const uint32_t av = (val < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(val))
                                  : static_cast<uint32_t>(val);

    uint8_t sym = 23;
    if (av <= 4) {
        sym = static_cast<uint8_t>(av);
    } else {
        for (uint8_t s = 5; s < 23; ++s) {
            if (av < kSymBase[s + 1]) {
                sym = s;
                break;
            }
        }
    }

    const uint8_t mb = kSymMagBits[sym];
    uint32_t rem = av - kSymBase[sym];
    const uint32_t max_rem = (1u << mb) - 1u;
    if (rem > max_rem) rem = max_rem;

    tok.symbol = sym;
    tok.extra_bits = (rem << 1) | sign_bit;
    tok.extra_bits_count = static_cast<uint8_t>(mb + 1);
}

inline int32_t decode_signed_value(uint8_t sym, uint32_t extra) {
    if (sym == 0) return 0;
    const uint8_t sign_bit = static_cast<uint8_t>(extra & 1u);
    const uint32_t rem = extra >> 1;
    const int32_t av = static_cast<int32_t>(kSymBase[sym] + rem);
    return sign_bit ? -av : av;
}

inline const oxadel::wavelet::SubbandRect* find_parent_band(
    const std::vector<oxadel::wavelet::SubbandRect>& bands,
    const oxadel::wavelet::SubbandRect& b) {
    if (b.orientation == 0) return nullptr;
    for (const auto& cand : bands) {
        if (cand.orientation == b.orientation && cand.level == b.level + 1) {
            return &cand;
        }
    }
    return nullptr;
}

inline uint8_t detail_coef_context(uint8_t channel_index, uint8_t level, uint8_t orientation, uint32_t act) {
    if (channel_index > 0) {
        // Chroma / Alpha detail: contexts 17..19
        return static_cast<uint8_t>(17 + (act == 0 ? 0 : (act <= 2 ? 1 : 2)));
    }
    if (orientation == 3) {
        // Luma HH: contexts 14..16
        return static_cast<uint8_t>(14 + (act == 0 ? 0 : (act <= 2 ? 1 : 2)));
    }
    // Luma HL / LH: 4 activity buckets, split between L2..5 (6..9) and L1 (10..13)
    const uint8_t bucket = (act == 0) ? 0 : (act <= 2 ? 1 : (act <= 7 ? 2 : 3));
    return static_cast<uint8_t>((level >= 2 ? 6 : 10) + bucket);
}

inline uint32_t compute_causal_activity(const int32_t* coefs,
                                        const oxadel::wavelet::SubbandRect& b,
                                        const oxadel::wavelet::SubbandRect* parent,
                                        uint32_t x, uint32_t y) {
    const size_t stride = b.total_stride;
    const uint32_t a = (x > 0) ? static_cast<uint32_t>(std::abs(coefs[static_cast<size_t>(b.y + y) * stride + (b.x + x - 1)])) : 0u;
    const uint32_t u = (y > 0) ? static_cast<uint32_t>(std::abs(coefs[static_cast<size_t>(b.y + y - 1) * stride + (b.x + x)])) : 0u;
    const uint32_t ul = (x > 0 && y > 0) ? static_cast<uint32_t>(std::abs(coefs[static_cast<size_t>(b.y + y - 1) * stride + (b.x + x - 1)])) : 0u;

    uint32_t p = 0;
    if (parent && parent->w > 0 && parent->h > 0) {
        const uint32_t px = std::min(x >> 1, parent->w - 1);
        const uint32_t py = std::min(y >> 1, parent->h - 1);
        p = static_cast<uint32_t>(std::abs(coefs[static_cast<size_t>(parent->y + py) * parent->total_stride + (parent->x + px)]));
    }

    if (b.orientation == 1) {
        // HL: strong vertical continuity
        return (u << 1) + a + (p >> 1);
    }
    if (b.orientation == 2) {
        // LH: strong horizontal continuity
        return (a << 1) + u + (p >> 1);
    }
    // HH: diagonal
    return a + u + ul + (p >> 1);
}

inline bool parent_block_is_nonzero(const int32_t* coefs,
                                    const oxadel::wavelet::SubbandRect* parent,
                                    uint32_t bx, uint32_t by, uint32_t bw, uint32_t bh) {
    if (!parent || parent->w == 0 || parent->h == 0) return false;
    const uint32_t px0 = std::min((bx * 4) >> 1, parent->w - 1);
    const uint32_t py0 = std::min((by * 4) >> 1, parent->h - 1);
    const uint32_t px1 = std::min(((bx * 4 + bw - 1) >> 1), parent->w - 1);
    const uint32_t py1 = std::min(((by * 4 + bh - 1) >> 1), parent->h - 1);
    for (uint32_t py = py0; py <= py1; ++py) {
        const int32_t* prow = coefs + static_cast<size_t>(parent->y + py) * parent->total_stride + parent->x;
        for (uint32_t px = px0; px <= px1; ++px) {
            if (prow[px] != 0) return true;
        }
    }
    return false;
}

void normalize_frequencies(const uint32_t* counts, uint32_t alphabet_size,
                           RansSymbol* symbols) {
    std::memset(symbols, 0, sizeof(RansSymbol) * alphabet_size);
    uint64_t total = 0;
    uint32_t non_zero = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        total += counts[i];
        if (counts[i] > 0) non_zero++;
    }
    if (total == 0) return;

    uint32_t scaled[kAlphabetSize] = {0};
    uint32_t current_sum = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        if (counts[i] == 0) continue;
        uint32_t f = static_cast<uint32_t>((static_cast<uint64_t>(counts[i]) * (SCALE - non_zero)) / total) + 1;
        scaled[i] = f;
        current_sum += f;
    }

    while (current_sum < SCALE) {
        uint32_t best_i = 0, best_c = 0;
        for (uint32_t i = 0; i < alphabet_size; ++i) {
            if (counts[i] > best_c) { best_c = counts[i]; best_i = i; }
        }
        scaled[best_i]++;
        current_sum++;
    }
    while (current_sum > SCALE) {
        uint32_t best_i = 0, best_f = 0;
        for (uint32_t i = 0; i < alphabet_size; ++i) {
            if (scaled[i] > 1 && scaled[i] > best_f) { best_f = scaled[i]; best_i = i; }
        }
        scaled[best_i]--;
        current_sum--;
    }

    uint32_t running_start = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        symbols[i].start = static_cast<uint16_t>(running_start);
        symbols[i].freq = static_cast<uint16_t>(scaled[i]);
        running_start += scaled[i];
    }
}

void write_freq_varint(std::vector<uint8_t>& out, uint16_t freq) {
    if (freq < 128) {
        out.push_back(static_cast<uint8_t>(freq));
    } else {
        out.push_back(static_cast<uint8_t>((freq & 0x7Fu) | 0x80u));
        out.push_back(static_cast<uint8_t>(freq >> 7));
    }
}

bool read_freq_varint(const uint8_t*& p, const uint8_t* end, uint16_t& out_freq) {
    if (p >= end) return false;
    const uint8_t b0 = *p++;
    if ((b0 & 0x80u) == 0) {
        out_freq = b0;
        return true;
    }
    if (p >= end) return false;
    const uint8_t b1 = *p++;
    out_freq = static_cast<uint16_t>((b0 & 0x7Fu) | (static_cast<uint16_t>(b1) << 7));
    return true;
}

void serialize_tables(const RansSymbol symbols[kNumContexts][kAlphabetSize], std::vector<uint8_t>& out) {
    out.push_back(kCodebookTag);
    for (int c = 0; c < kNumContexts; ++c) {
        uint8_t n_active = 0;
        for (int s = 0; s < kAlphabetSize; ++s) {
            if (symbols[c][s].freq > 0) n_active++;
        }
        out.push_back(n_active);
        for (int s = 0; s < kAlphabetSize; ++s) {
            if (symbols[c][s].freq > 0) {
                out.push_back(static_cast<uint8_t>(s));
                write_freq_varint(out, symbols[c][s].freq);
            }
        }
    }
}

bool deserialize_tables(const uint8_t*& p, const uint8_t* end,
                        RansSymbol symbols[kNumContexts][kAlphabetSize],
                        uint8_t lut[kNumContexts][SCALE],
                        bool ctx_valid[kNumContexts]) {
    if (p >= end || *p++ != kCodebookTag) return false;
    for (int c = 0; c < kNumContexts; ++c) {
        if (p >= end) return false;
        const uint8_t n_active = *p++;
        if (n_active > kAlphabetSize) return false;
        std::memset(symbols[c], 0, sizeof(RansSymbol) * kAlphabetSize);
        ctx_valid[c] = false;
        if (n_active == 0) continue;

        uint32_t running_start = 0;
        for (uint8_t i = 0; i < n_active; ++i) {
            if (p >= end) return false;
            const uint8_t sym = *p++;
            uint16_t freq = 0;
            if (!read_freq_varint(p, end, freq)) return false;
            if (sym >= kAlphabetSize || freq == 0 || symbols[c][sym].freq != 0 ||
                running_start + freq > SCALE) {
                return false;
            }
            symbols[c][sym].start = static_cast<uint16_t>(running_start);
            symbols[c][sym].freq = freq;
            if (lut) {
                for (uint32_t k = 0; k < freq; ++k) {
                    lut[c][running_start + k] = sym;
                }
            }
            running_start += freq;
        }
        if (running_start != SCALE) return false;
        ctx_valid[c] = true;
    }
    return true;
}

} // namespace

void tokenize_channel_subbands(const int32_t* coefs,
                               const std::vector<oxadel::wavelet::SubbandRect>& bands,
                               uint8_t channel_index,
                               std::vector<Token>& out_tokens,
                               uint32_t counts[kNumContexts][kAlphabetSize],
                               uint64_t& out_extra_bits) {
    size_t est_px = 0;
    for (const auto& b : bands) est_px += static_cast<size_t>(b.w) * b.h;
    if (out_tokens.capacity() < out_tokens.size() + est_px / 2 + 64) {
        out_tokens.reserve(out_tokens.size() + est_px / 2 + 64);
    }

    auto emit = [&](const Token& t) {
        out_tokens.push_back(t);
        counts[t.context][t.symbol]++;
        out_extra_bits += t.extra_bits_count;
    };

    for (const auto& b : bands) {
        if (b.w == 0 || b.h == 0) continue;

        if (b.orientation == 0) {
            // LL subband: exact reversible Paeth DPCM + 2 activity contexts (4, 5)
            std::vector<uint32_t> abs_res(static_cast<size_t>(b.w) * b.h, 0);
            for (uint32_t y = 0; y < b.h; ++y) {
                const int32_t* row = coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                const int32_t* up_row = (y > 0) ? (coefs + static_cast<size_t>(b.y + y - 1) * b.total_stride + b.x) : nullptr;
                for (uint32_t x = 0; x < b.w; ++x) {
                    int32_t pred = 0;
                    if (x > 0 && y > 0) pred = paeth_pred(row[x - 1], up_row[x], up_row[x - 1]);
                    else if (x > 0) pred = row[x - 1];
                    else if (y > 0) pred = up_row[x];

                    const int32_t res = row[x] - pred;
                    const uint32_t lr = (x > 0) ? abs_res[static_cast<size_t>(y) * b.w + (x - 1)] : 0u;
                    const uint32_t ur = (y > 0) ? abs_res[static_cast<size_t>(y - 1) * b.w + x] : 0u;
                    const uint8_t ctx = (lr + ur > 2) ? 5 : 4;

                    abs_res[static_cast<size_t>(y) * b.w + x] = static_cast<uint32_t>(std::abs(res));
                    Token tok;
                    encode_signed_value(res, ctx, tok);
                    emit(tok);
                }
            }
            continue;
        }

        // Detail subband: 4x4 block-skip + neighbor/parent causal contexts
        const auto* parent = find_parent_band(bands, b);
        const uint32_t nbx = (b.w + 3) / 4;
        const uint32_t nby = (b.h + 3) / 4;
        std::vector<uint8_t> blk_nz(static_cast<size_t>(nbx) * nby, 0);

        for (uint32_t by = 0; by < nby; ++by) {
            const uint32_t y0 = by * 4;
            const uint32_t bh = std::min<uint32_t>(4, b.h - y0);
            for (uint32_t bx = 0; bx < nbx; ++bx) {
                const uint32_t x0 = bx * 4;
                const uint32_t bw = std::min<uint32_t>(4, b.w - x0);
                const uint32_t blk_pixels = bw * bh;

                int last_nz = -1;
                for (uint32_t ly = 0; ly < bh; ++ly) {
                    const int32_t* row = coefs + static_cast<size_t>(b.y + y0 + ly) * b.total_stride + (b.x + x0);
                    for (uint32_t lx = 0; lx < bw; ++lx) {
                        if (row[lx] != 0) last_nz = static_cast<int>(ly * bw + lx);
                    }
                }

                const uint8_t left_nz = (bx > 0) ? blk_nz[static_cast<size_t>(by) * nbx + (bx - 1)] : 0;
                const uint8_t up_nz   = (by > 0) ? blk_nz[static_cast<size_t>(by - 1) * nbx + bx] : 0;
                const uint8_t par_nz  = parent_block_is_nonzero(coefs, parent, bx, by, bw, bh) ? 1 : 0;
                const uint8_t sig_ctx = static_cast<uint8_t>(left_nz + up_nz + par_nz);

                if (last_nz < 0) {
                    emit({0, sig_ctx, 0, 0});
                    continue;
                }

                blk_nz[static_cast<size_t>(by) * nbx + bx] = 1;
                emit({1, sig_ctx, 0, 0});

                for (uint32_t idx = 0; idx <= static_cast<uint32_t>(last_nz); ++idx) {
                    const uint32_t ly = idx / bw;
                    const uint32_t lx = idx % bw;
                    const uint32_t x = x0 + lx;
                    const uint32_t y = y0 + ly;
                    const int32_t v = coefs[static_cast<size_t>(b.y + y) * b.total_stride + (b.x + x)];
                    const uint32_t act = compute_causal_activity(coefs, b, parent, x, y);
                    const uint8_t ctx = detail_coef_context(channel_index, b.level, b.orientation, act);
                    Token tok;
                    encode_signed_value(v, ctx, tok);
                    emit(tok);
                }

                if (static_cast<uint32_t>(last_nz) + 1 < blk_pixels) {
                    const uint32_t next_idx = static_cast<uint32_t>(last_nz) + 1;
                    const uint32_t x = x0 + (next_idx % bw);
                    const uint32_t y = y0 + (next_idx / bw);
                    const uint32_t act = compute_causal_activity(coefs, b, parent, x, y);
                    const uint8_t ctx = detail_coef_context(channel_index, b.level, b.orientation, act);
                    emit({kSymEOB, ctx, 0, 0});
                }
            }
        }
    }
}

double estimate_entropy_bytes(const uint32_t counts[kNumContexts][kAlphabetSize],
                              uint64_t extra_bits) {
    double bits = static_cast<double>(extra_bits);
    for (int c = 0; c < kNumContexts; ++c) {
        uint32_t tot = 0;
        for (int s = 0; s < kAlphabetSize; ++s) tot += counts[c][s];
        if (tot == 0) continue;
        const double log_tot = std::log2(static_cast<double>(tot));
        for (int s = 0; s < kAlphabetSize; ++s) {
            if (counts[c][s] > 0) {
                bits += static_cast<double>(counts[c][s]) *
                        (log_tot - std::log2(static_cast<double>(counts[c][s])));
            }
        }
    }
    return bits * 0.125 + 12.0; // +12B tile stream framing overhead
}

double estimate_codebook_bytes(const uint32_t counts[kNumContexts][kAlphabetSize]) {
    size_t bytes = 1; // kCodebookTag
    for (int c = 0; c < kNumContexts; ++c) {
        bytes += 1; // n_active
        uint32_t tot = 0;
        for (int s = 0; s < kAlphabetSize; ++s) tot += counts[c][s];
        if (tot == 0) continue;
        for (int s = 0; s < kAlphabetSize; ++s) {
            if (counts[c][s] > 0) {
                const uint64_t approx_freq = (static_cast<uint64_t>(counts[c][s]) * SCALE) / tot;
                bytes += (approx_freq < 128) ? 2u : 3u;
            }
        }
    }
    return static_cast<double>(bytes);
}

std::vector<uint8_t> build_shared_codebook(const uint32_t counts[kNumContexts][kAlphabetSize]) {
    RansSymbol symbols[kNumContexts][kAlphabetSize];
    for (int c = 0; c < kNumContexts; ++c) {
        normalize_frequencies(counts[c], kAlphabetSize, symbols[c]);
    }
    std::vector<uint8_t> cb;
    cb.reserve(512);
    serialize_tables(symbols, cb);
    return cb;
}

bool compile_encoded_codebook(const uint8_t* data, size_t size, EncodedCodebook& out) {
    if (!data || size == 0) return false;
    RansSymbol symbols[kNumContexts][kAlphabetSize];
    bool ctx_valid[kNumContexts] = {false};
    const uint8_t* p = data;
    const uint8_t* end = data + size;
    if (!deserialize_tables(p, end, symbols, nullptr, ctx_valid)) return false;

    std::memset(&out, 0, sizeof(out));
    for (int c = 0; c < kNumContexts; ++c) {
        for (int s = 0; s < kAlphabetSize; ++s) {
            const uint16_t f = symbols[c][s].freq;
            out.start[c][s] = symbols[c][s].start;
            out.freq[c][s] = f;
            out.rcp[c][s] = (f > 0) ? (((1ULL << 44) + f - 1ULL) / f) : 0ULL;
        }
    }
    return true;
}

bool compile_decoded_codebook(const uint8_t* data, size_t size, DecodedCodebook& out) {
    if (!data || size == 0) return false;
    RansSymbol symbols[kNumContexts][kAlphabetSize];
    const uint8_t* p = data;
    const uint8_t* end = data + size;
    if (!deserialize_tables(p, end, symbols, out.lut, out.ctx_valid)) return false;

    for (int c = 0; c < kNumContexts; ++c) {
        for (int s = 0; s < kAlphabetSize; ++s) {
            out.start[c][s] = symbols[c][s].start;
            out.freq[c][s] = symbols[c][s].freq;
        }
    }
    return true;
}

std::vector<uint8_t> encode_tokens(
    const std::vector<Token>& all_tokens,
    const uint32_t local_counts[kNumContexts][kAlphabetSize],
    uint8_t num_channels,
    const std::vector<uint8_t>* shared_codebook,
    const EncodedCodebook* precompiled) {

    EncodedCodebook local_ec{};
    const EncodedCodebook* ec = precompiled;
    std::vector<uint8_t> local_cb;
    const bool use_shared = (precompiled != nullptr) || (shared_codebook != nullptr && !shared_codebook->empty());

    if (!ec) {
        if (use_shared) {
            if (!compile_encoded_codebook(shared_codebook->data(), shared_codebook->size(), local_ec)) {
                throw std::runtime_error("invalid shared codebook passed to encode_tokens");
            }
        } else {
            RansSymbol symbols[kNumContexts][kAlphabetSize];
            for (int c = 0; c < kNumContexts; ++c) {
                normalize_frequencies(local_counts[c], kAlphabetSize, symbols[c]);
                for (int s = 0; s < kAlphabetSize; ++s) {
                    const uint16_t f = symbols[c][s].freq;
                    local_ec.start[c][s] = symbols[c][s].start;
                    local_ec.freq[c][s] = f;
                    local_ec.rcp[c][s] = (f > 0) ? (((1ULL << 44) + f - 1ULL) / f) : 0ULL;
                }
            }
            serialize_tables(symbols, local_cb);
        }
        ec = &local_ec;
    }

    // 1. Pack Extra Bits (64-bit bit buffer safely handles up to 20 bits per token)
    std::vector<uint8_t> extra_bytes;
    extra_bytes.reserve(all_tokens.size() / 2 + 16);
    uint64_t bit_buf = 0;
    int bit_cnt = 0;
    for (const auto& t : all_tokens) {
        if (t.extra_bits_count > 0) {
            bit_buf |= (static_cast<uint64_t>(t.extra_bits) << bit_cnt);
            bit_cnt += t.extra_bits_count;
            while (bit_cnt >= 8) {
                extra_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        }
    }
    if (bit_cnt > 0) {
        extra_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFFu));
    }

    // 2. Division-Free Reciprocal rANS Encode Backwards
    std::vector<uint8_t> rans_raw(all_tokens.size() * 2 + 1024);
    uint8_t* pptr = rans_raw.data() + rans_raw.size();
    uint32_t r = RANS_BYTE_L;

    for (size_t i = all_tokens.size(); i > 0; --i) {
        const auto& tok = all_tokens[i - 1];
        if (tok.context >= kNumContexts || tok.symbol >= kAlphabetSize) {
            throw std::runtime_error("token out of range");
        }
        const uint32_t start = ec->start[tok.context][tok.symbol];
        const uint32_t freq  = ec->freq[tok.context][tok.symbol];
        const uint64_t rcp   = ec->rcp[tok.context][tok.symbol];
        if (freq == 0) {
            throw std::runtime_error("rANS symbol missing from codebook");
        }

        const uint32_t x_max = ((RANS_BYTE_L >> SCALE_BITS) << 8) * freq;
        if (r >= x_max) {
            *--pptr = static_cast<uint8_t>(r & 0xFFu);
            r >>= 8;
            if (r >= x_max) {
                *--pptr = static_cast<uint8_t>(r & 0xFFu);
                r >>= 8;
            }
        }
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(r) * rcp) >> 44);
        const uint32_t rem = r - q * freq;
        r = (q << SCALE_BITS) + rem + start;
    }

    *--pptr = static_cast<uint8_t>(r & 0xFFu);
    *--pptr = static_cast<uint8_t>((r >> 8) & 0xFFu);
    *--pptr = static_cast<uint8_t>((r >> 16) & 0xFFu);
    *--pptr = static_cast<uint8_t>((r >> 24) & 0xFFu);

    const size_t rans_size = static_cast<size_t>((rans_raw.data() + rans_raw.size()) - pptr);

    // 3. Serialize Compact Tile Payload
    std::vector<uint8_t> out;
    out.reserve(6 + local_cb.size() + extra_bytes.size() + rans_size);
    out.push_back(num_channels);
    out.push_back(use_shared ? 1u : 0u);
    if (!use_shared) {
        out.insert(out.end(), local_cb.begin(), local_cb.end());
    }

    const uint32_t extra_sz = static_cast<uint32_t>(extra_bytes.size());
    out.push_back(static_cast<uint8_t>(extra_sz & 0xFFu));
    out.push_back(static_cast<uint8_t>((extra_sz >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((extra_sz >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((extra_sz >> 24) & 0xFFu));

    out.insert(out.end(), extra_bytes.begin(), extra_bytes.end());
    out.insert(out.end(), pptr, pptr + rans_size);
    return out;
}

std::vector<uint8_t> encode_wavelet_planes(
    const std::vector<const int32_t*>& channels_coefs,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    const std::vector<uint8_t>* shared_codebook) {

    std::vector<Token> all_tokens;
    uint32_t counts[kNumContexts][kAlphabetSize] = {{0}};
    uint64_t extra_bits = 0;

    for (size_t c = 0; c < channels_coefs.size(); ++c) {
        tokenize_channel_subbands(channels_coefs[c], bands_per_channel[c],
                                  static_cast<uint8_t>(c), all_tokens, counts, extra_bits);
    }

    return encode_tokens(all_tokens, counts, static_cast<uint8_t>(channels_coefs.size()), shared_codebook, nullptr);
}

bool decode_wavelet_planes(
    const uint8_t* compressed_data, size_t compressed_size,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    std::vector<int32_t*>& out_channels_coefs,
    const std::vector<uint8_t>* shared_codebook,
    const DecodedCodebook* precompiled) {

    if (!compressed_data || compressed_size < 10) return false;

    const uint8_t* ptr = compressed_data;
    const uint8_t* end = compressed_data + compressed_size;

    const uint8_t num_channels = *ptr++;
    const uint8_t use_shared = *ptr++;
    if (num_channels != bands_per_channel.size() || num_channels != out_channels_coefs.size()) {
        return false;
    }

    DecodedCodebook local_dc;
    const DecodedCodebook* dc = nullptr;

    if (use_shared == 1) {
        if (precompiled) {
            dc = precompiled;
        } else {
            if (!shared_codebook || !compile_decoded_codebook(shared_codebook->data(), shared_codebook->size(), local_dc)) {
                return false;
            }
            dc = &local_dc;
        }
    } else if (use_shared == 0) {
        RansSymbol symbols[kNumContexts][kAlphabetSize];
        if (!deserialize_tables(ptr, end, symbols, local_dc.lut, local_dc.ctx_valid)) {
            return false;
        }
        for (int c = 0; c < kNumContexts; ++c) {
            for (int s = 0; s < kAlphabetSize; ++s) {
                local_dc.start[c][s] = symbols[c][s].start;
                local_dc.freq[c][s] = symbols[c][s].freq;
            }
        }
        dc = &local_dc;
    } else {
        return false;
    }

    if (static_cast<size_t>(end - ptr) < 4) return false;
    const uint32_t extra_sz = static_cast<uint32_t>(ptr[0]) |
                              (static_cast<uint32_t>(ptr[1]) << 8) |
                              (static_cast<uint32_t>(ptr[2]) << 16) |
                              (static_cast<uint32_t>(ptr[3]) << 24);
    ptr += 4;

    if (static_cast<size_t>(end - ptr) < extra_sz) return false;
    const uint8_t* extra_ptr = ptr;
    ptr += extra_sz;

    if (static_cast<size_t>(end - ptr) < 4) return false;
    uint32_t r = (static_cast<uint32_t>(ptr[0]) << 24) |
                 (static_cast<uint32_t>(ptr[1]) << 16) |
                 (static_cast<uint32_t>(ptr[2]) << 8) |
                 static_cast<uint32_t>(ptr[3]);
    ptr += 4;

    // 64-bit extra-bits reader
    size_t extra_byte_idx = 0;
    uint64_t bit_buf = 0;
    int bit_cnt = 0;

    auto read_extra_bits = [&](uint8_t count) -> uint32_t {
        if (count == 0) return 0;
        while (bit_cnt < count && extra_byte_idx < extra_sz) {
            bit_buf |= (static_cast<uint64_t>(extra_ptr[extra_byte_idx++]) << bit_cnt);
            bit_cnt += 8;
        }
        const uint32_t val = static_cast<uint32_t>(bit_buf & ((1ULL << count) - 1ULL));
        bit_buf >>= count;
        bit_cnt -= count;
        return val;
    };

    auto decode_sym = [&](uint8_t ctx, uint8_t& out_sym) -> bool {
        if (ctx >= kNumContexts || !dc->ctx_valid[ctx]) return false;
        const uint32_t slot = r & (SCALE - 1);
        const uint8_t s = dc->lut[ctx][slot];
        if (s >= kAlphabetSize) return false;
        const uint32_t freq = dc->freq[ctx][s];
        const uint32_t start = dc->start[ctx][s];
        if (freq == 0) return false;
        r = freq * (r >> SCALE_BITS) + (slot - start);
        while (r < RANS_BYTE_L && ptr < end) {
            r = (r << 8) | *ptr++;
        }
        out_sym = s;
        return true;
    };

    // Streaming causal decode directly into output coefficient buffers
    for (uint8_t c = 0; c < num_channels; ++c) {
        int32_t* coefs = out_channels_coefs[c];
        const auto& bands = bands_per_channel[c];

        for (const auto& b : bands) {
            if (b.w == 0 || b.h == 0) continue;

            // Zero subband rectangle first so skipped blocks / EOB tails are clean zeros
            for (uint32_t y = 0; y < b.h; ++y) {
                std::memset(coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x,
                            0, static_cast<size_t>(b.w) * sizeof(int32_t));
            }

            if (b.orientation == 0) {
                std::vector<uint32_t> abs_res(static_cast<size_t>(b.w) * b.h, 0);
                for (uint32_t y = 0; y < b.h; ++y) {
                    int32_t* row = coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
                    const int32_t* up_row = (y > 0) ? (coefs + static_cast<size_t>(b.y + y - 1) * b.total_stride + b.x) : nullptr;
                    for (uint32_t x = 0; x < b.w; ++x) {
                        const uint32_t lr = (x > 0) ? abs_res[static_cast<size_t>(y) * b.w + (x - 1)] : 0u;
                        const uint32_t ur = (y > 0) ? abs_res[static_cast<size_t>(y - 1) * b.w + x] : 0u;
                        const uint8_t ctx = (lr + ur > 2) ? 5 : 4;

                        uint8_t sym = 0;
                        if (!decode_sym(ctx, sym) || sym >= kSymEOB) return false;
                        int32_t res = 0;
                        if (sym > 0) {
                            const uint32_t extra = read_extra_bits(static_cast<uint8_t>(kSymMagBits[sym] + 1));
                            res = decode_signed_value(sym, extra);
                        }

                        int32_t pred = 0;
                        if (x > 0 && y > 0) pred = paeth_pred(row[x - 1], up_row[x], up_row[x - 1]);
                        else if (x > 0) pred = row[x - 1];
                        else if (y > 0) pred = up_row[x];

                        const int64_t val = static_cast<int64_t>(pred) + res;
                        row[x] = static_cast<int32_t>(std::clamp<int64_t>(val, -2000000LL, 2000000LL));
                        abs_res[static_cast<size_t>(y) * b.w + x] = static_cast<uint32_t>(std::abs(res));
                    }
                }
                continue;
            }

            const auto* parent = find_parent_band(bands, b);
            const uint32_t nbx = (b.w + 3) / 4;
            const uint32_t nby = (b.h + 3) / 4;
            std::vector<uint8_t> blk_nz(static_cast<size_t>(nbx) * nby, 0);

            for (uint32_t by = 0; by < nby; ++by) {
                const uint32_t y0 = by * 4;
                const uint32_t bh = std::min<uint32_t>(4, b.h - y0);
                for (uint32_t bx = 0; bx < nbx; ++bx) {
                    const uint32_t x0 = bx * 4;
                    const uint32_t bw = std::min<uint32_t>(4, b.w - x0);
                    const uint32_t blk_pixels = bw * bh;

                    const uint8_t left_nz = (bx > 0) ? blk_nz[static_cast<size_t>(by) * nbx + (bx - 1)] : 0;
                    const uint8_t up_nz   = (by > 0) ? blk_nz[static_cast<size_t>(by - 1) * nbx + bx] : 0;
                    const uint8_t par_nz  = parent_block_is_nonzero(coefs, parent, bx, by, bw, bh) ? 1 : 0;
                    const uint8_t sig_ctx = static_cast<uint8_t>(left_nz + up_nz + par_nz);

                    uint8_t sig = 0;
                    if (!decode_sym(sig_ctx, sig)) return false;
                    if (sig == 0) continue;
                    if (sig != 1) return false;

                    blk_nz[static_cast<size_t>(by) * nbx + bx] = 1;

                    for (uint32_t idx = 0; idx < blk_pixels; ++idx) {
                        const uint32_t ly = idx / bw;
                        const uint32_t lx = idx % bw;
                        const uint32_t x = x0 + lx;
                        const uint32_t y = y0 + ly;
                        const uint32_t act = compute_causal_activity(coefs, b, parent, x, y);
                        const uint8_t ctx = detail_coef_context(c, b.level, b.orientation, act);

                        uint8_t sym = 0;
                        if (!decode_sym(ctx, sym)) return false;
                        if (sym == kSymEOB) break;
                        if (sym > 0) {
                            const uint32_t extra = read_extra_bits(static_cast<uint8_t>(kSymMagBits[sym] + 1));
                            coefs[static_cast<size_t>(b.y + y) * b.total_stride + (b.x + x)] = decode_signed_value(sym, extra);
                        }
                    }
                }
            }
        }
    }

    return true;
}

} // namespace oxadel::entropy
