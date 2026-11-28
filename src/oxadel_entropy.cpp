/*
 * Oxadel High-Speed Entropy Engine Implementation
 */

#include "oxadel_entropy.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxadel::entropy {

namespace {

constexpr uint32_t RANS_BYTE_L = 1u << 23;
constexpr uint32_t SCALE_BITS = 12;
constexpr uint32_t SCALE = 1u << SCALE_BITS;

struct RansSymbol {
    uint16_t start;
    uint16_t freq;
};

void normalize_frequencies(const uint32_t* counts, uint32_t alphabet_size,
                           RansSymbol* symbols, uint8_t* lut) {
    uint64_t total = 0;
    uint32_t non_zero = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        total += counts[i];
        if (counts[i] > 0) non_zero++;
    }

    if (total == 0) {
        for (uint32_t i = 0; i < alphabet_size; ++i) {
            symbols[i].start = static_cast<uint16_t>((i * SCALE) / alphabet_size);
            symbols[i].freq = static_cast<uint16_t>(((i + 1) * SCALE) / alphabet_size - symbols[i].start);
        }
        if (lut) {
            for (uint32_t i = 0; i < SCALE; ++i) {
                lut[i] = static_cast<uint8_t>((i * alphabet_size) / SCALE);
            }
        }
        return;
    }

    std::vector<uint32_t> scaled_freq(alphabet_size, 0);
    uint32_t current_sum = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        if (counts[i] == 0) continue;
        uint32_t f = static_cast<uint32_t>((static_cast<uint64_t>(counts[i]) * (SCALE - non_zero)) / total) + 1;
        scaled_freq[i] = f;
        current_sum += f;
    }

    while (current_sum < SCALE) {
        uint32_t best_i = 0, best_c = 0;
        for (uint32_t i = 0; i < alphabet_size; ++i) {
            if (counts[i] > best_c) { best_c = counts[i]; best_i = i; }
        }
        scaled_freq[best_i]++;
        current_sum++;
    }
    while (current_sum > SCALE) {
        uint32_t best_i = 0, best_f = 0;
        for (uint32_t i = 0; i < alphabet_size; ++i) {
            if (scaled_freq[i] > 1 && scaled_freq[i] > best_f) { best_f = scaled_freq[i]; best_i = i; }
        }
        scaled_freq[best_i]--;
        current_sum--;
    }

    uint32_t running_start = 0;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        symbols[i].start = static_cast<uint16_t>(running_start);
        symbols[i].freq = static_cast<uint16_t>(scaled_freq[i]);
        if (lut) {
            for (uint32_t s = 0; s < scaled_freq[i]; ++s) {
                lut[running_start + s] = static_cast<uint8_t>(i);
            }
        }
        running_start += scaled_freq[i];
    }
}

inline void encode_token(uint8_t run, int32_t val, Token& tok) {
    assert(val != 0);
    assert(run < 16);
    const uint32_t abs_v = std::abs(val);
    const uint8_t sign_bit = (val < 0) ? 1 : 0;

    if (abs_v == 1) {
        tok.symbol = 2 + (run << 1) + sign_bit;
        tok.extra_bits = 0;
        tok.extra_bits_count = 0;
        return;
    }
    if (abs_v == 2) {
        tok.symbol = 34 + (run << 1) + sign_bit;
        tok.extra_bits = 0;
        tok.extra_bits_count = 0;
        return;
    }
    if (abs_v == 3) {
        tok.symbol = 66 + (run << 1) + sign_bit;
        tok.extra_bits = 0;
        tok.extra_bits_count = 0;
        return;
    }
    if (abs_v == 4) {
        tok.symbol = 98 + (run << 1) + sign_bit;
        tok.extra_bits = 0;
        tok.extra_bits_count = 0;
        return;
    }

    // abs_v >= 5 (7 categories fitting within 256 symbols)
    static const uint32_t cat_base[7] = {5, 7, 11, 27, 59, 123, 251};
    static const uint8_t cat_bits[7]  = {1, 2,  4,  5,  6,   7,  14};

    uint8_t cat = 6;
    for (int c = 0; c < 6; ++c) {
        if (abs_v < cat_base[c + 1]) {
            cat = c;
            break;
        }
    }

    tok.symbol = 130 + run * 7 + cat;

    uint32_t rem = abs_v - cat_base[cat];
    if (rem > ((1u << cat_bits[cat]) - 1)) rem = (1u << cat_bits[cat]) - 1;

    tok.extra_bits = static_cast<uint16_t>((rem << 1) | sign_bit);
    tok.extra_bits_count = cat_bits[cat] + 1;
}

inline int32_t decode_token(uint8_t sym, uint16_t extra) {
    if (sym == 0) return 0; // EOB
    if (sym >= 2 && sym < 34) {
        uint8_t sign_bit = (sym - 2) & 1;
        return sign_bit ? -1 : 1;
    }
    if (sym >= 34 && sym < 66) {
        uint8_t sign_bit = (sym - 34) & 1;
        return sign_bit ? -2 : 2;
    }
    if (sym >= 66 && sym < 98) {
        uint8_t sign_bit = (sym - 66) & 1;
        return sign_bit ? -3 : 3;
    }
    if (sym >= 98 && sym < 130) {
        uint8_t sign_bit = (sym - 98) & 1;
        return sign_bit ? -4 : 4;
    }

    static const uint32_t cat_base[7] = {5, 7, 11, 27, 59, 123, 251};

    uint8_t rem_sym = sym - 130;
    uint8_t cat = rem_sym % 7;
    uint8_t sign_bit = extra & 1;
    uint32_t rem = extra >> 1;

    int32_t abs_v = static_cast<int32_t>(cat_base[cat] + rem);
    return sign_bit ? -abs_v : abs_v;
}

inline uint8_t get_run(uint8_t sym) {
    if (sym == 0) return 0;
    if (sym == 1) return 16; // ZRL
    if (sym == 242) return 32;
    if (sym == 243) return 64;
    if (sym >= 2 && sym < 34) return (sym - 2) >> 1;
    if (sym >= 34 && sym < 66) return (sym - 34) >> 1;
    if (sym >= 66 && sym < 98) return (sym - 66) >> 1;
    if (sym >= 98 && sym < 130) return (sym - 98) >> 1;
    if (sym >= 130 && sym < 242) return (sym - 130) / 7;
    return 0;
}

struct HeaderSym {
    uint8_t sym;
    uint16_t freq;
};

} // namespace

std::vector<Token> tokenize_subbands(const int32_t* coefs,
                                     const std::vector<oxadel::wavelet::SubbandRect>& bands,
                                     uint8_t channel_index) {
    std::vector<Token> tokens;

    for (const auto& b : bands) {
        const uint8_t ctx = (b.orientation == 0) ? 0 : (channel_index > 0 ? 3 : (b.orientation == 3 ? 2 : 1));

        std::vector<int32_t> sub_coefs(b.w * b.h);
        for (uint32_t y = 0; y < b.h; ++y) {
            const int32_t* row = coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                sub_coefs[y * b.w + x] = row[x];
            }
        }

        int last_nz = static_cast<int>(sub_coefs.size()) - 1;
        while (last_nz >= 0 && sub_coefs[last_nz] == 0) {
            --last_nz;
        }

        if (last_nz < 0) {
            tokens.push_back({0, 0, 0, ctx}); // Whole band is zero!
            continue;
        }

        uint32_t zero_run = 0;
        for (int i = 0; i <= last_nz; ++i) {
            const int32_t v = sub_coefs[i];
            if (v == 0) {
                zero_run++;
            } else {
                while (zero_run >= 64) {
                    tokens.push_back({243, 0, 0, ctx}); // ZRL_64
                    zero_run -= 64;
                }
                while (zero_run >= 32) {
                    tokens.push_back({242, 0, 0, ctx}); // ZRL_32
                    zero_run -= 32;
                }
                while (zero_run >= 16) {
                    tokens.push_back({1, 0, 0, ctx}); // ZRL_16
                    zero_run -= 16;
                }
                Token tok;
                encode_token(static_cast<uint8_t>(zero_run), v, tok);
                tok.context = ctx;
                tokens.push_back(tok);
                zero_run = 0;
            }
        }

        if (last_nz < static_cast<int>(sub_coefs.size()) - 1) {
            tokens.push_back({0, 0, 0, ctx}); // EOB
        }
    }

    return tokens;
}

void detokenize_subbands(const std::vector<Token>& tokens,
                         const std::vector<oxadel::wavelet::SubbandRect>& bands,
                         int32_t* coefs) {
    size_t tok_idx = 0;

    for (const auto& b : bands) {
        std::vector<int32_t> sub_coefs(b.w * b.h, 0);
        size_t coef_idx = 0;

        while (coef_idx < sub_coefs.size() && tok_idx < tokens.size()) {
            const auto& tok = tokens[tok_idx++];
            const uint8_t sym = tok.symbol;

            if (sym == 0) {
                break;
            } else if (sym == 1) {
                coef_idx += 16;
            } else if (sym == 242) {
                coef_idx += 32;
            } else if (sym == 243) {
                coef_idx += 64;
            } else {
                const uint8_t run = get_run(sym);
                coef_idx += run;
                if (coef_idx < sub_coefs.size()) {
                    sub_coefs[coef_idx++] = decode_token(sym, tok.extra_bits);
                }
            }
        }

        for (uint32_t y = 0; y < b.h; ++y) {
            int32_t* row = coefs + static_cast<size_t>(b.y + y) * b.total_stride + b.x;
            for (uint32_t x = 0; x < b.w; ++x) {
                row[x] = sub_coefs[y * b.w + x];
            }
        }
    }
}

std::vector<uint8_t> build_shared_codebook_4ctx(const uint32_t counts[4][256]) {
    RansSymbol symbols[4][256];
    for (int c = 0; c < 4; ++c) {
        normalize_frequencies(counts[c], 256, symbols[c], nullptr);
    }

    std::vector<uint8_t> cb;
    cb.push_back(4); // Tag: 4 contexts
    for (int c = 0; c < 4; ++c) {
        std::vector<HeaderSym> active_syms;
        for (uint32_t i = 0; i < 256; ++i) {
            if (symbols[c][i].freq > 0) {
                active_syms.push_back({static_cast<uint8_t>(i), symbols[c][i].freq});
            }
        }
        const uint16_t n_active = static_cast<uint16_t>(active_syms.size());
        cb.push_back(static_cast<uint8_t>(n_active & 0xFF));
        cb.push_back(static_cast<uint8_t>((n_active >> 8) & 0xFF));
        for (const auto& as : active_syms) {
            cb.push_back(as.sym);
            cb.push_back(static_cast<uint8_t>(as.freq & 0xFF));
            cb.push_back(static_cast<uint8_t>((as.freq >> 8) & 0xFF));
        }
    }
    return cb;
}

std::vector<uint8_t> build_shared_codebook(const uint32_t* counts, size_t alphabet_size) {
    if (!counts || alphabet_size == 0) return {};

    RansSymbol symbols[256];
    normalize_frequencies(counts, static_cast<uint32_t>(alphabet_size), symbols, nullptr);

    std::vector<HeaderSym> active_syms;
    for (uint32_t i = 0; i < alphabet_size; ++i) {
        if (symbols[i].freq > 0) {
            active_syms.push_back({static_cast<uint8_t>(i), symbols[i].freq});
        }
    }

    std::vector<uint8_t> cb;
    const uint16_t n_active = static_cast<uint16_t>(active_syms.size());
    cb.push_back(static_cast<uint8_t>(n_active & 0xFF));
    cb.push_back(static_cast<uint8_t>((n_active >> 8) & 0xFF));

    for (const auto& as : active_syms) {
        cb.push_back(as.sym);
        cb.push_back(static_cast<uint8_t>(as.freq & 0xFF));
        cb.push_back(static_cast<uint8_t>((as.freq >> 8) & 0xFF));
    }

    return cb;
}

std::vector<uint8_t> encode_tokens(
    const std::vector<Token>& all_tokens,
    const std::vector<uint32_t>& tokens_per_channel,
    const std::vector<uint8_t>* shared_codebook) {

    if (all_tokens.empty()) return {};

    const bool use_shared = (shared_codebook != nullptr && shared_codebook->size() >= 2);
    bool is_4ctx = false;
    RansSymbol ctx_symbols[4][256];
    RansSymbol single_symbols[256];
    std::vector<HeaderSym> active_syms;

    if (use_shared && (*shared_codebook)[0] == 4) {
        is_4ctx = true;
        const uint8_t* cb_ptr = shared_codebook->data() + 1;
        const uint8_t* cb_end = shared_codebook->data() + shared_codebook->size();
        for (int c = 0; c < 4; ++c) {
            if (static_cast<size_t>(cb_end - cb_ptr) < 2) {
                throw std::runtime_error("truncated 4-context shared codebook");
            }
            const uint16_t n_active = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
            cb_ptr += 2;
            if (n_active > 256 || static_cast<size_t>(cb_end - cb_ptr) < static_cast<size_t>(n_active) * 3) {
                throw std::runtime_error("corrupt 4-context shared codebook");
            }
            std::memset(ctx_symbols[c], 0, sizeof(ctx_symbols[c]));
            uint32_t running_start = 0;
            for (uint16_t i = 0; i < n_active; ++i) {
                uint8_t sym = *cb_ptr++;
                uint16_t freq = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
                cb_ptr += 2;
                if (freq == 0 || running_start + freq > SCALE) {
                    throw std::runtime_error("invalid frequency in 4-context shared codebook");
                }
                ctx_symbols[c][sym].start = static_cast<uint16_t>(running_start);
                ctx_symbols[c][sym].freq = freq;
                running_start += freq;
            }
            if (running_start != SCALE) {
                throw std::runtime_error("4-context shared codebook frequencies do not sum to SCALE");
            }
        }
    } else if (use_shared) {
        const uint8_t* cb_ptr = shared_codebook->data();
        const uint8_t* cb_end = shared_codebook->data() + shared_codebook->size();
        const uint16_t n_active = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
        cb_ptr += 2;
        if (n_active > 256 || static_cast<size_t>(cb_end - cb_ptr) < static_cast<size_t>(n_active) * 3) {
            throw std::runtime_error("corrupt single-context shared codebook");
        }
        std::memset(single_symbols, 0, sizeof(single_symbols));
        uint32_t running_start = 0;
        for (uint16_t i = 0; i < n_active; ++i) {
            uint8_t sym = *cb_ptr++;
            uint16_t freq = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
            cb_ptr += 2;
            if (freq == 0 || running_start + freq > SCALE) {
                throw std::runtime_error("invalid frequency in shared codebook");
            }
            single_symbols[sym].start = static_cast<uint16_t>(running_start);
            single_symbols[sym].freq = freq;
            running_start += freq;
        }
        if (running_start != SCALE) {
            throw std::runtime_error("shared codebook frequencies do not sum to SCALE");
        }
    } else {
        uint32_t counts[256] = {0};
        for (const auto& t : all_tokens) {
            counts[t.symbol]++;
        }
        uint8_t lut[SCALE];
        normalize_frequencies(counts, 256, single_symbols, lut);

        for (uint32_t i = 0; i < 256; ++i) {
            if (single_symbols[i].freq > 0) {
                active_syms.push_back({static_cast<uint8_t>(i), single_symbols[i].freq});
            }
        }
    }

    // 3. Pack Extra Bits
    std::vector<uint8_t> extra_bytes;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;
    for (const auto& t : all_tokens) {
        if (t.extra_bits_count > 0) {
            bit_buf |= (static_cast<uint32_t>(t.extra_bits) << bit_cnt);
            bit_cnt += t.extra_bits_count;
            while (bit_cnt >= 8) {
                extra_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFF));
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        }
    }
    if (bit_cnt > 0) {
        extra_bytes.push_back(static_cast<uint8_t>(bit_buf & 0xFF));
    }

    // 4. rANS Encode Symbols Backwards with Context Selection
    std::vector<uint8_t> rans_raw(all_tokens.size() * 2 + 1024);
    uint8_t* pptr = rans_raw.data() + rans_raw.size();
    uint32_t r = RANS_BYTE_L;

    for (size_t i = all_tokens.size(); i > 0; --i) {
        const auto& tok = all_tokens[i - 1];
        uint8_t s = tok.symbol;
        const uint8_t ctx = (tok.context < 4) ? tok.context : 0;
        const RansSymbol* sym_table = is_4ctx ? ctx_symbols[ctx] : single_symbols;
        uint32_t start = sym_table[s].start;
        uint32_t freq = sym_table[s].freq;
        if (freq == 0) {
            throw std::runtime_error("rANS symbol missing from codebook");
        }

        uint32_t x_max = ((RANS_BYTE_L >> SCALE_BITS) << 8) * freq;
        if (r >= x_max) {
            *--pptr = static_cast<uint8_t>(r & 0xFF);
            r >>= 8;
            if (r >= x_max) {
                *--pptr = static_cast<uint8_t>(r & 0xFF);
                r >>= 8;
            }
        }
        r = ((r / freq) << SCALE_BITS) + (r % freq) + start;
    }

    *--pptr = static_cast<uint8_t>(r & 0xFF);
    *--pptr = static_cast<uint8_t>((r >> 8) & 0xFF);
    *--pptr = static_cast<uint8_t>((r >> 16) & 0xFF);
    *--pptr = static_cast<uint8_t>((r >> 24) & 0xFF);

    const size_t rans_size = (rans_raw.data() + rans_raw.size()) - pptr;

    // 5. Serialize Consolidated Tile Payload:
    std::vector<uint8_t> out;
    out.push_back(static_cast<uint8_t>(tokens_per_channel.size()));
    for (uint32_t tc : tokens_per_channel) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((tc >> (b * 8)) & 0xFF));
    }

    if (use_shared) {
        // n_active = 0 signals: inherit image-wide shared codebook
        out.push_back(0);
        out.push_back(0);
    } else {
        const uint16_t n_active = static_cast<uint16_t>(active_syms.size());
        out.push_back(static_cast<uint8_t>(n_active & 0xFF));
        out.push_back(static_cast<uint8_t>((n_active >> 8) & 0xFF));

        for (const auto& as : active_syms) {
            out.push_back(as.sym);
            out.push_back(static_cast<uint8_t>(as.freq & 0xFF));
            out.push_back(static_cast<uint8_t>((as.freq >> 8) & 0xFF));
        }
    }

    const uint32_t extra_sz = static_cast<uint32_t>(extra_bytes.size());
    for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((extra_sz >> (b * 8)) & 0xFF));

    out.insert(out.end(), extra_bytes.begin(), extra_bytes.end());
    out.insert(out.end(), pptr, pptr + rans_size);

    return out;
}

std::vector<uint8_t> encode_wavelet_planes(
    const std::vector<const int32_t*>& channels_coefs,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    const std::vector<uint8_t>* shared_codebook) {

    // 1. Tokenize all channels into one unified token stream with channel indices
    std::vector<Token> all_tokens;
    std::vector<uint32_t> tokens_per_channel;

    for (size_t c = 0; c < channels_coefs.size(); ++c) {
        auto toks = tokenize_subbands(channels_coefs[c], bands_per_channel[c], static_cast<uint8_t>(c));
        tokens_per_channel.push_back(static_cast<uint32_t>(toks.size()));
        all_tokens.insert(all_tokens.end(), toks.begin(), toks.end());
    }

    return encode_tokens(all_tokens, tokens_per_channel, shared_codebook);
}

bool decode_wavelet_planes(
    const uint8_t* compressed_data, size_t compressed_size,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    std::vector<int32_t*>& out_channels_coefs,
    const std::vector<uint8_t>* shared_codebook) {

    if (!compressed_data || compressed_size < 4) return false;

    const uint8_t* ptr = compressed_data;
    const uint8_t* end = compressed_data + compressed_size;

    const uint8_t num_channels = *ptr++;
    if (num_channels != bands_per_channel.size() || num_channels != out_channels_coefs.size()) {
        return false;
    }

    uint64_t max_possible_tokens = 0;
    for (const auto& ch_bands : bands_per_channel) {
        for (const auto& b : ch_bands) {
            max_possible_tokens += static_cast<uint64_t>(b.w) * b.h + 1;
        }
    }

    std::vector<uint32_t> tokens_per_channel(num_channels);
    uint64_t total_tokens_64 = 0;
    for (uint8_t c = 0; c < num_channels; ++c) {
        if (static_cast<size_t>(end - ptr) < 4) return false;
        tokens_per_channel[c] = static_cast<uint32_t>(ptr[0]) |
                                (static_cast<uint32_t>(ptr[1]) << 8) |
                                (static_cast<uint32_t>(ptr[2]) << 16) |
                                (static_cast<uint32_t>(ptr[3]) << 24);
        ptr += 4;
        total_tokens_64 += tokens_per_channel[c];
        if (total_tokens_64 > max_possible_tokens) return false;
    }
    const uint32_t total_tokens = static_cast<uint32_t>(total_tokens_64);

    if (total_tokens == 0) return true;

    if (static_cast<size_t>(end - ptr) < 2) return false;
    const uint16_t n_active = static_cast<uint16_t>(ptr[0]) | (static_cast<uint16_t>(ptr[1]) << 8);
    ptr += 2;

    bool is_4ctx = false;
    RansSymbol ctx_symbols[4][256];
    uint8_t ctx_lut[4][SCALE];
    RansSymbol single_symbols[256];
    uint8_t single_lut[SCALE];

    auto parse_table = [](const uint8_t*& p, const uint8_t* p_end, uint16_t count,
                          RansSymbol* syms, uint8_t* lut) -> bool {
        if (count == 0 || count > 256) return false;
        if (static_cast<size_t>(p_end - p) < static_cast<size_t>(count) * 3) return false;
        std::memset(syms, 0, sizeof(RansSymbol) * 256);
        uint32_t running_start = 0;
        for (uint16_t i = 0; i < count; ++i) {
            const uint8_t sym = *p++;
            const uint16_t freq = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            p += 2;
            if (freq == 0 || syms[sym].freq != 0 || running_start + freq > SCALE) return false;
            syms[sym].start = static_cast<uint16_t>(running_start);
            syms[sym].freq = freq;
            for (uint32_t s = 0; s < freq; ++s) {
                lut[running_start + s] = sym;
            }
            running_start += freq;
        }
        return running_start == SCALE;
    };

    if (n_active == 0) {
        // Use shared codebook
        if (!shared_codebook || shared_codebook->size() < 2) return false;
        const uint8_t* cb_end = shared_codebook->data() + shared_codebook->size();
        if ((*shared_codebook)[0] == 4) {
            is_4ctx = true;
            const uint8_t* cb_ptr = shared_codebook->data() + 1;
            for (int c = 0; c < 4; ++c) {
                if (static_cast<size_t>(cb_end - cb_ptr) < 2) return false;
                const uint16_t cb_active = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
                cb_ptr += 2;
                if (!parse_table(cb_ptr, cb_end, cb_active, ctx_symbols[c], ctx_lut[c])) {
                    return false;
                }
            }
        } else {
            const uint8_t* cb_ptr = shared_codebook->data();
            const uint16_t cb_active = static_cast<uint16_t>(cb_ptr[0]) | (static_cast<uint16_t>(cb_ptr[1]) << 8);
            cb_ptr += 2;
            if (!parse_table(cb_ptr, cb_end, cb_active, single_symbols, single_lut)) {
                return false;
            }
        }
    } else {
        if (!parse_table(ptr, end, n_active, single_symbols, single_lut)) {
            return false;
        }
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

    // Bit-reader state for extra bits
    size_t extra_byte_idx = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    auto read_extra_bits = [&](uint8_t count) -> uint16_t {
        if (count == 0) return 0;
        while (bit_cnt < count && extra_byte_idx < extra_sz) {
            bit_buf |= (static_cast<uint32_t>(extra_ptr[extra_byte_idx++]) << bit_cnt);
            bit_cnt += 8;
        }
        uint16_t val = static_cast<uint16_t>(bit_buf & ((1u << count) - 1));
        bit_buf >>= count;
        bit_cnt -= count;
        return val;
    };

    // Decode tokens with subband context tracking
    size_t cur_channel = 0;
    size_t cur_band = 0;
    size_t cur_coef = 0;
    size_t cur_band_pixels = (bands_per_channel.size() > 0 && bands_per_channel[0].size() > 0) ?
                             (bands_per_channel[0][0].w * bands_per_channel[0][0].h) : 0;
    uint8_t cur_ctx = (bands_per_channel.size() > 0 && bands_per_channel[0].size() > 0 && bands_per_channel[0][0].orientation == 0) ? 0 : 1;

    std::vector<Token> tokens(total_tokens);
    for (uint32_t i = 0; i < total_tokens; ++i) {
        uint32_t slot = r & (SCALE - 1);
        uint8_t s = is_4ctx ? ctx_lut[cur_ctx][slot] : single_lut[slot];
        if (s >= 244) return false;
        tokens[i].symbol = s;
        tokens[i].context = cur_ctx;

        uint8_t extra_len = 0;
        if (s >= 130 && s < 242) {
            uint8_t cat = (s - 130) % 7;
            static const uint8_t cat_bits[7] = {1, 2, 4, 5, 6, 7, 14};
            extra_len = cat_bits[cat] + 1;
        }
        tokens[i].extra_bits = read_extra_bits(extra_len);
        tokens[i].extra_bits_count = extra_len;

        uint32_t freq = is_4ctx ? ctx_symbols[cur_ctx][s].freq : single_symbols[s].freq;
        uint32_t start = is_4ctx ? ctx_symbols[cur_ctx][s].start : single_symbols[s].start;
        if (freq == 0) return false;

        r = freq * (r >> SCALE_BITS) + (slot - start);
        while (r < RANS_BYTE_L && ptr < end) {
            r = (r << 8) | *ptr++;
        }

        if (is_4ctx && cur_channel < bands_per_channel.size()) {
            if (s == 0) {
                cur_coef = cur_band_pixels;
            } else if (s == 1) {
                cur_coef += 16;
            } else if (s == 242) {
                cur_coef += 32;
            } else if (s == 243) {
                cur_coef += 64;
            } else {
                cur_coef += get_run(s) + 1;
            }

            if (cur_coef >= cur_band_pixels) {
                cur_coef = 0;
                cur_band++;
                if (cur_band >= bands_per_channel[cur_channel].size()) {
                    cur_band = 0;
                    cur_channel++;
                }
                if (cur_channel < bands_per_channel.size() && !bands_per_channel[cur_channel].empty()) {
                    const auto& b = bands_per_channel[cur_channel][cur_band];
                    cur_band_pixels = static_cast<size_t>(b.w) * b.h;
                    cur_ctx = (b.orientation == 0) ? 0 : (cur_channel > 0 ? 3 : (b.orientation == 3 ? 2 : 1));
                }
            }
        }
    }

    // Detokenize back into each plane
    size_t tok_offset = 0;
    for (uint8_t c = 0; c < num_channels; ++c) {
        const uint32_t cnt = tokens_per_channel[c];
        std::vector<Token> chan_tokens(tokens.begin() + tok_offset, tokens.begin() + tok_offset + cnt);
        detokenize_subbands(chan_tokens, bands_per_channel[c], out_channels_coefs[c]);
        tok_offset += cnt;
    }

    return true;
}

} // namespace oxadel::entropy
