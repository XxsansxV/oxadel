/*
 * Oxadel High-Speed Context-Modeled Entropy Engine
 *
 * Implements:
 * 1. 32-bit Asymmetric Numeral Systems (rANS) Coder with 20 Causal Contexts
 * 2. Reversible Paeth DPCM on LL Subbands
 * 3. 4x4 Block-Significance Skipping with Neighbor + Parent Conditioning
 * 4. Compact 25-Symbol Hybrid-Uint Magnitude Coding (up to 2^19+, zero clamping)
 * 5. Compact Varint-Encoded Image-Wide Shared Codebook
 */

#ifndef OXADEL_ENTROPY_HPP
#define OXADEL_ENTROPY_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "oxadel_wavelet.hpp"

namespace oxadel::entropy {

constexpr int kNumContexts = 52;
constexpr int kAlphabetSize = 28;

struct Token {
    uint8_t symbol;
    uint8_t context;
    uint8_t extra_bits_count;
    uint32_t extra_bits;
};

// 1. Subband Tokenizer (accumulates per-context symbol counts and total extra bits)
void tokenize_channel_subbands(const int32_t* coefs,
                               const std::vector<oxadel::wavelet::SubbandRect>& bands,
                               uint8_t channel_index, std::vector<Token>& out_tokens,
                               uint32_t counts[kNumContexts][kAlphabetSize],
                               uint64_t& out_extra_bits);

// 2. Fast Shannon-Entropy Rate Estimator (bytes, for RDO without full rANS encode)
double estimate_entropy_bytes(const uint32_t counts[kNumContexts][kAlphabetSize],
                              uint64_t extra_bits);

double estimate_codebook_bytes(const uint32_t counts[kNumContexts][kAlphabetSize]);

// 3. Shared Image-Wide 20-Context Codebook Builder & Precompiled Tables
struct EncodedCodebook {
    uint16_t start[kNumContexts][kAlphabetSize];
    uint16_t freq[kNumContexts][kAlphabetSize];
    uint64_t rcp[kNumContexts]
                [kAlphabetSize];  // Precomputed 44-bit reciprocal for division-free rANS
};

struct DecodedCodebook {
    uint16_t start[kNumContexts][kAlphabetSize];
    uint16_t freq[kNumContexts][kAlphabetSize];
    uint8_t lut[kNumContexts][1u << 12];
    bool ctx_valid[kNumContexts];
};

std::vector<uint8_t> build_shared_codebook(const uint32_t counts[kNumContexts][kAlphabetSize]);
bool compile_encoded_codebook(const uint8_t* data, size_t size, EncodedCodebook& out);
bool compile_decoded_codebook(const uint8_t* data, size_t size, DecodedCodebook& out);

// 4. Token Encoder (rANS backwards pass using shared or local codebook)
std::vector<uint8_t> encode_tokens(const std::vector<Token>& all_tokens,
                                   const uint32_t local_counts[kNumContexts][kAlphabetSize],
                                   uint8_t num_channels,
                                   const std::vector<uint8_t>* shared_codebook = nullptr,
                                   const EncodedCodebook* precompiled = nullptr);

// 5. Consolidated Wavelet Tile Compressor & Streaming Causal Decompressor
std::vector<uint8_t> encode_wavelet_planes(
    const std::vector<const int32_t*>& channels_coefs,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    const std::vector<uint8_t>* shared_codebook = nullptr);

bool decode_wavelet_planes(
    const uint8_t* compressed_data, size_t compressed_size,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    std::vector<int32_t*>& out_channels_coefs,
    const std::vector<uint8_t>* shared_codebook = nullptr,
    const DecodedCodebook* precompiled = nullptr);

}  // namespace oxadel::entropy

#endif  // OXADEL_ENTROPY_HPP
