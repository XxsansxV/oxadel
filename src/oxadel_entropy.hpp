/*
 * Oxadel High-Speed Entropy Engine
 *
 * Implements:
 * 1. 32-bit Asymmetric Numeral Systems (rANS) Coder
 * 2. Zero-Run Length + Magnitude Subband Tokenizer
 * 3. Consolidated Single-Stream Tile Muxer
 * 4. Shared Image-Wide Codebook
 */

#ifndef OXADEL_ENTROPY_HPP
#define OXADEL_ENTROPY_HPP

#include "oxadel_wavelet.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oxadel::entropy {

// 1. Core Token Representation
// Symbol: (zero_run << 4) | mag_class
// mag_class 0: EOB (if zero_run == 0) or ZRL (if zero_run == 15)
// mag_class 1..15: Magnitude category
struct Token {
    uint8_t symbol;
    uint16_t extra_bits;
    uint8_t extra_bits_count;
    uint8_t context; // 0 = LL, 1 = HL/LH Luma, 2 = HH Luma, 3 = Chroma AC
};

// 2. Subband Tokenizer & Detokenizer
std::vector<Token> tokenize_subbands(const int32_t* coefs,
                                     const std::vector<oxadel::wavelet::SubbandRect>& bands,
                                     uint8_t channel_index = 0);

void detokenize_subbands(const std::vector<Token>& tokens,
                         const std::vector<oxadel::wavelet::SubbandRect>& bands,
                         int32_t* coefs);

// 3. Shared Codebook Builders
std::vector<uint8_t> build_shared_codebook_4ctx(const uint32_t counts[4][256]);
std::vector<uint8_t> build_shared_codebook(const uint32_t* counts, size_t alphabet_size = 256);

// 4. Token Encoder (direct encoding from pre-tokenized streams)
std::vector<uint8_t> encode_tokens(
    const std::vector<Token>& all_tokens,
    const std::vector<uint32_t>& tokens_per_channel,
    const std::vector<uint8_t>* shared_codebook = nullptr);

// 5. Consolidated Wavelet Tile Compressor & Decompressor
// channels_coefs: vector of plane coefficient buffers (e.g. Y, Cb, Cr)
// bands_per_channel: subband layouts for each channel
// shared_codebook: optional pointer to image-wide shared frequency table
std::vector<uint8_t> encode_wavelet_planes(
    const std::vector<const int32_t*>& channels_coefs,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    const std::vector<uint8_t>* shared_codebook = nullptr);

bool decode_wavelet_planes(
    const uint8_t* compressed_data, size_t compressed_size,
    const std::vector<std::vector<oxadel::wavelet::SubbandRect>>& bands_per_channel,
    std::vector<int32_t*>& out_channels_coefs,
    const std::vector<uint8_t>* shared_codebook = nullptr);

} // namespace oxadel::entropy

namespace oxif {
    namespace entropy = ::oxadel::entropy;
}

#endif // OXADEL_ENTROPY_HPP
