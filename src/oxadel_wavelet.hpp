/*
 * Oxadel Wavelet & CSF Quantization Engine
 *
 * Implements:
 * 1. 5-Level Dyadic Biorthogonal CDF 9/7 Wavelet Lifting (Fixed-Point Q14)
 * 2. 5-Level Dyadic Reversible CDF 5/3 Wavelet Lifting (Exact Lossless)
 * 3. Mannos-Sakrison Contrast Sensitivity Function (CSF) Subband Quantizer
 * 4. Center-of-Bin Dead-Zone Minimum-MSE Reconstruction
 */

#ifndef OXADEL_WAVELET_HPP
#define OXADEL_WAVELET_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oxadel::wavelet {

constexpr unsigned kDefaultLevels = 5;

struct SubbandRect {
    size_t base_offset;
    uint32_t x, y, w, h;
    uint32_t total_stride; // stride of the full 2D coefficient buffer
    uint8_t level;
    uint8_t orientation; // 0 = LL, 1 = HL, 2 = LH, 3 = HH
};

// 1. 2D Wavelet Forward Transform
std::vector<int32_t> forward_2d(const int16_t* input, uint32_t width, uint32_t height,
                                bool reversible, unsigned levels = kDefaultLevels);

// 2. 2D Wavelet Inverse Transform
void inverse_2d(const int32_t* coefficients, uint32_t width, uint32_t height,
                bool reversible, int16_t* output, unsigned levels = kDefaultLevels);

// 3. Subband Layout Generation
std::vector<SubbandRect> compute_subband_layout(uint32_t width, uint32_t height, unsigned levels = kDefaultLevels);

// Compute quantization step size for a subband
int32_t compute_step_size(const SubbandRect& b, uint8_t quality, bool is_chroma);

// 4. Contrast Sensitivity Function (CSF) Quantizer with Dead-Zone
void quantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                       uint8_t quality, bool is_chroma);

// 5. Center-of-Bin Dead-Zone Dequantizer (Minimum MSE Reconstruction)
void dequantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                         uint8_t quality, bool is_chroma);

} // namespace oxadel::wavelet

namespace oxif {
    namespace wavelet = ::oxadel::wavelet;
}

#endif // OXADEL_WAVELET_HPP
