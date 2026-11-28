/*
 * Oxadel Wavelet & CSF Quantization Engine
 *
 * Implements:
 * 1. 5-Level Dyadic Biorthogonal CDF 9/7 Wavelet Lifting (IEEE-754 Float, Lossy)
 * 2. 5-Level Dyadic Reversible CDF 5/3 Wavelet Lifting (Exact Integer Lossless)
 * 3. Perceptual CSF Subband Quantizer with Dead-Zone & MMSE Reconstruction
 * 4. Wavelet-Domain Chroma-from-Luma (CfL) Prediction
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

// 1. Reversible Integer 2D Wavelet Transform (CDF 5/3 lossless, or integer fallback)
std::vector<int32_t> forward_2d(const int16_t* input, uint32_t width, uint32_t height,
                                bool reversible, unsigned levels = kDefaultLevels);

void inverse_2d(const int32_t* coefficients, uint32_t width, uint32_t height,
                bool reversible, int16_t* output, unsigned levels = kDefaultLevels);

// 2. High-Precision Float 2D CDF 9/7 Wavelet Transform (Lossy)
std::vector<float> forward_2d_f32(const float* input, uint32_t width, uint32_t height,
                                  unsigned levels = kDefaultLevels);

void inverse_2d_f32(const float* coefficients, uint32_t width, uint32_t height,
                    float* output, unsigned levels = kDefaultLevels);

// 3. Subband Layout Generation
std::vector<SubbandRect> compute_subband_layout(uint32_t width, uint32_t height, unsigned levels = kDefaultLevels);

// 4. Continuous Float Quantization Step Sizing
float compute_step_size_f(const SubbandRect& b, uint8_t quality, bool is_chroma, bool is_subsampled = false);
int32_t compute_step_size(const SubbandRect& b, uint8_t quality, bool is_chroma);

// 5. Float -> Quantized Int32 (returns Parseval coefficient-domain SSE;
//    if out_dequantized != nullptr, writes bit-exact dequantized floats in the same pass
//    and applies zero-bit causal psychovisual visual masking on L1 luma detail bands).
double quantize_subbands_f32(const float* coefficients, int32_t* out_quantized,
                             const std::vector<SubbandRect>& bands,
                             uint8_t quality, bool is_chroma, bool is_subsampled = false,
                             float* out_dequantized = nullptr);

// 6. Quantized Int32 -> Dequantized Float (MMSE Reconstruction)
void dequantize_subbands_f32(const int32_t* quantized, float* out_coefficients,
                             const std::vector<SubbandRect>& bands,
                             uint8_t quality, bool is_chroma, bool is_subsampled = false);

// Legacy integer quantize/dequantize wrappers
void quantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                       uint8_t quality, bool is_chroma);

void dequantize_subbands(int32_t* coefficients, const std::vector<SubbandRect>& bands,
                         uint8_t quality, bool is_chroma);

// 7. Wavelet-Domain Chroma-from-Luma (CfL) helpers (Q6 fixed-point alpha in [-127, 127])
int8_t compute_wavelet_cfl_alpha(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                                 const float* c_orig, const std::vector<SubbandRect>& bands_c);

void apply_wavelet_cfl_forward(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                               float* c_coefs, const std::vector<SubbandRect>& bands_c,
                               int8_t alpha_q6);

void apply_wavelet_cfl_inverse(const float* y_deq, const std::vector<SubbandRect>& bands_y,
                               float* c_coefs, const std::vector<SubbandRect>& bands_c,
                               int8_t alpha_q6);

} // namespace oxadel::wavelet

namespace oxif {
    namespace wavelet = ::oxadel::wavelet;
}

#endif // OXADEL_WAVELET_HPP
