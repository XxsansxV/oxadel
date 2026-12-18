/*
 * Oxadel Runtime-Dispatched x86-64 AVX2 SIMD Kernels
 *
 * Baseline binary remains portable x86-64 (SSE2); AVX2 kernels live in their own
 * translation unit compiled with -mavx2 -ffp-contract=off (or /arch:AVX2 on MSVC)
 * and are entered ONLY after CPUID + XGETBV(XCR0) verification.
 */

#ifndef OXADEL_SIMD_AVX2_HPP
#define OXADEL_SIMD_AVX2_HPP

#include <cstddef>
#include <cstdint>

namespace oxadel::simd {

// Runtime-checked AVX2 support (CPUID leaf 1 OSXSAVE/AVX + XGETBV XMM/YMM + leaf 7 AVX2).
// Always implemented in baseline (non-AVX2) code so calling it on pre-AVX2 CPUs is safe.
bool has_avx2();

// Test-only override: -1 = auto (default), 0 = force scalar, 1 = force AVX2 if hardware supports
// it.
void set_avx2_override(int mode);

#if defined(OXADEL_ENABLE_AVX2)

// 1D and 8-column vertical IEEE-754 CDF 9/7 lifting (strict non-FMA for cross-arch bit-exactness)
void lift97_forward_1d_avx2(float* line, size_t len, float* scratch_s, float* scratch_d);
void lift97_inverse_1d_avx2(float* line, size_t len, float* scratch_s, float* scratch_d);
void lift97_forward_8col_avx2(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                              float* scratch_s8, float* scratch_d8);
void lift97_inverse_8col_avx2(float* coefs, uint32_t width, uint32_t cur_h, uint32_t x0,
                              float* scratch_s8, float* scratch_d8);

// GF(2^8) Anti-Rot parity accumulate (32 bytes/iter via vpshufb nibble tables).
// Returns number of bytes processed.
size_t gf_accumulate_parity_avx2(uint8_t* p0, uint8_t* p1, const uint8_t* src, size_t len,
                                 const uint8_t lo_tbl[16], const uint8_t hi_tbl[16]);

// Reversible YCoCg-R lifting (16 pixels/iter). Returns number of pixels processed.
size_t rgb_to_ycocg_r_avx2(const uint8_t* rgb, size_t num_pixels, uint8_t channels,
                           int16_t* y_plane, int16_t* co_plane, int16_t* cg_plane,
                           uint8_t* alpha_plane);
size_t ycocg_r_to_rgb_avx2(const int16_t* y_plane, const int16_t* co_plane, const int16_t* cg_plane,
                           const uint8_t* alpha_plane, size_t num_pixels, uint8_t channels,
                           uint8_t* rgb);

// Fused RGB -> YCbCr 4:2:0 f32 for one row pair (8 chroma cols = 16 pixels/iter).
// Returns number of chroma columns processed.
uint32_t rgb_to_ycbcr420_f32_rowpair_avx2(const uint8_t* src0, const uint8_t* src1, bool has_y1,
                                          uint8_t channels, uint32_t full_cx, float* yd0,
                                          float* yd1, uint8_t* ad0, uint8_t* ad1, float* cbd,
                                          float* crd);

// Fused YCbCr 4:2:0 9-3-3-1 upsample + BT.601 -> RGB/RGBA for one interior row (8 chroma pairs = 16
// pixels/iter). Returns number of chroma pairs processed.
uint32_t ycbcr420_to_rgb_row_avx2(const uint8_t* y_row, const uint8_t* cb_nr, const uint8_t* cb_fr,
                                  const uint8_t* cr_nr, const uint8_t* cr_fr, const uint8_t* a_row,
                                  uint8_t channels, uint32_t simd_cx_end, uint8_t* row_dst);

// Edge-Preserving Loop Filter (EPF) for 3-channel RGB span (16 pixels/iter, bit-identical to
// SSE2/NEON). Returns next unprocessed x coordinate.
uint32_t epf_filter_span_rgb_avx2(uint8_t* dst_row, const uint8_t* up_row, const uint8_t* mid_row,
                                  const uint8_t* next_row, uint32_t x_start, uint32_t x_end,
                                  int32_t sigma, int32_t center_w);

#endif  // OXADEL_ENABLE_AVX2

}  // namespace oxadel::simd

#endif  // OXADEL_SIMD_AVX2_HPP
