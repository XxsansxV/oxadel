/*
 * Backward Compatibility C Header for OXIF -> Oxadel
 */

#ifndef OXIF_H
#define OXIF_H

#include "oxadel.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OXIF_MAGIC OXADEL_MAGIC
#define OXIF_VERSION_MAJOR OXADEL_VERSION_MAJOR
#define OXIF_VERSION_MINOR OXADEL_VERSION_MINOR
#define OXIF_VERSION_PATCH OXADEL_VERSION_PATCH

#define OXIF_API OXADEL_API

typedef oxadel_status_code oxif_status_code;
#define OXIF_STATUS_OK OXADEL_STATUS_OK
#define OXIF_STATUS_INVALID_ARGUMENT OXADEL_STATUS_INVALID_ARGUMENT
#define OXIF_STATUS_CORRUPT_DATA OXADEL_STATUS_CORRUPT_DATA
#define OXIF_STATUS_RESOURCE_LIMIT OXADEL_STATUS_RESOURCE_LIMIT
#define OXIF_STATUS_INTERNAL_ERROR OXADEL_STATUS_INTERNAL_ERROR
#define OXIF_STATUS_CANCELLED OXADEL_STATUS_CANCELLED

typedef oxadel_status oxif_status;

typedef oxadel_color_space oxif_color_space;
#define OXIF_COLOR_AUTO OXADEL_COLOR_AUTO
#define OXIF_COLOR_GRAY OXADEL_COLOR_GRAY
#define OXIF_COLOR_RGB OXADEL_COLOR_RGB
#define OXIF_COLOR_YCOCG_R OXADEL_COLOR_YCOCG_R
#define OXIF_COLOR_YCBCR_444 OXADEL_COLOR_YCBCR_444
#define OXIF_COLOR_YCBCR_420 OXADEL_COLOR_YCBCR_420

typedef oxadel_tile_codec oxif_tile_codec;
#define OXIF_CODEC_AUTO OXADEL_CODEC_AUTO
#define OXIF_CODEC_WAVELET OXADEL_CODEC_WAVELET
#define OXIF_CODEC_PALETTE OXADEL_CODEC_PALETTE
#define OXIF_CODEC_INTRA_DCT OXADEL_CODEC_INTRA_DCT
#define OXIF_CODEC_RAW OXADEL_CODEC_RAW

typedef oxadel_image_view oxif_image_view;
typedef oxadel_cancel_fn oxif_cancel_fn;
typedef oxadel_progress_fn oxif_progress_fn;
typedef oxadel_encode_options oxif_encode_options;
typedef oxadel_decode_options oxif_decode_options;
typedef oxadel_decoded_image oxif_decoded_image;

OXADEL_API void oxif_encode_options_init(oxif_encode_options* options);
OXADEL_API void oxif_decode_options_init(oxif_decode_options* options);

OXADEL_API oxif_status oxif_encode(const oxif_image_view* image,
                                   const oxif_encode_options* options,
                                   uint8_t** out_data,
                                   size_t* out_size);

OXADEL_API oxif_status oxif_decode(const uint8_t* data,
                                   size_t size,
                                   const oxif_decode_options* options,
                                   oxif_decoded_image* out_image);

OXADEL_API void oxif_free_buffer(uint8_t* buffer);
OXADEL_API void oxif_free_image(oxif_decoded_image* image);

OXADEL_API const char* oxif_version_string(void);
OXADEL_API uint32_t oxif_version_number(void);

#ifdef __cplusplus
}
#endif

#endif /* OXIF_H */
