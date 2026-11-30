/*
 * Oxadel (The Citadel of Pixels) Public C ABI
 *
 * Official Extensions: .oxd (short/everyday), .oxadel (formal)
 * Magic Bytes: "OXAD" (0x4F, 0x58, 0x41, 0x44)
 *
 * Zero external dependencies. Thread-safe, multi-core enabled, and deterministic.
 */

#ifndef OXADEL_H
#define OXADEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OXADEL_MAGIC "OXAD"
#define OXADEL_VERSION_MAJOR 1
#define OXADEL_VERSION_MINOR 0
#define OXADEL_VERSION_PATCH 0

#if defined(_WIN32) && defined(OXADEL_SHARED)
#  if defined(OXADEL_BUILDING_DLL)
#    define OXADEL_API __declspec(dllexport)
#  else
#    define OXADEL_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && defined(OXADEL_BUILDING_DLL)
#  define OXADEL_API __attribute__((visibility("default")))
#else
#  define OXADEL_API
#endif

typedef enum oxadel_status_code {
    OXADEL_STATUS_OK = 0,
    OXADEL_STATUS_INVALID_ARGUMENT = 1,
    OXADEL_STATUS_CORRUPT_DATA = 2,
    OXADEL_STATUS_RESOURCE_LIMIT = 3,
    OXADEL_STATUS_INTERNAL_ERROR = 4,
    OXADEL_STATUS_CANCELLED = 5
} oxadel_status_code;

typedef struct oxadel_status {
    oxadel_status_code code;
    char message[256];
} oxadel_status;

typedef enum oxadel_color_space {
    OXADEL_COLOR_AUTO = 0,
    OXADEL_COLOR_GRAY = 1,
    OXADEL_COLOR_RGB = 2,
    OXADEL_COLOR_YCOCG_R = 3,    /* Lossless/High-Q reversible integer lifting (4:4:4) */
    OXADEL_COLOR_YCBCR_444 = 4,   /* Lossy with optional Chroma-from-Luma (CfL) */
    OXADEL_COLOR_YCBCR_420 = 5,   /* Lossy with 2x2 chroma subsampling */
    OXADEL_COLOR_XYB = 6          /* Perceptual cube-root opponent opsin space (4:4:4 lossy) */
} oxadel_color_space;

typedef enum oxadel_tile_codec {
    OXADEL_CODEC_AUTO = 0,
    OXADEL_CODEC_WAVELET = 1,     /* 5-level fixed-point CDF 9/7 (lossy) or CDF 5/3 (lossless) */
    OXADEL_CODEC_PALETTE = 2,     /* Exact indexed colors for <= 256 colors */
    OXADEL_CODEC_PREDICTIVE = 3,  /* Predictive Paeth/Range coder (text/sharp lines/graphics) */
    OXADEL_CODEC_INTRA_DCT = 3,   /* Backward-compatible alias for OXADEL_CODEC_PREDICTIVE */
    OXADEL_CODEC_RAW = 4          /* Uncompressed fallback */
} oxadel_tile_codec;

typedef struct oxadel_image_view {
    const uint8_t* data;
    uint32_t width;
    uint32_t height;
    uint8_t channels;           /* 1 = Gray, 2 = Gray+Alpha, 3 = RGB, 4 = RGBA */
    uint8_t bytes_per_sample;   /* 1 for u8, 2 for u10/u12/u16 */
    size_t row_stride;          /* bytes per row */
} oxadel_image_view;

typedef uint8_t (*oxadel_cancel_fn)(void* context);
typedef void (*oxadel_progress_fn)(void* context, const char* stage, uint64_t completed, uint64_t total);

typedef struct oxadel_encode_options {
    uint32_t struct_size;
    uint8_t quality;            /* 1..100 continuous scale (default: 80) */
    uint8_t lossless;           /* nonzero requires bit-for-bit exact reconstruction */
    uint8_t color_space;        /* oxadel_color_space enum (0 = auto) */
    uint8_t tile_codec;         /* oxadel_tile_codec enum (0 = auto) */
    uint16_t max_tile;          /* 0 = auto (256 for <8MP, 512 for >=8MP), or 16..4096 */
    uint16_t min_tile;          /* 16..1024 (default: 64, 0 = auto) */
    uint32_t threads;           /* 0 = automatic; multi-core tile parallelism */
    uint8_t anti_rot;           /* 1 = generate Reed-Solomon self-healing parity shards */
    uint8_t deblock;            /* 1 = enable in-loop boundary deblocking */
    uint64_t target_bytes;      /* 0 = disabled; if > 0, native rate control bisection */
    const char* metadata_json;  /* optional UTF-8 JSON / EXIF metadata */
    size_t metadata_len;
    void* operation_context;
    oxadel_cancel_fn is_cancelled;
    oxadel_progress_fn on_progress;
} oxadel_encode_options;

typedef struct oxadel_decode_options {
    uint32_t struct_size;
    uint32_t threads;           /* 0 = automatic */
    uint8_t deblock;            /* 1 = apply in-loop boundary deblocker */
    uint8_t target_layer;       /* 0 = full quality, 1..N = progressive preview layers */
    uint8_t use_roi;            /* nonzero to decompress only region of interest */
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_width;
    uint32_t roi_height;
    uint64_t max_output_bytes;  /* allocation safety guard */
    void* operation_context;
    oxadel_cancel_fn is_cancelled;
    oxadel_progress_fn on_progress;
} oxadel_decode_options;

typedef struct oxadel_decoded_image {
    uint8_t* pixels;
    size_t pixel_bytes;
    uint32_t width;
    uint32_t height;
    uint8_t channels;
    uint8_t bytes_per_sample;
    uint8_t bit_depth;
    uint8_t was_repaired;       /* nonzero if Anti-Rot fixed corrupted shards */
    char* metadata_json;
    size_t metadata_len;
} oxadel_decoded_image;

OXADEL_API void oxadel_encode_options_init(oxadel_encode_options* options);
OXADEL_API void oxadel_decode_options_init(oxadel_decode_options* options);

OXADEL_API oxadel_status oxadel_encode(const oxadel_image_view* image,
                                       const oxadel_encode_options* options,
                                       uint8_t** out_data,
                                       size_t* out_size);

OXADEL_API oxadel_status oxadel_decode(const uint8_t* data,
                                       size_t size,
                                       const oxadel_decode_options* options,
                                       oxadel_decoded_image* out_image);

OXADEL_API void oxadel_free_buffer(uint8_t* buffer);
OXADEL_API void oxadel_free_image(oxadel_decoded_image* image);

OXADEL_API const char* oxadel_version_string(void);
OXADEL_API uint32_t oxadel_version_number(void);

#ifdef __cplusplus
}
#endif

#endif /* OXADEL_H */
