/*
 * oxadel-cli — Standalone zero-dependency native C CLI for Oxadel (.oxd / .oxadel)
 *
 * Supports binary PGM (P5), PPM (P6), and PAM (P7) images (8-bit and 16-bit).
 * Built exclusively against the public C ABI (include/oxadel.h).
 */

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "oxadel.h"

typedef struct raw_image {
    uint8_t* data;
    uint32_t width;
    uint32_t height;
    uint8_t channels;
    uint8_t bytes_per_sample;
} raw_image;

static void raw_image_free(raw_image* img) {
    if (img && img->data) {
        free(img->data);
        img->data = NULL;
    }
}

static int read_pnm_token(FILE* f, char* buf, size_t cap) {
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == EOF) return 0;
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {
            }
            continue;
        }
        if (!isspace(c)) break;
    }
    size_t len = 0;
    while (c != EOF && !isspace(c)) {
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n') {
            }
            break;
        }
        if (len + 1 < cap) buf[len++] = (char)c;
        c = fgetc(f);
    }
    buf[len] = '\0';
    return len > 0;
}

static int load_pnm(const char* path, raw_image* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "error: cannot open input file '%s'\n", path);
        return 0;
    }

    char magic[16];
    if (!read_pnm_token(f, magic, sizeof(magic))) {
        fclose(f);
        return 0;
    }

    uint32_t w = 0, h = 0, maxval = 255, depth = 0;
    if (strcmp(magic, "P5") == 0 || strcmp(magic, "P6") == 0) {
        char tok[64];
        if (!read_pnm_token(f, tok, sizeof(tok))) {
            fclose(f);
            return 0;
        }
        w = (uint32_t)strtoul(tok, NULL, 10);
        if (!read_pnm_token(f, tok, sizeof(tok))) {
            fclose(f);
            return 0;
        }
        h = (uint32_t)strtoul(tok, NULL, 10);
        if (!read_pnm_token(f, tok, sizeof(tok))) {
            fclose(f);
            return 0;
        }
        maxval = (uint32_t)strtoul(tok, NULL, 10);
        depth = (strcmp(magic, "P5") == 0) ? 1u : 3u;
    } else if (strcmp(magic, "P7") == 0) {
        char line[256];
        int endhdr = 0;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "ENDHDR", 6) == 0) {
                endhdr = 1;
                break;
            }
            if (line[0] == '#') continue;
            unsigned long v = 0;
            if (sscanf(line, "WIDTH %lu", &v) == 1)
                w = (uint32_t)v;
            else if (sscanf(line, "HEIGHT %lu", &v) == 1)
                h = (uint32_t)v;
            else if (sscanf(line, "DEPTH %lu", &v) == 1)
                depth = (uint32_t)v;
            else if (sscanf(line, "MAXVAL %lu", &v) == 1)
                maxval = (uint32_t)v;
        }
        if (!endhdr) {
            fclose(f);
            return 0;
        }
    } else {
        fprintf(stderr,
                "error: unsupported format '%s' (expected binary P5 PGM, P6 PPM, or P7 PAM)\n",
                magic);
        fclose(f);
        return 0;
    }

    if (w == 0 || h == 0 || depth == 0 || depth > 4 || (maxval != 255 && maxval != 65535)) {
        fprintf(stderr, "error: invalid PNM/PAM header (%ux%u ch=%u maxval=%u)\n", w, h, depth,
                maxval);
        fclose(f);
        return 0;
    }

    const uint8_t bps = (maxval > 255) ? 2 : 1;
    const size_t total_bytes = (size_t)w * (size_t)h * (size_t)depth * (size_t)bps;
    uint8_t* buf = (uint8_t*)malloc(total_bytes);
    if (!buf) {
        fclose(f);
        return 0;
    }
    if (fread(buf, 1, total_bytes, f) != total_bytes) {
        fprintf(stderr, "error: truncated pixel payload in '%s'\n", path);
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);

    /* PNM/PAM 16-bit samples are big-endian; Oxadel uses little-endian u16 */
    if (bps == 2) {
        for (size_t i = 0; i < total_bytes; i += 2) {
            uint8_t tmp = buf[i];
            buf[i] = buf[i + 1];
            buf[i + 1] = tmp;
        }
    }

    out->data = buf;
    out->width = w;
    out->height = h;
    out->channels = (uint8_t)depth;
    out->bytes_per_sample = bps;
    return 1;
}

static int save_pnm(const char* path, const oxadel_decoded_image* img) {
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "error: cannot open output file '%s'\n", path);
        return 0;
    }

    const unsigned maxval = (img->bytes_per_sample == 2) ? 65535u : 255u;
    if (img->channels == 1) {
        fprintf(f, "P5\n%u %u\n%u\n", img->width, img->height, maxval);
    } else if (img->channels == 3) {
        fprintf(f, "P6\n%u %u\n%u\n", img->width, img->height, maxval);
    } else {
        const char* tupl = (img->channels == 2) ? "GRAYSCALE_ALPHA" : "RGB_ALPHA";
        fprintf(f, "P7\nWIDTH %u\nHEIGHT %u\nDEPTH %u\nMAXVAL %u\nTUPLTYPE %s\nENDHDR\n",
                img->width, img->height, (unsigned)img->channels, maxval, tupl);
    }

    if (img->bytes_per_sample == 1) {
        if (fwrite(img->pixels, 1, img->pixel_bytes, f) != img->pixel_bytes) {
            fclose(f);
            return 0;
        }
    } else {
        /* Convert little-endian u16 back to big-endian PNM/PAM */
        uint8_t* be = (uint8_t*)malloc(img->pixel_bytes);
        if (!be) {
            fclose(f);
            return 0;
        }
        for (size_t i = 0; i < img->pixel_bytes; i += 2) {
            be[i] = img->pixels[i + 1];
            be[i + 1] = img->pixels[i];
        }
        const int ok = (fwrite(be, 1, img->pixel_bytes, f) == img->pixel_bytes);
        free(be);
        if (!ok) {
            fclose(f);
            return 0;
        }
    }

    fclose(f);
    return 1;
}

static uint8_t* read_entire_file(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16_le(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }

static void print_usage(void) {
    printf("Oxadel Native CLI (%s)\n", oxadel_version_string());
    printf("Usage:\n");
    printf(
        "  oxadel-cli encode <in.ppm|pgm|pam> <out.oxd> [--quality Q] [--lossless] [--xyb] "
        "[--anti-rot] [--max-tile N] [--threads N]\n");
    printf(
        "  oxadel-cli decode <in.oxd> <out.ppm|pgm|pam> [--roi X Y W H] [--layer L] [--threads "
        "N]\n");
    printf("  oxadel-cli inspect <in.oxd>\n");
    printf("  oxadel-cli --version\n");
}

int main(int argc, char** argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_usage();
        return (argc < 2) ? 1 : 0;
    }
    if (strcmp(argv[1], "--version") == 0 || strcmp(argv[1], "-V") == 0) {
        printf("%s\n", oxadel_version_string());
        return 0;
    }

    if (strcmp(argv[1], "encode") == 0) {
        if (argc < 4) {
            print_usage();
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];

        oxadel_encode_options opt;
        oxadel_encode_options_init(&opt);

        for (int i = 4; i < argc; ++i) {
            if ((strcmp(argv[i], "--quality") == 0 || strcmp(argv[i], "-q") == 0) && i + 1 < argc) {
                opt.quality = (uint8_t)atoi(argv[++i]);
            } else if (strcmp(argv[i], "--lossless") == 0 || strcmp(argv[i], "-l") == 0) {
                opt.lossless = 1;
            } else if (strcmp(argv[i], "--xyb") == 0) {
                opt.color_space = OXADEL_COLOR_XYB;
            } else if (strcmp(argv[i], "--anti-rot") == 0 || strcmp(argv[i], "-r") == 0) {
                opt.anti_rot = 1;
            } else if (strcmp(argv[i], "--max-tile") == 0 && i + 1 < argc) {
                opt.max_tile = (uint16_t)atoi(argv[++i]);
            } else if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-t") == 0) &&
                       i + 1 < argc) {
                opt.threads = (uint32_t)atoi(argv[++i]);
            } else {
                fprintf(stderr, "error: unknown encode option '%s'\n", argv[i]);
                return 1;
            }
        }

        raw_image raw;
        if (!load_pnm(in_path, &raw)) return 1;

        oxadel_image_view view;
        view.data = raw.data;
        view.width = raw.width;
        view.height = raw.height;
        view.channels = raw.channels;
        view.bytes_per_sample = raw.bytes_per_sample;
        view.row_stride = (size_t)raw.width * raw.channels * raw.bytes_per_sample;

        uint8_t* encoded = NULL;
        size_t encoded_size = 0;
        oxadel_status st = oxadel_encode(&view, &opt, &encoded, &encoded_size);
        raw_image_free(&raw);
        if (st.code != OXADEL_STATUS_OK) {
            fprintf(stderr, "error: encode failed (%d): %s\n", (int)st.code, st.message);
            return 1;
        }

        FILE* out = fopen(out_path, "wb");
        if (!out || fwrite(encoded, 1, encoded_size, out) != encoded_size) {
            fprintf(stderr, "error: failed to write '%s'\n", out_path);
            if (out) fclose(out);
            oxadel_free_buffer(encoded);
            return 1;
        }
        fclose(out);
        oxadel_free_buffer(encoded);
        printf("Encoded %s -> %s (%zu bytes)\n", in_path, out_path, encoded_size);
        return 0;
    }

    if (strcmp(argv[1], "decode") == 0) {
        if (argc < 4) {
            print_usage();
            return 1;
        }
        const char* in_path = argv[2];
        const char* out_path = argv[3];

        oxadel_decode_options opt;
        oxadel_decode_options_init(&opt);

        for (int i = 4; i < argc; ++i) {
            if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-t") == 0) && i + 1 < argc) {
                opt.threads = (uint32_t)atoi(argv[++i]);
            } else if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
                opt.target_layer = (uint8_t)atoi(argv[++i]);
            } else if (strcmp(argv[i], "--roi") == 0 && i + 4 < argc) {
                opt.use_roi = 1;
                opt.roi_x = (uint32_t)strtoul(argv[++i], NULL, 10);
                opt.roi_y = (uint32_t)strtoul(argv[++i], NULL, 10);
                opt.roi_width = (uint32_t)strtoul(argv[++i], NULL, 10);
                opt.roi_height = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else {
                fprintf(stderr, "error: unknown decode option '%s'\n", argv[i]);
                return 1;
            }
        }

        size_t file_sz = 0;
        uint8_t* file_data = read_entire_file(in_path, &file_sz);
        if (!file_data) {
            fprintf(stderr, "error: cannot read '%s'\n", in_path);
            return 1;
        }

        oxadel_decoded_image dec;
        memset(&dec, 0, sizeof(dec));
        oxadel_status st = oxadel_decode(file_data, file_sz, &opt, &dec);
        free(file_data);
        if (st.code != OXADEL_STATUS_OK) {
            fprintf(stderr, "error: decode failed (%d): %s\n", (int)st.code, st.message);
            return 1;
        }

        int ok = save_pnm(out_path, &dec);
        printf("Decoded %s -> %s (%ux%u ch=%u %u-bit%s)\n", in_path, out_path, dec.width,
               dec.height, (unsigned)dec.channels, (unsigned)dec.bit_depth,
               dec.was_repaired ? ", repaired via Anti-Rot" : "");
        oxadel_free_image(&dec);
        return ok ? 0 : 1;
    }

    if (strcmp(argv[1], "inspect") == 0) {
        if (argc < 3) {
            print_usage();
            return 1;
        }
        size_t file_sz = 0;
        uint8_t* d = read_entire_file(argv[2], &file_sz);
        if (!d || file_sz < 64 || memcmp(d, "OXAD", 4) != 0) {
            fprintf(stderr, "error: '%s' is not a valid Oxadel (.oxd) file\n", argv[2]);
            free(d);
            return 1;
        }
        static const char* kCsNames[] = {"auto",      "gray",      "rgb", "ycocg_r",
                                         "ycbcr_444", "ycbcr_420", "xyb"};
        const uint8_t cs = d[6];
        const char* cs_name = (cs <= 6) ? kCsNames[cs] : "unknown";
        printf(
            "Oxadel v%u | %ux%u | %u ch | %u-bit | %s | Q%u | %s%s | max_tile=%u | leaves=%u | %zu "
            "bytes\n",
            (unsigned)d[4], read_u32_le(d + 10), read_u32_le(d + 14), (unsigned)d[8],
            (unsigned)d[7], cs_name, (unsigned)d[20], (d[9] & 1) ? "lossless" : "lossy",
            (d[9] & 8) ? "+anti_rot" : "", (unsigned)read_u16_le(d + 18), read_u32_le(d + 21),
            file_sz);
        free(d);
        return 0;
    }

    print_usage();
    return 1;
}
