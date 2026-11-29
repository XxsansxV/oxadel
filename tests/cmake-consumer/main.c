#include <oxadel.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    uint8_t rgb[32 * 32 * 3];
    for (size_t i = 0; i < sizeof(rgb); ++i) {
        rgb[i] = (uint8_t)((i * 37u) & 0xFFu);
    }

    oxadel_image_view view;
    view.data = rgb;
    view.width = 32;
    view.height = 32;
    view.channels = 3;
    view.bytes_per_sample = 1;
    view.row_stride = 32 * 3;

    oxadel_encode_options enc_opt;
    oxadel_encode_options_init(&enc_opt);
    enc_opt.lossless = 1;

    uint8_t* encoded = NULL;
    size_t encoded_size = 0;
    oxadel_status st = oxadel_encode(&view, &enc_opt, &encoded, &encoded_size);
    if (st.code != OXADEL_STATUS_OK || !encoded || encoded_size < 64) {
        return 1;
    }

    oxadel_decode_options dec_opt;
    oxadel_decode_options_init(&dec_opt);
    oxadel_decoded_image dec;
    memset(&dec, 0, sizeof(dec));
    st = oxadel_decode(encoded, encoded_size, &dec_opt, &dec);
    oxadel_free_buffer(encoded);
    if (st.code != OXADEL_STATUS_OK || dec.pixel_bytes != sizeof(rgb)) {
        return 2;
    }

    int ok = (memcmp(dec.pixels, rgb, sizeof(rgb)) == 0);
    oxadel_free_image(&dec);
    return ok ? 0 : 3;
}
