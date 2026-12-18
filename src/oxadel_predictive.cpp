#include "oxadel_predictive.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxadel::predictive {

namespace {

struct RangeEncoder {
    uint64_t low = 0;
    uint32_t range = 0xFFFFFFFFu;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> output;

    void shift_low() {
        if ((low >> 32) != 0 || low < 0xFF000000ull) {
            const uint8_t carry = static_cast<uint8_t>((low >> 32) & 1);
            output.push_back(cache + carry);
            for (; cache_size > 1; --cache_size) output.push_back(0xFF + carry);
            cache = static_cast<uint8_t>((low >> 24) & 0xFF);
        } else {
            ++cache_size;
        }
        low = (low & 0x00FFFFFF) << 8;
    }

    void encode(int bit, uint16_t prob) {
        const uint32_t bound = (range >> 11) * prob;
        if (!bit) {
            range = bound;
        } else {
            low += bound;
            range -= bound;
        }
        while (range < (1u << 24)) {
            shift_low();
            range <<= 8;
        }
    }

    void flush() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

struct RangeDecoder {
    uint32_t range = 0xFFFFFFFFu;
    uint32_t code = 0;
    const uint8_t* data;
    size_t pos;
    size_t limit = 0;

    RangeDecoder(const uint8_t* d, size_t offset) : data(d), pos(offset + 1) {
        for (int i = 0; i < 4; ++i) code = (code << 8) | data[pos++];
    }

    void set_limit(size_t bytes) { limit = bytes; }

    int decode(uint16_t prob) {
        const uint32_t bound = (range >> 11) * prob;
        int bit;
        if (code < bound) {
            range = bound;
            bit = 0;
        } else {
            code -= bound;
            range -= bound;
            bit = 1;
        }
        while (range < (1u << 24)) {
            if (limit != 0 && pos >= limit) throw std::runtime_error("range coder overread");
            code = (code << 8) | data[pos++];
            range <<= 8;
        }
        return bit;
    }
};

struct BitModel {
    uint16_t prob = 1024;
    void update(int bit) {
        if (bit)
            prob -= prob >> 5;
        else
            prob += (2048 - prob) >> 5;
    }
};

constexpr unsigned kMaxPredictiveBands = 8;

struct PredictiveRCModels {
    BitModel is_zero[kMaxPredictiveBands][2];
    BitModel is_gt[kMaxPredictiveBands][8];
    BitModel sign;
};

void encode_coef(RangeEncoder& re, PredictiveRCModels& m, int& prev_zero, int64_t c,
                 unsigned band) {
    const int is_zero = (c == 0) ? 1 : 0;
    re.encode(is_zero, m.is_zero[band][prev_zero].prob);
    m.is_zero[band][prev_zero].update(is_zero);
    prev_zero = is_zero;
    if (is_zero) return;

    const uint64_t mag = (c < 0) ? static_cast<uint64_t>(-c) : static_cast<uint64_t>(c);
    int level = 0;
    while (level < 8 && mag > ((1ULL << (level + 1)) - 1)) {
        re.encode(1, m.is_gt[band][level].prob);
        m.is_gt[band][level].update(1);
        ++level;
    }
    if (level < 8) {
        re.encode(0, m.is_gt[band][level].prob);
        m.is_gt[band][level].update(0);
        for (int i = level - 1; i >= 0; --i) {
            re.encode(static_cast<int>((mag >> i) & 1), 1024);
        }
    } else {
        for (int i = 15; i >= 0; --i) {
            re.encode(static_cast<int>((mag >> i) & 1), 1024);
        }
    }
    const int sign = (c < 0) ? 1 : 0;
    re.encode(sign, m.sign.prob);
    m.sign.update(sign);
}

int64_t decode_coef(RangeDecoder& rd, PredictiveRCModels& m, int& prev_zero, unsigned band) {
    const int is_zero = rd.decode(m.is_zero[band][prev_zero].prob);
    m.is_zero[band][prev_zero].update(is_zero);
    prev_zero = is_zero;
    if (is_zero) return 0;

    int level = 0;
    while (level < 8) {
        const int b = rd.decode(m.is_gt[band][level].prob);
        m.is_gt[band][level].update(b);
        if (!b) break;
        ++level;
    }
    uint64_t mag;
    if (level < 8) {
        mag = 1ULL << level;
        for (int i = level - 1; i >= 0; --i) {
            mag |= static_cast<uint64_t>(rd.decode(1024)) << i;
        }
    } else {
        mag = 0;
        for (int i = 15; i >= 0; --i) {
            mag |= static_cast<uint64_t>(rd.decode(1024)) << i;
        }
    }
    const int sign = rd.decode(m.sign.prob);
    m.sign.update(sign);
    return sign ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
}

inline uint32_t paeth(uint32_t a, uint32_t b, uint32_t c) {
    const int32_t p = static_cast<int32_t>(a) + static_cast<int32_t>(b) - static_cast<int32_t>(c);
    const int32_t pa = std::abs(p - static_cast<int32_t>(a));
    const int32_t pb = std::abs(p - static_cast<int32_t>(b));
    const int32_t pc = std::abs(p - static_cast<int32_t>(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

inline uint32_t get_sample(const uint8_t* base, uint32_t x, uint32_t y, size_t row_stride,
                           uint8_t c, uint8_t channels, uint8_t bps) {
    const uint8_t* p =
        base + static_cast<size_t>(y) * row_stride + (static_cast<size_t>(x) * channels + c) * bps;
    if (bps == 1) return *p;
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

}  // namespace

bool encode_tile(const uint8_t* src, uint32_t w, uint32_t h, size_t row_stride, uint8_t channels,
                 uint8_t bytes_per_sample, std::vector<uint8_t>& out_payload,
                 size_t max_allowed_bytes) {
    out_payload.clear();
    if (!src || w == 0 || h == 0 || channels == 0 ||
        (bytes_per_sample != 1 && bytes_per_sample != 2)) {
        return false;
    }

    const uint32_t mask = (bytes_per_sample == 1) ? 0xFFu : 0xFFFFu;
    const uint32_t mod = mask + 1u;
    const int64_t modulus = static_cast<int64_t>(mask) + 1;

    RangeEncoder re;
    PredictiveRCModels models;
    BitModel kind_bit[2];
    int prev_zero[kMaxPredictiveBands] = {1, 1, 1, 1, 1, 1, 1, 1};

    for (uint8_t c = 0; c < channels; ++c) {
        for (uint32_t y = 0; y < h; ++y) {
            // Find lowest cost predictor among 0=None, 1=Left, 2=Up, 3=Paeth
            std::array<uint64_t, 4> costs = {0, 0, 0, 0};
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t cur =
                    get_sample(src, x, y, row_stride, c, channels, bytes_per_sample);
                const uint32_t l =
                    (x > 0) ? get_sample(src, x - 1, y, row_stride, c, channels, bytes_per_sample)
                            : 0;
                const uint32_t u =
                    (y > 0) ? get_sample(src, x, y - 1, row_stride, c, channels, bytes_per_sample)
                            : 0;
                const uint32_t ul = (x > 0 && y > 0) ? get_sample(src, x - 1, y - 1, row_stride, c,
                                                                  channels, bytes_per_sample)
                                                     : 0;
                const uint32_t ps[4] = {0, l, u, paeth(l, u, ul)};

                for (int k = 0; k < 4; ++k) {
                    uint32_t r = (cur - ps[k]) & mask;
                    costs[k] += std::min(r, mod - r);
                }
            }

            const uint8_t kind =
                static_cast<uint8_t>(std::min_element(costs.begin(), costs.end()) - costs.begin());
            re.encode(kind & 1, kind_bit[0].prob);
            kind_bit[0].update(kind & 1);
            re.encode((kind >> 1) & 1, kind_bit[1].prob);
            kind_bit[1].update((kind >> 1) & 1);

            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t cur =
                    get_sample(src, x, y, row_stride, c, channels, bytes_per_sample);
                const uint32_t l =
                    (x > 0) ? get_sample(src, x - 1, y, row_stride, c, channels, bytes_per_sample)
                            : 0;
                const uint32_t u =
                    (y > 0) ? get_sample(src, x, y - 1, row_stride, c, channels, bytes_per_sample)
                            : 0;
                const uint32_t ul = (x > 0 && y > 0) ? get_sample(src, x - 1, y - 1, row_stride, c,
                                                                  channels, bytes_per_sample)
                                                     : 0;
                const uint32_t ps[4] = {0, l, u, paeth(l, u, ul)};

                int64_t s = static_cast<int64_t>((cur - ps[kind]) & mask);
                if (s > modulus / 2) s -= modulus;
                encode_coef(re, models, prev_zero[kind], s, kind);
            }

            if (max_allowed_bytes > 0 && re.output.size() >= max_allowed_bytes) {
                return false;  // Exceeded budget early
            }
        }
    }

    re.flush();
    if (max_allowed_bytes > 0 && re.output.size() >= max_allowed_bytes) {
        return false;
    }

    out_payload = std::move(re.output);
    return true;
}

bool decode_tile(const uint8_t* data, size_t size, uint8_t* dst, uint32_t w, uint32_t h,
                 size_t row_stride, uint8_t channels, uint8_t bytes_per_sample) {
    if (!data || size < 5 || !dst || w == 0 || h == 0 || channels == 0 ||
        (bytes_per_sample != 1 && bytes_per_sample != 2)) {
        return false;
    }

    const uint32_t mask = (bytes_per_sample == 1) ? 0xFFu : 0xFFFFu;
    const int64_t modulus = static_cast<int64_t>(mask) + 1;

    try {
        RangeDecoder rd(data, 0);
        rd.set_limit(size);
        PredictiveRCModels models;
        BitModel kind_bit[2];
        int prev_zero[kMaxPredictiveBands] = {1, 1, 1, 1, 1, 1, 1, 1};

        for (uint8_t c = 0; c < channels; ++c) {
            for (uint32_t y = 0; y < h; ++y) {
                const int k0 = rd.decode(kind_bit[0].prob);
                kind_bit[0].update(k0);
                const int k1 = rd.decode(kind_bit[1].prob);
                kind_bit[1].update(k1);
                const uint8_t kind = static_cast<uint8_t>(k0 | (k1 << 1));

                for (uint32_t x = 0; x < w; ++x) {
                    const int64_t s = decode_coef(rd, models, prev_zero[kind], kind);
                    const uint32_t l = (x > 0) ? get_sample(dst, x - 1, y, row_stride, c, channels,
                                                            bytes_per_sample)
                                               : 0;
                    const uint32_t u = (y > 0) ? get_sample(dst, x, y - 1, row_stride, c, channels,
                                                            bytes_per_sample)
                                               : 0;
                    const uint32_t ul = (x > 0 && y > 0) ? get_sample(dst, x - 1, y - 1, row_stride,
                                                                      c, channels, bytes_per_sample)
                                                         : 0;
                    const uint32_t ps[4] = {0, l, u, paeth(l, u, ul)};

                    const uint32_t r =
                        (s < 0) ? static_cast<uint32_t>(s + modulus) : static_cast<uint32_t>(s);
                    const uint32_t val = (ps[kind] + r) & mask;

                    uint8_t* p = dst + static_cast<size_t>(y) * row_stride +
                                 (static_cast<size_t>(x) * channels + c) * bytes_per_sample;
                    if (bytes_per_sample == 1) {
                        *p = static_cast<uint8_t>(val);
                    } else {
                        p[0] = static_cast<uint8_t>(val & 0xFF);
                        p[1] = static_cast<uint8_t>((val >> 8) & 0xFF);
                    }
                }
            }
        }
    } catch (...) {
        return false;
    }

    return true;
}

}  // namespace oxadel::predictive
