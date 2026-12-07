// Host unit tests for the portable firmware code. Driven by tests/test_firmware_host.py.
//   test_units crc
//   test_units frames
//   test_units jpeginfo <file>            -> prints "valid w h comps progressive code"
//   test_units scale <w> <h> <prog> <S> <factor>
//   test_units fomo <out.bin> <grid> <thr> <S> <W> <H> <payload_out.bin>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "fomo_detection.h"
#include "jpeg_decoder.h"
#include "serial_protocol.h"

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

struct VecSink {
    std::vector<uint8_t> v;
    void write(const uint8_t* d, size_t n) { v.insert(v.end(), d, d + n); }
};

static int test_crc() {
    const char* s = "123456789";
    CHECK(proto::Crc32::compute(reinterpret_cast<const uint8_t*>(s), 9) == 0xCBF43926u);
    proto::Crc32 c;   // incremental == one shot
    c.update(reinterpret_cast<const uint8_t*>(s), 4);
    c.update(reinterpret_cast<const uint8_t*>(s) + 4, 5);
    CHECK(c.value() == 0xCBF43926u);
    CHECK(proto::Crc32::compute(nullptr, 0) == 0u);
    return failures;
}

static int test_frames() {
    typedef proto::FrameParser<64> P;
    // 1) two frames surrounded by noise, fed one byte at a time
    VecSink s;
    const uint8_t junk[] = {0x00, 0xA5, 0x13, 0x5A, 0xA5, 0xA5};
    s.write(junk, sizeof(junk));
    const uint8_t pay1[] = {1, 2, 3};
    proto::send_frame(s, 0x03, 7, pay1, 3);
    s.write(junk, sizeof(junk));
    proto::send_frame(s, 0x01, 8, nullptr, 0);
    P p;
    int got = 0;
    for (uint8_t b : s.v) {
        if (p.feed(b) == P::FRAME_READY) {
            const proto::Frame& f = p.frame();
            if (got == 0) CHECK(f.type == 0x03 && f.seq == 7 && f.len == 3 && f.payload[2] == 3);
            if (got == 1) CHECK(f.type == 0x01 && f.seq == 8 && f.len == 0);
            ++got;
        }
    }
    CHECK(got == 2);

    // 2) corrupted payload -> FRAME_BAD, then a good frame is still parsed
    VecSink c;
    proto::send_frame(c, 0x03, 1, pay1, 3);
    c.v[8] ^= 0x40;
    proto::send_frame(c, 0x04, 2, pay1, 3);
    P p2;
    int bad = 0, good = 0;
    for (uint8_t b : c.v) {
        const auto r = p2.feed(b);
        if (r == P::FRAME_BAD) ++bad;
        if (r == P::FRAME_READY) {
            ++good;
            CHECK(p2.frame().type == 0x04);
        }
    }
    CHECK(bad == 1 && good == 1);

    // 3) length above the parser limit is rejected immediately
    VecSink big;
    std::vector<uint8_t> payload(100, 0x55);
    proto::send_frame(big, 0x03, 3, payload.data(), payload.size());
    P p3;
    bool rejected = false;
    for (uint8_t b : big.v)
        if (p3.feed(b) == P::FRAME_BAD) rejected = true;
    CHECK(rejected);

    // 4) random noise never produces a frame
    P p4;
    unsigned seed = 12345;
    int spurious = 0;
    for (int i = 0; i < 200000; ++i) {
        seed = seed * 1103515245u + 12345u;
        if (p4.feed(static_cast<uint8_t>(seed >> 16)) == P::FRAME_READY) ++spurious;
    }
    CHECK(spurious == 0);
    return failures;
}

static int test_jpeginfo(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 2;
    std::vector<uint8_t> d;
    uint8_t buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    const jpeg::JpegInfo i = jpeg::parse_jpeg_info(d.data(), d.size());
    printf("%d %u %u %u %d %u\n", i.valid ? 1 : 0, i.width, i.height, i.components, i.progressive ? 1 : 0,
           i.error_code);
    return 0;
}

static int test_scale(int w, int h, int prog, int S, int factor) {
    jpeg::JpegInfo i;
    i.valid = true;
    i.width = static_cast<uint16_t>(w);
    i.height = static_cast<uint16_t>(h);
    i.progressive = prog != 0;
    printf("%d\n", jpeg::choose_scale_shift(i, S, factor));
    return 0;
}

static int test_fomo(int argc, char** argv) {
    if (argc != 9) return 2;
    const int grid = atoi(argv[3]);
    const float thr = static_cast<float>(atof(argv[4]));
    const int S = atoi(argv[5]);
    const uint32_t W = static_cast<uint32_t>(atoi(argv[6])), H = static_cast<uint32_t>(atoi(argv[7]));
    std::vector<int8_t> out(static_cast<size_t>(grid) * grid * 2);
    FILE* f = fopen(argv[2], "rb");
    if (!f || fread(out.data(), 1, out.size(), f) != out.size()) return 2;
    fclose(f);
    static fomo::Output o;
    if (!fomo::process(out.data(), grid, 2, 1.0f / 256.0f, -128, thr, S, 8, W, H, 32, o)) return 3;
    fomo::ResultMeta m = {static_cast<uint16_t>(W), static_cast<uint16_t>(H), static_cast<uint16_t>(W),
                          static_cast<uint16_t>(H), 0, 0, static_cast<uint8_t>(S), 11, 22, 33, 44};
    static uint8_t payload[16384];
    const size_t len = fomo::encode_result(o, m, payload, sizeof(payload));
    if (!len) return 4;
    f = fopen(argv[8], "wb");
    fwrite(payload, 1, len, f);
    fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string cmd = argv[1];
    if (cmd == "crc") return test_crc();
    if (cmd == "frames") return test_frames();
    if (cmd == "jpeginfo" && argc == 3) return test_jpeginfo(argv[2]);
    if (cmd == "scale" && argc == 7) return test_scale(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
    if (cmd == "fomo") return test_fomo(argc, argv);
    return 2;
}
