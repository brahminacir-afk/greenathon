// Host test: streams an image through img::PilResizer in JPEGDEC-like MCU strips and writes
// the result, so the Python test can compare it with Pillow.
// usage: test_resize <in.raw> <w> <h> <fmt: rgb888|rgb565|gray8> <dst_w> <dst_h> <mcu_w> <mcu_h> <out.raw>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "image_preprocessing.h"

static void* host_alloc(size_t n, void*) { return malloc(n); }
static void host_free(void* p, void*) { free(p); }

int main(int argc, char** argv) {
    if (argc != 10) { fprintf(stderr, "bad args\n"); return 2; }
    const int w = atoi(argv[2]), h = atoi(argv[3]);
    const std::string fmt = argv[4];
    const int dw = atoi(argv[5]), dh = atoi(argv[6]), mw = atoi(argv[7]), mh = atoi(argv[8]);
    const int bpp = fmt == "rgb888" ? 3 : (fmt == "rgb565" ? 2 : 1);
    img::PixelFormat pf = fmt == "rgb888" ? img::PIX_RGB888 : (fmt == "rgb565" ? img::PIX_RGB565_LE : img::PIX_GRAY8);
    std::vector<unsigned char> src(static_cast<size_t>(w) * h * bpp);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(src.data(), 1, src.size(), f) != src.size()) { fprintf(stderr, "read error\n"); return 2; }
    fclose(f);
    img::Allocator a = {host_alloc, host_free, nullptr};
    img::PilResizer rs;
    if (!rs.begin(w, h, dw, dh, a)) { fprintf(stderr, "begin: %s\n", rs.error()); return 1; }
    // Emulate JPEGDEC: bands of mh rows; within a band, blocks of up to 4 MCUs, left to right.
    std::vector<unsigned char> block;
    for (int y = 0; y < h; y += mh) {
        const int bh = (y + mh > h) ? h - y : mh;
        for (int x = 0; x < w; x += 4 * mw) {
            const int pitch = 4 * mw;                      // full block width (may pass the edge)
            const int used = (x + pitch > w) ? w - x : pitch;
            block.assign(static_cast<size_t>(pitch) * bh * bpp, 0xEE);   // garbage past the edge
            for (int r = 0; r < bh; ++r)
                for (int c = 0; c < used; ++c)
                    for (int k = 0; k < bpp; ++k)
                        block[(static_cast<size_t>(r) * pitch + c) * bpp + k] = src[(static_cast<size_t>(y + r) * w + x + c) * bpp + k];
            if (!rs.add_block(x, y, used, bh, pitch, pf, block.data())) { fprintf(stderr, "add_block: %s\n", rs.error()); return 1; }
        }
    }
    std::vector<unsigned char> out(static_cast<size_t>(dw) * dh * 3);
    if (!rs.finish(out.data())) { fprintf(stderr, "finish: %s\n", rs.error()); return 1; }
    f = fopen(argv[9], "wb");
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    return 0;
}
