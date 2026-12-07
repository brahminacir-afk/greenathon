// PC test build only: jpeg::decode_jpeg_into() backed by jpegdec_emulator.py (Pillow),
// which replays pixels with the same block contract as JPEGDEC's draw callback.
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <string>
#include <vector>

#ifndef HOST_PYTHON
#define HOST_PYTHON "python3"
#endif
#ifndef HOST_JPEG_EMULATOR
#define HOST_JPEG_EMULATOR "jpegdec_emulator.py"
#endif

namespace jpeg {

inline DecodeStatus decode_jpeg_into(const uint8_t* data, size_t len, const JpegInfo& info, int shift,
                                     img::PilResizer& resizer, const YieldHook& hook) {
    DecodeStatus st;
    char path[] = "/tmp/litter_host_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        st.text = "host: mkstemp failed";
        return st;
    }
    const bool written = write(fd, data, len) == static_cast<ssize_t>(len);
    close(fd);
    if (!written) {
        unlink(path);
        st.text = "host: temp write failed";
        return st;
    }
    const std::string cmd = std::string(HOST_PYTHON) + " -I " + HOST_JPEG_EMULATOR + " " + path + " " +
                            std::to_string(shift) + (info.components == 1 ? " gray8" : " rgb565") + " 2>/dev/null";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) {
        unlink(path);
        st.text = "host: cannot start the JPEG emulator";
        return st;
    }
    uint8_t hdr[5];
    bool ok = fread(hdr, 1, 5, p) == 5;
    std::vector<uint8_t> block;
    bool failed = false;
    while (ok) {
        uint8_t b[11];
        if (fread(b, 1, 11, p) != 11) {
            ok = false;
            break;
        }
        const int x = b[0] | (b[1] << 8), y = b[2] | (b[3] << 8), used = b[4] | (b[5] << 8);
        const int h = b[6] | (b[7] << 8), pitch = b[8] | (b[9] << 8), bpp = b[10];
        if (x == 0xFFFF) break;
        block.resize(static_cast<size_t>(pitch) * h * (bpp / 8));
        if (fread(block.data(), 1, block.size(), p) != block.size()) {
            ok = false;
            break;
        }
        const img::PixelFormat fmt = bpp == 8 ? img::PIX_GRAY8 : img::PIX_RGB565_LE;
        if (!resizer.add_block(x, y, used, h, pitch, fmt, block.data())) {
            failed = true;   // like returning 0 from the JPEGDEC callback
            break;
        }
        if (hook.fn) hook.fn(hook.ctx);
    }
    pclose(p);
    unlink(path);
    if (failed) {
        st.text = resizer.error() ? resizer.error() : "host: resizer error";
        return st;
    }
    if (!ok) {
        st.text = "host emulator: invalid or corrupted JPEG";
        return st;
    }
    st.ok = true;
    return st;
}

}  // namespace jpeg
