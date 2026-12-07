"""PC-only stand-in for JPEGDEC, used by the host build of the firmware (tests only).

Decodes a JPEG with Pillow and replays the pixels the way JPEGDEC's draw callback delivers
them: MCU-row bands, blocks of several MCUs from left to right, iWidthUsed clipped at the
right edge, last band clipped at the bottom, RGB565 little-endian or 8-bit grayscale.
DCT scaling (1/2^shift) is approximated with a box reduction (size rounded up, like JPEGDEC).

Output (stdout, binary): header <HHB> (decoded_w, decoded_h, bpp), then blocks
<HHHHHB> (x, y, width_used, height, pitch, bpp) + pitch*height pixels, ended by x = 0xFFFF.

usage: jpegdec_emulator.py <file.jpg> <shift 0..3> <rgb565|gray8>
"""
from __future__ import annotations

import struct
import sys

import numpy as np
from PIL import Image, JpegImagePlugin


def main() -> int:
    path, shift, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"decode error: {exc}\n")
        return 1
    sampling = JpegImagePlugin.get_sampling(im) if im.mode != "L" else 0
    mcu_w, mcu_h = {0: (8, 8), 1: (16, 8), 2: (16, 16)}.get(sampling, (8, 8))
    im = im.convert("L" if mode == "gray8" else "RGB")
    if shift:
        im = im.reduce(1 << shift)
    a = np.asarray(im)
    h, w = a.shape[:2]
    mw, mh = max(1, mcu_w >> shift), max(1, mcu_h >> shift)
    per_call = max(1, 2048 // (mcu_w * mcu_h))       # MAX_BUFFERED_PIXELS / MCU area
    pitch = mw * per_call
    if mode == "gray8":
        bpp, pix = 8, a.astype(np.uint8)
    else:
        bpp = 16
        r, g, b = (a[..., i].astype(np.uint16) for i in range(3))
        pix = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
        pix = pix.astype("<u2")
    out = sys.stdout.buffer
    out.write(struct.pack("<HHB", w, h, bpp))
    for y in range(0, h, mh):
        bh = min(mh, h - y)
        for x in range(0, w, pitch):
            used = min(pitch, w - x)
            block = np.full((bh, pitch), 0xA5A5 if bpp == 16 else 0xA5, dtype=pix.dtype)  # garbage
            block[:, :used] = pix[y:y + bh, x:x + used]
            out.write(struct.pack("<HHHHHB", x, y, used, bh, pitch, bpp))
            out.write(block.tobytes())
    out.write(struct.pack("<HHHHHB", 0xFFFF, 0, 0, 0, 0, 0))
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
