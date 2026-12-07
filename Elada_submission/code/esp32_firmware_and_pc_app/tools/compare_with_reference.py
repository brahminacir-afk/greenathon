"""Validation tool: compare the ESP32 result with a PC reference (VALIDATION ONLY).

The desktop app never runs the model on the PC. This tool does, on purpose, to check that the
ESP32 reproduces the training pipeline:

  reference = PIL RGB + BILINEAR resize (training preprocessing) -> model_int8.tflite (TFLite
              reference kernels) -> litter grid

Hardware mode (ESP32 connected):
    python tools/compare_with_reference.py --port COM5 --image path/to/photo.jpg
  Sends the JPG to the ESP32 with the preview flag, then compares
    * the ESP32 model input (PREVIEW) with the PIL reference input (pixel differences)
    * the ESP32 litter grid with the PC reference grid (probability differences, cell agreement)

Offline mode (no hardware): estimates the effect of the ESP32 decoding choices
(RGB565 output of JPEGDEC, DCT down-scaling) using a Pillow emulation:
    python tools/compare_with_reference.py --simulate --image photo.jpg [--image other.jpg ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc_app"))
MODEL = ROOT / "models" / "model_int8.tflite"


class Reference:
    def __init__(self, model: Path = MODEL):
        import tensorflow as tf
        self.it = tf.lite.Interpreter(model_path=str(model),
                                      experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.size = int(self.inp["shape"][1])

    def preprocess(self, path: Path) -> np.ndarray:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR))

    def litter_grid(self, rgb: np.ndarray) -> np.ndarray:
        scale, zp = self.inp["quantization"]
        q = np.clip(np.round(rgb.astype(np.float32) / scale) + zp, -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])[0]
        oscale, ozp = self.out["quantization"]
        return (y[..., 1].astype(np.float32) - ozp) * oscale


def esp_like_input(path: Path, size: int, min_factor: int = 4) -> tuple[np.ndarray, int]:
    """Emulate the firmware: DCT scaling choice, RGB565 pixels, Pillow-exact resize."""
    with Image.open(path) as im:
        progressive = bool(im.info.get("progressive") or im.info.get("progression"))
        gray = im.mode == "L"
        w, h = im.size
        shift = 3 if progressive else 0
        if not progressive and min_factor > 0:
            for s in (3, 2, 1):
                if -(-w // (1 << s)) >= min_factor * size and -(-h // (1 << s)) >= min_factor * size:
                    shift = s
                    break
        im = im.convert("L" if gray else "RGB")
        if shift:
            im = im.reduce(1 << shift)
        a = np.asarray(im)
        if gray:
            a = np.stack([a] * 3, -1)
        else:   # RGB565 round trip (JPEGDEC RGB565_LITTLE_ENDIAN, then bit replication)
            r5, g6, b5 = a[..., 0] >> 3, a[..., 1] >> 2, a[..., 2] >> 3
            a = np.stack([(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)], -1).astype(np.uint8)
    return np.asarray(Image.fromarray(a).resize((size, size), Image.Resampling.BILINEAR)), shift


def report(name: str, ref_in, ref_grid, dev_in, dev_grid, thr: float) -> None:
    d_in = np.abs(ref_in.astype(int) - dev_in.astype(int))
    d_p = np.abs(ref_grid - dev_grid)
    ref_cells, dev_cells = ref_grid >= thr, dev_grid >= thr
    agree = (ref_cells == dev_cells).mean() * 100
    print(f"{name}\n  input  |diff| mean {d_in.mean():.2f}, max {d_in.max()} (levels 0..255)\n"
          f"  litter |p diff| mean {d_p.mean():.4f}, max {d_p.max():.4f}\n"
          f"  cells >= {thr:.2f}: reference {int(ref_cells.sum())}, device {int(dev_cells.sum())}, "
          f"agreement {agree:.1f}% of {ref_cells.size} cells")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, action="append", required=True)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--simulate", action="store_true", help="offline emulation, no ESP32")
    args = ap.parse_args()
    ref = Reference()

    if args.simulate:
        for path in args.image:
            ri = ref.preprocess(path)
            di, shift = esp_like_input(path, ref.size)
            report(f"{path.name} (emulated ESP32, DCT 1/{1 << shift}, RGB565)", ri, ref.litter_grid(ri), di,
                   ref.litter_grid(di), args.threshold)
        return 0

    if not args.port:
        ap.error("--port is required unless --simulate is used")
    import serial_client as sc
    session = sc.DeviceSession(args.port, args.baud, log_fn=print)
    session.open()
    try:
        info = session.handshake()
        print(f"ESP32 firmware {info.firmware_version}: {info.status_text}")
        for path in args.image:
            res = session.detect(path.read_bytes(), args.threshold, preview=True)
            ri = ref.preprocess(path)
            di = np.frombuffer(res.preview.rgb, np.uint8).reshape(res.preview.height, res.preview.width, 3)
            dev_grid = np.array(res.litter_probability_grid(), dtype=np.float32)
            report(f"{path.name} (ESP32, DCT 1/{1 << res.jpeg_scale_shift}, inference {res.inference_ms:.2f} ms)",
                   ri, ref.litter_grid(ri), di, dev_grid, args.threshold)
            # Same input, model only: isolates TFLM/ESP-NN arithmetic from preprocessing.
            d_model = np.abs(ref.litter_grid(di) - dev_grid)
            print(f"  model only (ESP32 input on PC vs ESP32): |p diff| max {d_model.max():.4f}")
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
