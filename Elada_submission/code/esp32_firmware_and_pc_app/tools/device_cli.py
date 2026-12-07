"""Command-line client for hardware tests (no GUI). Inference always runs on the ESP32.

    python tools/device_cli.py --port COM5 info
    python tools/device_cli.py --port COM5 detect photo.jpg [--threshold 0.5] [--repeat 20]
    python tools/device_cli.py --port COM5 detect broken.jpg --raw      # skip PC-side checks
    python tools/device_cli.py --port COM5 stall                        # expect ERROR TIMEOUT
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc_app"))

import image_visualization as viz  # noqa: E402
import protocol as P  # noqa: E402
import serial_client as sc  # noqa: E402


def print_info(info: P.DeviceInfo) -> None:
    print(f"firmware {info.firmware_version} (protocol v{info.protocol_version}) model_ok={info.model_ok}")
    print(f"  model input {info.input_size}x{info.input_size}x{info.input_channels}, grid {info.grid_size}, "
          f"in q=({info.input_scale:g}, {info.input_zero_point}), out q=({info.output_scale:g}, {info.output_zero_point})")
    print(f"  arena {info.arena_used}/{info.arena_size} B, PSRAM free {info.psram_free}/{info.psram_total} B, "
          f"heap free {info.heap_free} B, max JPG {info.max_jpeg_bytes} B")
    print(f"  status: {info.status_text}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    d = sub.add_parser("detect")
    d.add_argument("image", type=Path)
    d.add_argument("--threshold", type=float, default=0.0, help="0 = firmware default")
    d.add_argument("--repeat", type=int, default=1)
    d.add_argument("--raw", action="store_true", help="send the file as is (device-side validation test)")
    sub.add_parser("stall")
    args = ap.parse_args()

    s = sc.DeviceSession(args.port, args.baud, log_fn=lambda m: print("  log:", m))
    s.open()
    try:
        info = s.handshake()
        print_info(info)
        if args.cmd == "detect":
            if args.raw:
                data = args.image.read_bytes()
            else:
                chk = viz.check_jpeg(args.image, info.max_jpeg_bytes)
                if not chk.ok:
                    print("PC check failed:", "; ".join(chk.errors))
                    return 1
                data, note = viz.jpeg_bytes_for_device(chk, convert=True)
                if note:
                    print(note)
            for i in range(args.repeat):
                t0 = time.monotonic()
                try:
                    r = s.detect(data, args.threshold)
                except sc.DeviceError as exc:
                    print(f"[{i + 1}] ERROR: {exc}")
                    continue
                print(f"[{i + 1}] {len(r.cells)} cell(s), {len(r.regions)} region(s), max p {r.max_litter_prob:.3f}, "
                      f"decode {r.decode_us / 1000:.1f} ms, inference {r.inference_ms:.2f} ms, "
                      f"ESP32 total {r.total_ms} ms, round trip {time.monotonic() - t0:.2f} s")
                for c in r.cells:
                    print(f"     cell ({c.gx},{c.gy}) p={c.p_litter:.3f} center=({c.cx},{c.cy})")
            s.handshake()
            print("after run:")
            print_info(s.info)
        elif args.cmd == "stall":
            s._send(P.MSG_START, P.encode_start(10000, 0, 0.0))
            print("START sent, sending nothing else; waiting for the ESP32 timeout...")
            t0 = time.monotonic()
            while time.monotonic() - t0 < 15:
                f = s._next_frame(0.2)
                if f and f.type == P.MSG_ERROR:
                    code, text = P.decode_error(f.payload)
                    print(f"ESP32 ERROR {P.ERROR_NAMES.get(code)} after {time.monotonic() - t0:.1f} s: {text}")
                    return 0 if code == 5 else 1
            print("no timeout error received")
            return 1
    except sc.DeviceError as exc:
        print("ERROR:", exc)
        return 1
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
