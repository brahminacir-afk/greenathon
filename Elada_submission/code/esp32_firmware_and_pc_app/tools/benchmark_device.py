"""On-device benchmark: send test images to the ESP32 and record its timings and outputs.

    python tools/benchmark_device.py --port COM3 --dataset ../dataset --n 200 --out ../benchmarks/device_v2.json
    python tools/benchmark_device.py ... --watts 0.85     # USB wattmeter reading -> J/image, FPS/W

Jury metrics (GREENATHON P5): latency p50/p95, FPS, RAM, model size, chip temperature, energy.

Every image is decoded, resized, quantized and run through the model ON THE ESP32. The JSON
keeps, per image, the ESP32 stage timings and the full litter-probability grid returned by
the board, so accuracy can be computed from the device's own outputs (standalone/fomo_lib.py).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc_app"))

import image_visualization as viz  # noqa: E402
import serial_client as sc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200, help="first N images of the split (sorted), 0 = all")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--watts", type=float, default=None, help="board power read on a USB wattmeter during the run")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "model_int8.tflite", help="for the model size")
    args = ap.parse_args()

    files = sorted((args.dataset / args.split / "images").glob("*.jpg"))
    if args.n:
        files = files[:args.n]
    last_stats: dict = {}

    def on_log(msg: str) -> None:
        if "stats " in msg:
            last_stats.clear()
            last_stats.update({k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", msg)})

    s = sc.DeviceSession(args.port, args.baud, log_fn=on_log)
    s.open()
    try:
        info = s.handshake()
        dev = {k: getattr(info, k) for k in ("firmware_version", "input_size", "grid_size", "arena_used",
                                              "arena_size", "psram_free", "heap_free", "status_text",
                                              "default_threshold")}
        print(f"device: {dev}", flush=True)
        rows = []
        t_all = time.monotonic()
        for i, f in enumerate(files):
            chk = viz.check_jpeg(f, info.max_jpeg_bytes)
            data, _ = viz.jpeg_bytes_for_device(chk, convert=True)
            t0 = time.monotonic()
            try:
                r = s.detect(data, 0.0)
            except sc.DeviceError as exc:
                rows.append({"image": f.name, "error": str(exc)})
                continue
            rows.append({
                "image": f.name, "jpeg_bytes": len(data), "decode_ms": r.decode_us / 1000,
                "quantize_ms": r.quantize_us / 1000, "inference_ms": r.inference_us / 1000,
                "postprocess_ms": r.postprocess_us / 1000, "esp32_total_ms": r.total_ms,
                "round_trip_ms": (time.monotonic() - t0) * 1000, "n_cells": len(r.cells),
                "max_p": r.max_litter_prob, **({"temp_c": last_stats.get("temp_c"),
                                                "psram_free": last_stats.get("psram_free"),
                                                "heap_free": last_stats.get("heap_free")} if last_stats else {}),
                "grid": [[round(v, 4) for v in row] for row in r.litter_probability_grid()],
            })
            if (i + 1) % 20 == 0:
                inf = [x["inference_ms"] for x in rows if "inference_ms" in x]
                print(f"  {i + 1}/{len(files)}  inference median {st.median(inf):.1f} ms", flush=True)
        ok = [x for x in rows if "error" not in x]

        def stats(key):
            v = sorted(x[key] for x in ok if x.get(key) is not None)
            if not v:
                return None
            pct = lambda q: v[min(len(v) - 1, int(round(q * (len(v) - 1))))]
            return {"mean": st.mean(v), "median": st.median(v), "p50": pct(0.50), "p95": pct(0.95),
                    "min": v[0], "max": v[-1]}

        summary = {k: stats(k) for k in ("decode_ms", "quantize_ms", "inference_ms", "postprocess_ms",
                                         "esp32_total_ms", "round_trip_ms", "temp_c")}
        tot = summary["esp32_total_ms"]
        jury = {
            "board": "ESP32-S3-DevKitC-1 N16R8 (Xtensa LX7 dual-core 240 MHz, 512 KB SRAM, 8 MB PSRAM, 16 MB flash)",
            "category": "microcontroller",
            "model_format": "TFLite INT8 (TensorFlow Lite Micro + ESP-NN)",
            "input_image": "640x640 JPEG (dataset resolution), resized on the board to the model input",
            "latency_p50_ms": tot["p50"], "latency_p95_ms": tot["p95"],
            "fps_on_board": 1000.0 / tot["mean"],
            "fps_end_to_end_usb": 1000.0 / summary["round_trip_ms"]["mean"],
            "nn_inference_p50_ms": summary["inference_ms"]["p50"],
            "model_size_bytes": args.model.stat().st_size if args.model.exists() else None,
            "tensor_arena_used_bytes": dev["arena_used"],
            "psram_used_bytes": (info.psram_total - min(x.get("psram_free") or info.psram_free for x in ok)),
            "internal_heap_free_bytes": min(x.get("heap_free") or info.heap_free for x in ok),
            "temp_c_start": next((x["temp_c"] for x in ok if x.get("temp_c") is not None), None),
            "temp_c_end": next((x["temp_c"] for x in reversed(ok) if x.get("temp_c") is not None), None),
            "temp_c_max": summary["temp_c"]["max"] if summary["temp_c"] else None,
            "throttling": "none (ESP32-S3 has no thermal throttling; clock fixed at 240 MHz)",
        }
        if args.watts:
            jury.update({"power_w": args.watts, "energy_j_per_image": args.watts * tot["mean"] / 1000.0,
                         "fps_per_w": jury["fps_on_board"] / args.watts})
        summary["jury"] = jury
        out = {"device": dev, "n_images": len(files), "n_errors": len(rows) - len(ok),
               "wall_seconds": time.monotonic() - t_all, "summary": summary, "images": rows}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out), encoding="utf-8")
        print(json.dumps(summary, indent=1))
        print("saved", args.out)
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
