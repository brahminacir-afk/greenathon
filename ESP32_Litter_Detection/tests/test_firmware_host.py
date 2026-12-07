"""Firmware code compiled for the PC (software tests, NOT hardware tests).

* unit tests of the portable C++ (CRC, frame parser, JPEG header parser, FOMO post-processing)
* the streaming resizer is bit-identical to Pillow's BILINEAR resize
* end-to-end: the real PC client (serial_client.DeviceSession) talks to the real firmware
  state machine (device_app.h) through a pseudo-terminal. The neural network is replaced by a
  stub on the PC (tests/host/host_inference_stub.h); real inference only happens on the ESP32.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time

import numpy as np
import pytest
import serial
from PIL import Image

import protocol as P
import serial_client as sc


def run(*cmd) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=120)


# ----------------------------------------------------------------------------- C++ unit tests
def test_cpp_crc_and_frame_parser(host_bins):
    for name in ("crc", "frames"):
        r = run(host_bins["units"], name)
        assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("kw,expected", [
    ({}, (1, 640, 480, 3, 0)),
    ({"progressive": True}, (1, 640, 480, 3, 1)),
    ({"mode": "L", "w": 33, "h": 7}, (1, 33, 7, 1, 0)),
    ({"w": 1, "h": 1}, (1, 1, 1, 3, 0)),
])
def test_cpp_jpeg_header_parser(host_bins, make_jpeg, kw, expected):
    out = run(host_bins["units"], "jpeginfo", make_jpeg(**kw)).stdout.split()
    assert tuple(map(int, out[:5])) == expected


def test_cpp_jpeg_header_parser_rejects_bad_files(host_bins, tmp_path, make_jpeg):
    png = tmp_path / "x.jpg"
    Image.new("RGB", (8, 8)).save(png, "PNG")
    trunc = tmp_path / "t.jpg"
    trunc.write_bytes(make_jpeg().read_bytes()[:100])
    cmyk = make_jpeg("c.jpg", mode="CMYK")
    codes = {}
    for name, path in (("png", png), ("trunc", trunc), ("cmyk", cmyk)):
        valid, *_, code = run(host_bins["units"], "jpeginfo", path).stdout.split()
        assert valid == "0"
        codes[name] = int(code)
    assert codes["png"] == 8                      # NOT_JPEG
    assert codes["cmyk"] == 9                     # UNSUPPORTED_JPEG
    assert codes["trunc"] in (8, 10)


@pytest.mark.parametrize("w,h,prog,factor,expected", [
    (4000, 3000, 0, 4, 2),     # 1000x750 >= 384
    (640, 480, 0, 4, 0),       # 320x240 < 384
    (1600, 1200, 0, 4, 1),     # 1/4 = 400x300 (300 < 384) too small, 1/2 = 800x600 ok
    (800, 600, 1, 4, 3),       # progressive: always 1/8
    (4000, 3000, 0, 0, 0),     # factor 0: always full resolution
])
def test_cpp_scale_selection(host_bins, w, h, prog, factor, expected):
    assert int(run(host_bins["units"], "scale", w, h, prog, 96, factor).stdout) == expected


def python_fomo(out: np.ndarray, grid: int, thr: float, S: int, W: int, H: int):
    p_l = (out[..., 1].astype(int) + 128) / 256.0
    cells = [(gx, gy) for gy in range(grid) for gx in range(grid) if p_l[gy, gx] >= thr]
    seen, regions = set(), []
    for c in cells:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            gx, gy = stack.pop()
            comp.append((gx, gy))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (gx + dx, gy + dy)
                    if n in set(cells) and n not in seen:
                        seen.add(n)
                        stack.append(n)
        regions.append(sorted(comp))
    return p_l, cells, regions


@pytest.mark.parametrize("seed", range(4))
def test_cpp_fomo_postprocessing_matches_python(host_bins, tmp_path, seed):
    rng = np.random.default_rng(seed)
    grid, thr, S, W, H = 12, 0.5, 96, 1000, 750
    out = rng.integers(-128, 128, (grid, grid, 2)).astype(np.int8)
    out[..., 1] = np.where(rng.random((grid, grid)) < 0.15, rng.integers(10, 127, (grid, grid)), -100)
    (tmp_path / "out.bin").write_bytes(out.tobytes())
    r = run(host_bins["units"], "fomo", tmp_path / "out.bin", grid, thr, S, W, H, tmp_path / "res.bin")
    assert r.returncode == 0, r.stderr
    res = P.decode_result((tmp_path / "res.bin").read_bytes())
    p_l, cells, regions = python_fomo(out, grid, thr, S, W, H)
    assert [(c.gx, c.gy) for c in res.cells] == cells
    assert res.grid_q == list(out[..., 1].ravel())
    assert res.max_litter_prob == pytest.approx(p_l.max())
    for c in res.cells:
        assert c.p_litter == pytest.approx(p_l[c.gy, c.gx])
        assert (c.x0, c.x1) == (c.gx * 8 * W // S, (c.gx + 1) * 8 * W // S)
        assert (c.y0, c.y1) == (c.gy * 8 * H // S, (c.gy + 1) * 8 * H // S)
    def bbox(comp):
        xs, ys = [c[0] for c in comp], [c[1] for c in comp]
        return (min(xs), min(ys), max(xs), max(ys), len(comp))
    assert sorted((r.gx0, r.gy0, r.gx1, r.gy1, r.n_cells) for r in res.regions) == sorted(map(bbox, regions))
    for r in res.regions:                         # centroid lies inside the region, mean <= max
        assert r.x0 <= r.centroid_x <= r.x1 and r.y0 <= r.centroid_y <= r.y1
        assert r.mean_p <= r.max_p + 1e-6


# ----------------------------------------------------------------------------- resize exactness
@pytest.mark.parametrize("w,h,s,fmt", [
    (640, 480, 96, "rgb888"), (1000, 750, 96, "rgb888"), (97, 61, 96, "rgb888"), (50, 40, 96, "rgb888"),
    (96, 96, 96, "rgb888"), (1234, 567, 128, "rgb888"), (200, 1000, 128, "rgb888"), (3, 700, 96, "rgb888"),
    (1, 1, 96, "rgb888"), (500, 1, 96, "rgb888"), (640, 480, 96, "gray8"), (90, 300, 96, "gray8"),
])
def test_resize_is_bit_identical_to_pillow(host_bins, tmp_path, w, h, s, fmt):
    rng = np.random.default_rng(w * 7 + h)
    if fmt == "rgb888":
        a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        ref = np.asarray(Image.fromarray(a).resize((s, s), Image.Resampling.BILINEAR))
    else:
        a = rng.integers(0, 256, (h, w), dtype=np.uint8)
        ref = np.asarray(Image.fromarray(a, "L").convert("RGB").resize((s, s), Image.Resampling.BILINEAR))
    a.tofile(tmp_path / "in.raw")
    r = run(host_bins["resize"], tmp_path / "in.raw", w, h, fmt, s, s, 16, 8, tmp_path / "out.raw")
    assert r.returncode == 0, r.stderr
    out = np.fromfile(tmp_path / "out.raw", np.uint8).reshape(s, s, 3)
    assert np.array_equal(out, ref)


def test_resize_rgb565_input_matches_pillow_on_565_quantized_image(host_bins, tmp_path):
    """Colour JPEGs reach the resizer as RGB565 (JPEGDEC). Given the same 565 pixels, the result
    is still exactly Pillow's; the only difference vs training is the 565 quantization itself."""
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)
    r5, g6, b5 = (a[..., 0] >> 3).astype(np.uint16), (a[..., 1] >> 2).astype(np.uint16), (a[..., 2] >> 3).astype(np.uint16)
    (((r5 << 11) | (g6 << 5) | b5).astype("<u2")).tofile(tmp_path / "in.raw")
    expanded = np.stack([(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)], -1).astype(np.uint8)
    ref = np.asarray(Image.fromarray(expanded).resize((96, 96), Image.Resampling.BILINEAR))
    r = run(host_bins["resize"], tmp_path / "in.raw", 400, 300, "rgb565", 96, 96, 16, 16, tmp_path / "out.raw")
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.fromfile(tmp_path / "out.raw", np.uint8).reshape(96, 96, 3), ref)


# ----------------------------------------------------------------------------- end-to-end over a pty
def connect(dev, **kw) -> sc.DeviceSession:
    logs = []
    s = sc.DeviceSession(dev.port, 921600, log_fn=logs.append, **kw)
    s.logs = logs
    s.open()
    s.handshake()
    return s


def reference_input(path, size=96) -> np.ndarray:
    """Training preprocessing: PIL RGB + BILINEAR resize."""
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def test_e2e_detection_with_preview(host_device, make_jpeg):
    dev = host_device()
    s = connect(dev)
    assert s.info.model_ok and s.info.input_size == 96 and s.info.grid_size == 12
    assert s.info.input_scale == 1.0 and s.info.input_zero_point == -128
    assert "HOST STUB" in s.info.status_text
    path = make_jpeg(w=640, h=480, seed=5)
    stages = []
    res = s.detect(path.read_bytes(), threshold=0.6, preview=True, progress=lambda t, f: stages.append((t, f)))
    assert (res.jpeg_width, res.jpeg_height, res.jpeg_scale_shift) == (640, 480, 0)
    assert res.threshold == pytest.approx(0.6) and res.total_ms is not None
    assert res.preview is not None and (res.preview.width, res.preview.height) == (96, 96)
    # The model input built by the firmware (JPEG -> RGB565 -> PIL-exact resize) is within the
    # RGB565 quantization error of the training preprocessing.
    mine = np.frombuffer(res.preview.rgb, np.uint8).reshape(96, 96, 3).astype(int)
    diff = np.abs(mine - reference_input(path).astype(int))
    assert diff.mean() < 2.5 and diff.max() <= 8
    # stub: litter probability = mean red of the cell -> check consistency of cells and grid
    probs = np.array(res.litter_probability_grid())
    assert {(c.gx, c.gy) for c in res.cells} == {(gx, gy) for gy in range(12) for gx in range(12) if probs[gy, gx] >= 0.6}
    assert stages[-1] == ("Done", 1.0) and any("inference" in t.lower() for t, _ in stages)
    s.close()


def test_e2e_large_image_uses_dct_scaling(host_device, make_jpeg):
    s = connect(host_device())
    res = s.detect(make_jpeg(w=2000, h=1500).read_bytes())
    # 1/4 would give 500x375 (375 < 4*96): the firmware decodes at 1/2
    assert res.jpeg_scale_shift == 1 and (res.decoded_width, res.decoded_height) == (1000, 750)
    s.close()


def test_e2e_grayscale_and_tall_image(host_device, make_jpeg):
    s = connect(host_device())
    res = s.detect(make_jpeg(mode="L", w=200, h=900).read_bytes(), preview=True)
    assert res.flags & P.RESULT_FLAG_GRAYSCALE
    pv = np.frombuffer(res.preview.rgb, np.uint8).reshape(96, 96, 3)
    assert (pv[..., 0] == pv[..., 1]).all()
    s.close()


def test_e2e_progressive_jpeg_reported(host_device, make_jpeg):
    s = connect(host_device())
    res = s.detect(make_jpeg(progressive=True, w=800, h=800).read_bytes())
    assert res.progressive and res.jpeg_scale_shift == 3
    s.close()


def test_e2e_several_images_in_a_row(host_device, make_jpeg):
    s = connect(host_device())
    for i in range(4):
        res = s.detect(make_jpeg(f"i{i}.jpg", w=300 + 50 * i, h=200, seed=i).read_bytes())
        assert res.jpeg_width == 300 + 50 * i
    s.close()


def test_e2e_invalid_image_errors(host_device, make_jpeg, tmp_path):
    s = connect(host_device())
    with pytest.raises(sc.DeviceError) as e:
        s.detect(b"this is not a jpeg at all" * 10)
    assert e.value.code == 8
    jpg = make_jpeg().read_bytes()
    with pytest.raises(sc.DeviceError) as e:
        s.detect(jpg[: len(jpg) // 2])                     # truncated scan data
    assert e.value.code in (10,)
    cmyk = make_jpeg("c.jpg", mode="CMYK").read_bytes()
    with pytest.raises(sc.DeviceError) as e:
        s.detect(cmyk)
    assert e.value.code == 9
    res = s.detect(jpg)                                    # still works afterwards
    assert res.jpeg_width == 640
    s.close()


def test_e2e_size_checked_before_allocation(host_device):
    s = connect(host_device())
    s.info.max_jpeg_bytes = 10 << 20                       # bypass the client-side check
    with pytest.raises(sc.DeviceError) as e:
        s.detect(b"\xFF\xD8" + b"\x00" * (5 << 20))
    assert e.value.code == 3                               # TOO_LARGE, sent before any DATA
    s.close()


def test_e2e_memory_allocation_failure(host_device, make_jpeg):
    s = connect(host_device("--fail-alloc-above", "200000"))
    with pytest.raises(sc.DeviceError) as e:
        s.detect(make_jpeg(w=1500, h=1200, quality=100).read_bytes())   # > 200 kB file
    assert e.value.code == 4
    res = s.detect(make_jpeg("small.jpg", w=200, h=150).read_bytes())  # small image still works
    assert res.jpeg_width == 200
    s.close()


def test_e2e_inference_failure(host_device, make_jpeg):
    s = connect(host_device("--fail-invoke"))
    with pytest.raises(sc.DeviceError) as e:
        s.detect(make_jpeg().read_bytes())
    assert e.value.code == 13
    s.close()


def test_e2e_model_not_ready(host_device, make_jpeg):
    s = connect(host_device("--no-arena"))
    assert not s.info.model_ok and "arena" in s.info.status_text
    with pytest.raises(sc.DeviceError, match="not ready"):
        s.detect(make_jpeg().read_bytes())
    s.close()


def test_e2e_device_timeout_when_pc_stalls(host_device):
    dev = host_device()
    s = connect(dev)
    s._send(P.MSG_START, P.encode_start(5000, 0, 0.5))
    deadline = time.monotonic() + 5
    codes = []
    while time.monotonic() < deadline and 5 not in codes:
        f = s._next_frame(0.2)
        if f and f.type == P.MSG_ERROR:
            codes.append(P.decode_error(f.payload)[0])
    assert 5 in codes                                      # ERROR(TIMEOUT) after APP_RX_TIMEOUT_MS
    s.close()


def test_e2e_crc_mismatch_detected(host_device, make_jpeg):
    s = connect(host_device())
    jpg = make_jpeg().read_bytes()
    s._send(P.MSG_START, P.encode_start(len(jpg), P.crc32(jpg) ^ 1, 0.5))
    assert s._next_frame(1.0).type == P.MSG_RECEIVING
    for off in range(0, len(jpg), 4096):
        s._send(P.MSG_DATA, P.encode_data(off, jpg[off:off + 4096]))
        assert s._next_frame(1.0).type == P.MSG_ACK
    s._send(P.MSG_END, P.encode_end(len(jpg)))
    f = s._next_frame(2.0)
    assert f.type == P.MSG_ERROR and P.decode_error(f.payload)[0] == 6
    s.close()


def test_e2e_abort_and_bad_state(host_device, make_jpeg):
    s = connect(host_device())
    cancel = threading.Event()
    calls = []

    def progress(text, frac):
        calls.append(frac)
        if frac > 0.1:
            cancel.set()
    big = make_jpeg(w=1600, h=1200, quality=95).read_bytes()
    with pytest.raises(sc.TransferCancelled):
        s.detect(big, progress=progress, cancel=cancel)
    s._send(P.MSG_DATA, P.encode_data(0, b"xx"))           # DATA without START
    f = s._next_frame(1.0)
    while f and f.type != P.MSG_ERROR:
        f = s._next_frame(1.0)
    assert P.decode_error(f.payload)[0] == 1               # BAD_STATE
    assert s.detect(make_jpeg("ok.jpg").read_bytes()).jpeg_width == 640
    s.close()


class NoisySerial(serial.Serial):
    """Corrupts one byte in every 3rd DATA frame and injects noise between writes."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_data = 0

    def write(self, data):
        if len(data) > 7 and data[2] == P.MSG_DATA:
            self.n_data += 1
            if self.n_data % 3 == 0:
                data = bytearray(data)
                data[len(data) // 2] ^= 0x10
                data = b"\x00\xA5\x13" + bytes(data)
        return super().write(data)


def test_e2e_corrupted_chunks_are_retransmitted(host_device, make_jpeg):
    dev = host_device()
    s = sc.DeviceSession(dev.port, 921600, serial_factory=NoisySerial, chunk_size=1024)
    s.open()
    s.handshake()
    jpg = make_jpeg(w=800, h=600, quality=95).read_bytes()
    res = s.detect(jpg)
    assert res.jpeg_width == 800
    assert s.retransmissions >= len(jpg) // 1024 // 3 - 1
    s.close()


def test_e2e_device_disconnect_during_transfer(host_device, make_jpeg):
    dev = host_device()
    s = connect(dev)
    jpg = make_jpeg(w=1600, h=1200, quality=95).read_bytes()

    def kill_soon(text, frac):
        if frac > 0.05 and dev.proc.poll() is None:
            dev.proc.kill()
    with pytest.raises((sc.DeviceDisconnected, sc.DeviceTimeout)):
        s.detect(jpg, progress=kill_soon)
    s.close()


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX pseudo-terminals")
def test_e2e_handshake_timeout_on_silent_port(tmp_path):
    import pty
    master, slave = pty.openpty()
    try:
        s = sc.DeviceSession(os.ttyname(slave), 921600, handshake_timeout=1.0)
        s.open()
        with pytest.raises(sc.DeviceTimeout, match="No answer"):
            s.handshake()
        s.close()
    finally:
        os.close(master)
        os.close(slave)


# ----------------------------------------------------------------------------- Arduino code paths
def test_arduino_sources_compile_against_api_stubs(tmp_path):
    """Syntax/type check of the ESP32-only code (JPEGDEC, TFLM, heap_caps, Serial) against stub
    headers that mirror the documented APIs. This is NOT an ESP32 build; see README for that."""
    import shutil
    from conftest import FW_INC, FW_SRC, HOST
    if os.name == "nt" or not shutil.which("g++"):
        pytest.skip("g++ not available")
    src = tmp_path / "sketch.cpp"
    src.write_text(f'#include "{(FW_SRC / "main.cpp").as_posix()}"\n')
    r = subprocess.run(["g++", "-std=gnu++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-DARDUINO=10819",
                        f"-I{HOST / 'arduino_stubs'}", f"-I{FW_INC}", str(src)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
