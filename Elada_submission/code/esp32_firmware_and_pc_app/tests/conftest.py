"""Shared fixtures. Software tests only: no physical ESP32 is used anywhere in this suite."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FW = ROOT / "firmware"          # PlatformIO layout (platformio.ini at the project root)
FW_SRC = FW / "src"             # main.cpp, model_data.cpp
FW_INC = FW / "include"         # every firmware header
HOST = ROOT / "tests" / "host"
sys.path.insert(0, str(ROOT / "pc_app"))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def make_scene(w: int, h: int, seed: int = 0, n_objects: int = 3) -> np.ndarray:
    """Synthetic 'sea' picture: blue-green texture with a few bright objects."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([20 + 30 * np.sin(xx / 17.0) + 10 * np.cos(yy / 11.0),
                    80 + 40 * np.sin((xx + yy) / 23.0),
                    120 + 50 * np.cos(yy / 19.0)], axis=-1)
    img += rng.normal(0, 12, img.shape)
    for _ in range(n_objects):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        r = max(3, min(w, h) // 12)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        img[mask] = rng.integers(180, 255, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def make_jpeg(tmp_path):
    def _make(name="img.jpg", w=640, h=480, seed=0, progressive=False, mode="RGB", quality=90, **kw) -> Path:
        arr = make_scene(w, h, seed)
        im = Image.fromarray(arr)
        if mode == "L":
            im = im.convert("L")
        elif mode == "CMYK":
            im = im.convert("CMYK")
        path = tmp_path / name
        im.save(path, "JPEG", quality=quality, progressive=progressive, **kw)
        return path
    return _make


def _compile(out: Path, sources: list[Path], extra: list[str]) -> None:
    cmd = ["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wshadow", "-Wformat=2",
           "-fsanitize=address,undefined", f"-I{FW_INC}", f"-I{HOST}",
           f'-DHOST_PYTHON="{sys.executable}"', f'-DHOST_JPEG_EMULATOR="{HOST / "jpegdec_emulator.py"}"',
           *extra, *map(str, sources), "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"compilation failed:\n{' '.join(cmd)}\n{r.stderr}")


@pytest.fixture(scope="session")
def host_bins(tmp_path_factory):
    """Compile the portable firmware code for the PC (g++ required)."""
    if os.name == "nt" or not shutil.which("g++"):
        pytest.skip("host firmware tests need Linux/WSL with g++ (pseudo-terminals, sanitizers)")
    d = tmp_path_factory.mktemp("bin")
    bins = {"units": d / "test_units", "resize": d / "test_resize", "firmware": d / "host_firmware"}
    _compile(bins["units"], [HOST / "test_units.cpp"], [])
    _compile(bins["resize"], [HOST / "test_resize.cpp"], [])
    # short RX timeout so the timeout test runs quickly
    _compile(bins["firmware"], [HOST / "host_firmware.cpp", FW_SRC / "model_data.cpp"], ["-DAPP_RX_TIMEOUT_MS=1500"])
    return bins


class HostDevice:
    """The real firmware state machine compiled for the PC, reachable through a pty."""

    def __init__(self, binary: Path, *args: str):
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
        self.proc = subprocess.Popen([str(binary), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, env=env)
        self.port = self.proc.stdout.readline().strip()
        if not self.port.startswith("/dev/"):
            raise RuntimeError(f"host firmware did not start: {self.proc.stderr.read()}")

    def close(self) -> str:
        self.proc.terminate()
        try:
            _, err = self.proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            _, err = self.proc.communicate()
        return err


@pytest.fixture
def host_device(host_bins):
    devices = []

    def _start(*args: str) -> HostDevice:
        dev = HostDevice(host_bins["firmware"], *args)
        devices.append(dev)
        return dev
    yield _start
    for dev in devices:
        err = dev.close()
        assert "ERROR: AddressSanitizer" not in err, err
        assert "runtime error" not in err, err
