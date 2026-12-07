"""PlatformIO project checks: platformio.ini at the project root, firmware in firmware/src and
firmware/include. Configuration only; the real ESP32-S3 build is `pio run` (README section 3)."""
from __future__ import annotations

import configparser
import re

from conftest import FW, FW_INC, FW_SRC, ROOT


def _ini() -> configparser.ConfigParser:
    cp = configparser.ConfigParser(interpolation=None)   # keep ${env.build_flags} as text
    assert cp.read(ROOT / "platformio.ini", encoding="utf-8"), "platformio.ini missing"
    return cp


def _lines(value: str) -> list[str]:
    return [ln.strip() for ln in value.splitlines() if ln.strip()]


def test_directories_match_the_files():
    pio = _ini()["platformio"]
    assert (ROOT / pio["src_dir"]).resolve() == FW_SRC.resolve()
    assert (ROOT / pio["include_dir"]).resolve() == FW_INC.resolve()
    assert (FW_SRC / "main.cpp").is_file() and (FW_SRC / "model_data.cpp").is_file()
    assert not list(FW.rglob("*.ino")), "a .ino file would be converted again by PlatformIO"


def test_every_project_include_resolves():
    # Quoted includes of the firmware must be in firmware/include (TFLM and esp_* come from the
    # core, host_* headers only exist in the PC test build).
    missing = []
    for src in [*FW_SRC.glob("*.cpp"), *FW_INC.glob("*.h")]:
        for name in re.findall(r'^\s*#include\s+"([^"]+)"', src.read_text(encoding="utf-8"), re.M):
            if name.startswith(("tensorflow/", "esp_", "host_")):
                continue
            if not (FW_INC / name).is_file():
                missing.append(f"{src.name}: {name}")
    assert missing == []


def test_environments_and_usb_modes():
    cp = _ini()
    envs = [s.split(":", 1)[1] for s in cp.sections() if s.startswith("env:")]
    assert set(envs) == {"esp32s3-com", "esp32s3-usb"}
    assert cp["platformio"]["default_envs"] in envs
    common = _lines(cp["env"]["build_flags"])
    assert "-DCORE_DEBUG_LEVEL=0" in common      # no log text on the binary serial link
    assert "-DARDUINO_USB_MODE=1" in common      # Hardware CDC and JTAG
    for env, cdc in (("esp32s3-com", "0"), ("esp32s3-usb", "1")):
        flags = _lines(cp[f"env:{env}"]["build_flags"])
        assert flags[0] == "${env.build_flags}", f"{env} must keep the shared flags"
        assert f"-DARDUINO_USB_CDC_ON_BOOT={cdc}" in flags


def test_board_platform_and_libraries():
    env = _ini()["env"]
    assert env["framework"] == "arduino"
    assert env["board"] == "esp32-s3-devkitc1-n16r8"            # 16 MB QIO flash + 8 MB OPI PSRAM
    assert "/55.03.313/" in env["platform"]                      # pinned core 3.3.13 (TFLite Micro)
    assert env["board_build.partitions"] == "app3M_fat9M_16MB.csv"
    assert any(dep.startswith("bitbank2/JPEGDEC") for dep in _lines(env["lib_deps"]))
    assert not any("tensorflow" in dep.lower() for dep in _lines(env["lib_deps"]))   # core provides it
