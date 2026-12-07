"""Model checks: real tensor metadata, firmware integration, TFLite Micro compatibility.

These tests read models/model_int8.tflite; they never modify it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from conftest import FW, FW_INC, FW_SRC, ROOT

MODEL = ROOT / "models" / "model_int8.tflite"
EXPECTED_SHA256 = "dc286af5d81d932a4d9f54661cf7bd359643c5f47aec82f1cec0358a9a59a375"


def test_model_file_is_the_original():
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == EXPECTED_SHA256


@pytest.fixture(scope="module")
def report():
    pytest.importorskip("tensorflow")
    import inspect_model
    rep = inspect_model.inspect(MODEL)
    rep["problems"] = inspect_model.check(rep, FW_INC / "model_config.h")
    return rep


def test_input_output_shapes_and_dtypes(report):
    inp, out = report["inputs"][0], report["outputs"][0]
    assert inp["shape"] == [1, 96, 96, 3] and inp["dtype"] == "INT8"
    assert out["shape"] == [1, 12, 12, 2] and out["dtype"] == "INT8"


def test_quantization_parameters(report):
    inp, out = report["inputs"][0], report["outputs"][0]
    # INT8 input holds raw pixels 0..255: Rescaling(1/255) was folded into the first conv.
    assert inp["scale"] == pytest.approx(1.0) and inp["zero_point"] == -128
    assert out["scale"] == pytest.approx(1 / 256) and out["zero_point"] == -128


def test_operators_are_registered_by_firmware(report):
    assert report["unique_ops"] == ["CONV_2D", "DEPTHWISE_CONV_2D", "SOFTMAX"]
    assert report["problems"] == []
    assert {"AddConv2D", "AddDepthwiseConv2D", "AddSoftmax"} <= set(report["firmware_registered_ops"])


def test_no_float_tensors(report):
    assert all(t["dtype"] != "FLOAT32" for t in report["tensors"])


def test_model_data_cpp_matches_tflite_byte_for_byte():
    import verify_model_data
    assert verify_model_data.verify(MODEL, FW_SRC / "model_data.cpp") == []


def test_verify_model_data_detects_and_fixes_a_mismatch(tmp_path):
    import verify_model_data
    # same layout as firmware/: src/model_data.cpp + include/model_data.h
    (tmp_path / "src").mkdir()
    cpp = tmp_path / "src" / "model_data.cpp"
    cpp.write_text(
        (FW_SRC / "model_data.cpp").read_text().replace("0x1c, 0x00, 0x00, 0x00, 0x54", "0x1d, 0x00, 0x00, 0x00, 0x54", 1))
    assert verify_model_data.verify(MODEL, cpp)
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "verify_model_data.py"), "--firmware-dir", str(tmp_path),
                        "--fix"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert verify_model_data.verify(MODEL, cpp) == []
    assert (tmp_path / "include" / "model_data.h").read_text() == (FW_INC / "model_data.h").read_text()
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == EXPECTED_SHA256   # original untouched


def test_model_runs_in_tflite_micro_and_matches_tflite():
    """The same .tflite under the TFLite Micro reference kernels (what the ESP32 runs, without
    ESP-NN) gives the same INT8 output as TensorFlow Lite."""
    runtime = pytest.importorskip("tflite_micro.python.tflite_micro.runtime")
    tf = pytest.importorskip("tensorflow")
    from conftest import make_scene
    data = MODEL.read_bytes()
    micro = runtime.Interpreter.from_bytes(data, arena_size=160 * 1024)
    # TFLite *reference* kernels (the default XNNPACK delegate rounds INT8 differently)
    lite = tf.lite.Interpreter(model_content=data,
                               experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    lite.allocate_tensors()
    li, lo = lite.get_input_details()[0], lite.get_output_details()[0]
    worst = 0
    for seed in range(5):
        img = make_scene(96, 96, seed)
        q = (img.astype(np.int16) - 128).astype(np.int8)[None]
        micro.set_input(q, 0)
        micro.invoke()
        lite.set_tensor(li["index"], q)
        lite.invoke()
        worst = max(worst, int(np.abs(micro.get_output(0).astype(int) - lite.get_tensor(lo["index"]).astype(int)).max()))
    assert worst <= 1


def test_minimal_tensor_arena_fits_default():
    runtime = pytest.importorskip("tflite_micro.python.tflite_micro.runtime")
    data = MODEL.read_bytes()
    x = np.zeros((1, 96, 96, 3), np.int8)

    def works(n: int) -> bool:
        try:
            it = runtime.Interpreter.from_bytes(data, arena_size=n)
            it.set_input(x, 0)
            it.invoke()
            return True
        except Exception:  # noqa: BLE001
            return False

    assert works(160 * 1024)
    lo, hi = 8 * 1024, 160 * 1024
    while hi - lo > 1024:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if works(mid) else (mid, hi)
    print(json.dumps({"min_arena_bytes_x86_reference": hi}))
    assert hi < 100 * 1024
