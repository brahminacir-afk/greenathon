"""GUI smoke tests (Qt offscreen). The full flow uses the PC build of the firmware over a pty;
no physical ESP32 is involved."""
from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

import gui  # noqa: E402
from test_visualization import result_for  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_until(app, cond, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def window(app, monkeypatch, tmp_path):
    monkeypatch.setattr(gui.QSettings, "value", lambda self, key, default=None: default)
    monkeypatch.setattr(gui.QSettings, "setValue", lambda self, key, value: None)
    w = gui.MainWindow()
    w._quiet_errors = True
    yield w
    w.close()


def test_window_builds_with_required_controls(window):
    assert window.windowTitle() == "ESP32 AI Litter Detection"
    for name in ("port_combo", "refresh_btn", "connect_btn", "status_dot", "baud_combo", "select_btn",
                 "original_view", "detect_btn", "progress", "stage_label", "cells_table", "annotated_view",
                 "save_btn", "clear_btn", "log_view"):
        assert hasattr(window, name), name
    assert window.baud_combo.currentData() == 921600
    assert not window.detect_btn.isEnabled()          # not connected, no image


def test_load_image_display_result_and_save(window, make_jpeg, tmp_path):
    path = make_jpeg(w=480, h=360)
    assert window.load_image(str(path))
    assert window.original is not None and "480×360" in window.file_label.text()
    res = result_for(480, 360)
    res.total_ms = 12
    window._detect_started = time.monotonic()
    window.on_result(res)
    assert window.cells_table.rowCount() == 2 and window.regions_table.rowCount() == 1
    assert window.annotated is not None and window.annotated.size[0] == 480 and window.annotated.size[1] > 360
    window.show_heatmap.setChecked(True)                       # redraw without new inference
    out = gui.viz.save_image(window.annotated, tmp_path / "out.png")
    assert out.exists()
    window.clear_reset()
    assert window.original is None and window.cells_table.rowCount() == 0


def test_rejects_bad_file(window, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    assert not window.load_image(str(bad))
    assert "Error" in window.stage_label.text()


def test_full_flow_with_host_firmware(window, app, host_device, make_jpeg):
    dev = host_device()
    window.port_combo.addItem(dev.port, dev.port)
    window.port_combo.setCurrentIndex(window.port_combo.count() - 1)
    window.toggle_connection()
    assert wait_until(app, lambda: window.connected), window.log_view.toPlainText()
    assert "HOST STUB" in window.device_label.text()
    assert window.load_image(str(make_jpeg(w=640, h=480, seed=2)))
    assert window.detect_btn.isEnabled()
    window.detect()
    assert wait_until(app, lambda: window.result is not None and not window.busy), window.log_view.toPlainText()
    assert window.progress.value() == 100
    assert window.summary_labels["Inference (ESP32)"].text().endswith("ms</b>")
    assert window.result.preview is not None
    # disconnection while idle is detected
    dev.proc.kill()
    assert wait_until(app, lambda: not window.connected, timeout=10), window.log_view.toPlainText()
