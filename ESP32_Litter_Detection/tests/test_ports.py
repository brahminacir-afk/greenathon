"""COM port enumeration (mocked, no hardware)."""
from __future__ import annotations

from types import SimpleNamespace

import serial_client as sc


def fake_port(device, desc, vid=None, pid=None):
    return SimpleNamespace(device=device, description=desc, hwid=f"USB VID:PID={vid}:{pid}", vid=vid, pid=pid)


def test_esp32_adapters_are_listed_first(monkeypatch):
    ports = [fake_port("COM1", "Communications Port"), fake_port("COM7", "USB Serial Device", 0x303A, 0x1001),
             fake_port("COM4", "USB-SERIAL CH340", 0x1A86, 0x7523), fake_port("COM3", "Bluetooth link")]
    monkeypatch.setattr(sc.serial.tools.list_ports, "comports", lambda: ports)
    listed = sc.list_ports()
    assert [p.device for p in listed] == ["COM4", "COM7", "COM1", "COM3"]
    assert listed[0].likely_esp32 and "CH340" in listed[0].label
    assert "Espressif" in listed[1].label
    assert not listed[2].likely_esp32


def test_no_ports(monkeypatch):
    monkeypatch.setattr(sc.serial.tools.list_ports, "comports", lambda: [])
    assert sc.list_ports() == []


def test_open_failure_is_readable():
    session = sc.DeviceSession("COM_DOES_NOT_EXIST_99", 921600)
    try:
        session.open()
    except sc.DeviceError as exc:
        assert "COM_DOES_NOT_EXIST_99" in str(exc)
    else:
        raise AssertionError("expected DeviceError")
