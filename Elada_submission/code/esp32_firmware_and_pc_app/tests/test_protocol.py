"""Serial protocol encoding/decoding (PC side) and result parsing."""
from __future__ import annotations

import random
import struct
import zlib

import pytest

import protocol as P


def test_crc_matches_zlib_and_standard_check_value():
    assert P.crc32(b"123456789") == 0xCBF43926 == zlib.crc32(b"123456789")


def test_frame_roundtrip_byte_by_byte_with_noise():
    frames = [P.encode_frame(P.MSG_DATA, 7, P.encode_data(4096, b"\x00\xA5\x5A" * 100)),
              P.encode_frame(P.MSG_HELLO, 8), P.encode_frame(P.MSG_END, 9, P.encode_end(1234))]
    stream = b"boot: rst:0x1\r\n" + frames[0] + b"\xA5\xA5garbage" + frames[1] + frames[2] + b"\xA5"
    parser = P.FrameParser()
    out = []
    for b in stream:
        out.extend(parser.feed(bytes([b])))
    assert [(f.type, f.seq) for f in out] == [(P.MSG_DATA, 7), (P.MSG_HELLO, 8), (P.MSG_END, 9)]
    assert out[0].payload[4:] == b"\x00\xA5\x5A" * 100
    assert "boot: rst:0x1" in parser.take_junk_text()


def test_corrupted_frame_is_dropped_and_parser_resyncs():
    good = P.encode_frame(P.MSG_ACK, 3, P.encode_ack(100))
    bad = bytearray(P.encode_frame(P.MSG_ACK, 2, P.encode_ack(50)))
    bad[9] ^= 0xFF
    parser = P.FrameParser()
    out = list(parser.feed(bytes(bad) + good))
    assert len(out) == 1 and out[0].seq == 3
    assert parser.crc_errors >= 1


def test_oversized_length_is_rejected():
    parser = P.FrameParser(max_payload=100)
    big = P.encode_frame(P.MSG_DATA, 1, b"x" * 200)
    small = P.encode_frame(P.MSG_HELLO, 2)
    assert [f.seq for f in parser.feed(big + small)] == [2]


def test_random_noise_produces_no_frame():
    rng = random.Random(1)
    parser = P.FrameParser()
    noise = bytes(rng.randrange(256) for _ in range(100_000))
    assert list(parser.feed(noise)) == []


def test_start_payload_layout():
    payload = P.encode_start(1234, 0xDEADBEEF, 0.6, preview=True)
    assert len(payload) == 16
    size, crc, thr, flags = P.decode_start(payload)
    assert (size, crc, flags) == (1234, 0xDEADBEEF, P.START_FLAG_PREVIEW)
    assert thr == pytest.approx(0.6)


def sample_info() -> P.DeviceInfo:
    return P.DeviceInfo(1, "1.0.0", True, 96, 3, 12, 8, 2, 1.0, -128, 1 / 256, -128, 0.5, 4 << 20, 4096,
                        524288, 61000, 8 << 20, 7 << 20, 250000, "OK (TFLite Micro)")


def test_ready_roundtrip():
    info = sample_info()
    assert P.decode_ready(P.encode_ready(info)) == info


def sample_result(cells=2) -> P.DetectionResult:
    r = P.DetectionResult(640, 480, 640, 480, 0, 0, 96, 12, 8, 0.5, 1000, 50, 4800, 30, 1 / 256, -128, 0.875, cells)
    for i in range(cells):
        r.cells.append(P.Cell(i, i, 100, -101, 0.890625, 0.109375, 0, 0, 53, 40, 26, 20))  # float32-exact
    r.regions.append(P.Region(0, 0, cells - 1, cells - 1, cells, 0.890625, 0.875, 26.5, 20.0, 0, 0, 106, 80))
    r.grid_q = [(-128 + k) % 256 - 128 for k in range(144)]
    return r


def test_result_roundtrip():
    r = sample_result()
    back = P.decode_result(P.encode_result(r))
    assert back.cells == r.cells and back.regions == r.regions and back.grid_q == r.grid_q
    assert back.inference_ms == pytest.approx(4.8)
    assert back.litter_probability_grid()[0][0] == pytest.approx((r.grid_q[0] + 128) / 256)


def test_result_truncated_or_extra_bytes_rejected():
    payload = P.encode_result(sample_result())
    with pytest.raises(P.ProtocolError):
        P.decode_result(payload[:-1])
    with pytest.raises(P.ProtocolError):
        P.decode_result(payload + b"\x00")
    with pytest.raises(P.ProtocolError):
        P.decode_result(b"\x02" + payload[1:])     # unknown version


def test_error_and_preview_decoding():
    assert P.decode_error(P.encode_error(3, "too big")) == (3, "too big")
    pv = struct.pack("<HHB", 2, 2, 3) + bytes(range(12))
    assert P.decode_preview(pv).rgb == bytes(range(12))
    with pytest.raises(P.ProtocolError):
        P.decode_preview(pv[:-1])
