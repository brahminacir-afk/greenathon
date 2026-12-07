"""JPG validation and conversion before sending to the ESP32."""
from __future__ import annotations

import io

from PIL import Image

import image_visualization as viz


def test_valid_baseline_jpeg(make_jpeg):
    chk = viz.check_jpeg(make_jpeg(w=320, h=200))
    assert chk.ok and not chk.needs_conversion
    assert (chk.width, chk.height, chk.jpeg_type, chk.mode) == (320, 200, "baseline", "RGB")
    data, note = viz.jpeg_bytes_for_device(chk, convert=True)
    assert data == chk.path.read_bytes() and note is None


def test_jpeg_extension_case_and_jpeg_suffix(make_jpeg):
    assert viz.check_jpeg(make_jpeg("A.JPEG")).ok
    assert viz.check_jpeg(make_jpeg("b.Jpg")).ok


def test_progressive_is_converted_to_baseline(make_jpeg):
    chk = viz.check_jpeg(make_jpeg(progressive=True))
    assert chk.ok and chk.progressive and chk.needs_conversion and chk.jpeg_type == "progressive"
    data, note = viz.jpeg_bytes_for_device(chk, convert=True)
    assert note and viz.read_sof(data)[0] == 0xC0
    try:
        viz.jpeg_bytes_for_device(chk, convert=False)
    except ValueError as exc:
        assert "Progressive" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cmyk_needs_conversion(make_jpeg):
    chk = viz.check_jpeg(make_jpeg(mode="CMYK"))
    assert chk.ok and chk.needs_conversion
    data, _ = viz.jpeg_bytes_for_device(chk, convert=True)
    assert Image.open(io.BytesIO(data)).mode == "RGB"


def test_grayscale_is_accepted(make_jpeg):
    chk = viz.check_jpeg(make_jpeg(mode="L"))
    assert chk.ok and not chk.needs_conversion and chk.mode == "L"


def test_rejects_non_jpeg_files(tmp_path, make_jpeg):
    png = tmp_path / "fake.jpg"
    Image.new("RGB", (10, 10)).save(png, "PNG")
    assert not viz.check_jpeg(png).ok
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    assert not viz.check_jpeg(txt).ok
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    assert not viz.check_jpeg(empty).ok
    src = make_jpeg("full.jpg")
    trunc = tmp_path / "trunc.jpg"
    trunc.write_bytes(src.read_bytes()[: len(src.read_bytes()) // 3])
    chk = viz.check_jpeg(trunc)
    assert not chk.ok and "corrupted" in chk.errors[0]


def test_size_limit(make_jpeg):
    path = make_jpeg(w=800, h=600, quality=100)
    assert not viz.check_jpeg(path, max_bytes=10_000).ok
    assert viz.check_jpeg(path, max_bytes=10_000_000).ok


def test_exif_orientation_warning(tmp_path):
    im = Image.new("RGB", (40, 20), (10, 200, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "rot.jpg"
    im.save(path, "JPEG", exif=exif)
    chk = viz.check_jpeg(path)
    assert chk.ok and chk.exif_orientation == 6
    assert any("EXIF" in w for w in chk.warnings)
    assert viz.load_image(path).size == (40, 20)    # not rotated, like training


def test_read_sof_matches_pillow(make_jpeg):
    for kw in ({}, {"progressive": True}, {"mode": "L"}, {"w": 1, "h": 1}, {"w": 3000, "h": 17}):
        path = make_jpeg(**kw)
        sof, w, h, comps = viz.read_sof(path.read_bytes())
        im = Image.open(path)
        assert (w, h) == im.size
        assert comps == (1 if im.mode == "L" else 3)
        assert sof == (0xC2 if kw.get("progressive") else 0xC0)
