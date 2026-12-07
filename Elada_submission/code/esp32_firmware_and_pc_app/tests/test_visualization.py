"""Annotation of ESP32 results and saving."""
from __future__ import annotations

import numpy as np
from PIL import Image

import image_visualization as viz
import protocol as P


def result_for(w: int, h: int) -> P.DetectionResult:
    r = P.DetectionResult(w, h, w, h, 0, 0, 96, 12, 8, 0.5, 1, 1, 4800, 1, 1 / 256, -128, 0.95, 2)
    # cells (3,4) and (4,4) of a 12x12 grid
    for gx in (3, 4):
        x0, x1 = gx * 8 * w // 96, (gx + 1) * 8 * w // 96
        y0, y1 = 4 * 8 * h // 96, 5 * 8 * h // 96
        r.cells.append(P.Cell(gx, 4, 115, -116, 0.95, 0.05, x0, y0, x1, y1, (x0 + x1) // 2, (y0 + y1) // 2))
    r.regions.append(P.Region(3, 4, 4, 4, 2, 0.95, 0.95, (r.cells[0].x0 + r.cells[1].x1) / 2,
                              (r.cells[0].y0 + r.cells[0].y1) / 2, r.cells[0].x0, r.cells[0].y0,
                              r.cells[1].x1, r.cells[0].y1))
    r.grid_q = [-128] * 144
    r.grid_q[4 * 12 + 3] = r.grid_q[4 * 12 + 4] = 115
    return r


def test_annotation_keeps_size_and_marks_cells():
    img = Image.new("RGB", (960, 480), (0, 60, 120))
    res = result_for(960, 480)
    out = viz.annotate(img, res, show_labels=False, legend=False)
    assert out.size == img.size and out.mode == "RGB"
    a = np.asarray(out).astype(int)
    c = res.cells[0]
    inner = a[(c.y0 + c.y1) // 2, (c.x0 + c.x1) // 2]
    assert inner[0] > 60, "cell interior should be tinted red"
    assert tuple(a[5, 5]) == (0, 60, 120), "far away pixels unchanged"
    edge = a[c.y0 + 1, (c.x0 + c.x1) // 2]
    assert edge[0] > 200 and edge[1] < 80, "red cell outline"


def test_annotation_options_and_legend():
    img = Image.new("RGB", (300, 300), (0, 60, 120))
    res = result_for(300, 300)
    plain = np.asarray(viz.annotate(img, res, show_cells=False, show_regions=False, show_labels=False, legend=False))
    assert (plain == np.asarray(img)).all()
    with_legend = np.asarray(viz.annotate(img, res, show_cells=False, show_regions=False, show_labels=False))
    assert with_legend.shape[1] == 300 and with_legend.shape[0] > 300       # legend band below the image
    assert (with_legend[:300] == np.asarray(img)).all()                     # image itself untouched
    assert (with_legend[300:] != 24).any()                                  # legend text drawn
    heat = viz.annotate(img, res, show_cells=False, show_regions=False, show_labels=False, legend=False,
                        show_heatmap=True, show_grid=True)
    assert heat.size == img.size


def test_annotation_handles_no_detection():
    img = Image.new("RGB", (200, 100))
    res = result_for(200, 100)
    res.cells, res.regions = [], []
    assert viz.annotate(img, res, legend=False).size == (200, 100)
    assert viz.annotate(img, res).size[0] == 200


def test_labels_stay_inside_the_image():
    img = Image.new("RGB", (120, 90), (0, 60, 120))
    res = result_for(120, 90)
    out = viz.annotate(img, res, legend=False)
    assert out.size == (120, 90)


def test_save_png_and_jpg(tmp_path):
    img = Image.new("RGB", (50, 40), (1, 2, 3))
    for name, fmt in (("a.png", "PNG"), ("b.jpg", "JPEG"), ("c.jpeg", "JPEG")):
        saved = viz.save_image(img, tmp_path / name)
        assert Image.open(saved).format == fmt
    assert viz.save_image(img, tmp_path / "noext").suffix == ".png"
