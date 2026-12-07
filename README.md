# Coastal litter segmentation on an ESP32-S3

Team **Elada** (Med Oussema Chihi, Nacir Brahmi) · GREENATHON 1.0 · Challenge Coastal-FoundationSeg · ENSIT Tunis, December 2026

A 64 KB INT8 model that finds litter in 640×640 drone images and names its material
(Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood), running entirely on an ESP32-S3 microcontroller.
A PC app sends the image over USB and shows the result; an SH1106 OLED on the board shows the status.

## Results (1,440 never-seen test images, INT8)

| Metric | Value |
|---|---|
| mIoU | 0.730 |
| Mask mAP50 / mAP50-95 (7 classes) | 0.220 / 0.084 |
| Object precision / recall / F1 | 0.846 / 0.677 / 0.752 |
| Latency p50 / p95 on the ESP32-S3 | 725 ms / 750 ms (1.38 FPS) |
| Model | 20,952 parameters · 16.4 M MACs · 64 KB INT8 |
| INT8 vs FP32 mask mAP50-95 | 0.1149 vs 0.1139 (no loss) |

Full numbers: [`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md) and the JSON files in `benchmarks/`.

## Repository layout

| Folder | Content |
|---|---|
| `standalone/` | Training (`train_fomo_v2.py`), evaluation (`seg_eval.py`, `benchmark_models.py`), report (`make_report.py`) |
| `ESP32_Litter_Detection/` | PlatformIO firmware (TFLite Micro + ESP-NN, JPEG decoder, OLED), PC app (PySide6), tools and tests |
| `output_esp32_v3_7cls/` | Final model: `model_int8.tflite`, `model.keras`, firmware model files, training report |
| `output_esp32_v2/`, `output_esp32/` | Earlier models (v2 binary, v1 baseline) |
| `benchmarks/` | Metrics, charts, presentations, reproducibility notes |
| `Elada_submission/` | Challenge deliverables (predictions JSON, ONNX/TFLite/Keras model, report PDF) |
| `*.ipynb` | Exploration notebooks (Colab/Kaggle) |

## Model

MobileNetV2 (α 0.35, ImageNet weights) cut at stride 8 + 1×1 head → 20×20 grid × 8 classes (FOMO style).
Polygon labels are rasterised to grid cells; training uses class-balanced repeat-factor sampling,
flips, 90° rotations and colour jitter; export is full INT8 TFLite.

## Reproduce

Dataset: TUN-MED-MAR-UAV-LITTER (Roboflow, YOLO segmentation format), unpacked into `dataset/` with
`train/`, `valid/`, `test/` sub-folders (not included in this repository).

```bash
pip install tensorflow pillow scipy pycocotools matplotlib
python standalone/train_fomo_v2.py --dataset dataset --size 160 --epochs 18 --classes 7 --balance rfs --seed 0 --out output_esp32_v3_7cls
python standalone/seg_eval.py --dataset dataset --model output_esp32_v3_7cls/model_int8.tflite --keras output_esp32_v3_7cls/model.keras --name v3_7class --out benchmarks/seg_v3_7class.json
```

Firmware (from `ESP32_Litter_Detection/`, PlatformIO Core 6.2+):

```bash
pio run -e esp32s3-com -t upload --upload-port COM3
python pc_app/main.py
```

Versions and seeds: [`benchmarks/REPRODUCIBILITY.md`](benchmarks/REPRODUCIBILITY.md).
