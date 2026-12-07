# v3: Coastal litter segmentation on an ESP32-S3

**GREENATHON 1.0 · Coastal-FoundationSeg challenge**

A 7-material litter segmentation model that runs entirely on an ESP32-S3 microcontroller: drone JPEG in, material masks out, with no cloud and no GPU.

## Model

| Item | Value |
|---|---|
| Backbone | MobileNetV2 α 0.35 (ImageNet weights), cut at stride 8 |
| Head | 1×1 convolution, FOMO-style grid |
| Input | 160×160 (resized on the board from 640×640 drone JPEGs) |
| Output | 20×20 grid × 8 classes: background + Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood |
| Size | 20,952 parameters · 16.4 M MACs · **64 KB** full-INT8 TFLite |
| Files | `output_esp32_v3_7cls/model_int8.tflite`, `model.keras` |

Masks and instances are the connected cells of the grid. Each region's material is the class with the largest summed probability over its cells.

## Training

- Dataset: Roboflow TUN-MED-MAR-UAV-LITTER, polygon labels. Train 7,624 / valid 475 / test 1,440 images.
- Class-balanced repeat-factor sampling, horizontal/vertical flips and 90° rotations.
- 18 epochs, seed 0 (reproducible, see `REPRODUCIBILITY.md`).

## Accuracy (test set, INT8 model)

| Metric | Value |
|---|---|
| Object precision / recall / F1 (threshold 0.80) | **0.846 / 0.677 / 0.752** |
| mIoU (litter vs background) | **0.730** |
| Mask mAP50-95 / mAP50 (7 classes) | 0.084 / 0.220 |

Per-class AP50: Metal 0.55 · Glass 0.44 · Plastic 0.25 · Cardboard 0.15 · Fabrics 0.07 · Wood 0.05 · Other 0.04.

When the model reports litter, it is right 85 % of the time and it finds about two thirds of the objects. Shiny, high-contrast materials (Metal, Glass) are recognised best; soft or sand-coloured materials (Fabrics, Wood, Other) are the hard cases.

## On the board (ESP32-S3-DevKitC-1 N16R8, 240 MHz, 8 MB PSRAM)

| Metric | Value |
|---|---|
| Latency per frame | p50 **725 ms** · p95 750 ms |
| Breakdown | JPEG decode + resize 288 ms · inference 385 ms |
| Throughput | **1.38 FPS** |
| Memory | 425 KB tensor arena in PSRAM |
| Temperature | 28.8 → 29.8 °C over 200 images, no throttling |

## Demo system

- **OLED on the board:** READY → RECEIVING → DETECTING → `LITTER! <material>` or `NO LITTER`.
- **PC app**, one colour per material: Plastic blue, Metal orange, Glass green, Cardboard light brown, Fabrics pink, Wood dark brown, Other yellow.
- **UAV simulation:** a browser simulation of a drone flying a lawn-mower survey over a beach, analysing a frame every 0.7 s with the measured per-class behaviour.

## Pitch in three lines

1. **64 KB model, 725 ms per frame, on a low-cost microcontroller**, so it can be mounted on a drone or a fixed coastal camera with no connectivity.
2. **85 % precision on litter detection** and a material label for every region, which tells clean-up and recycling teams what is on the beach and where.
3. **Fully reproducible:** public dataset, fixed seed, benchmarks and predictions in `benchmarks/` (`deck_data.json`, `deck_v3_extra.json`, `seg_v3_7class.json`, `device_v3.json`, `Team_predictions.json`).
