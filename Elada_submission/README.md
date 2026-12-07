# Elada - GREENATHON 1.0 Coastal-FoundationSeg submission

- `Elada_predictions.json` - COCO results on the test set (RLE masks, categories 1-7: Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood). Each entry also has `file_name`; image/category tables in `Elada_predictions_index.json`.
- `model/` - `elada_v3_fomo_7cls.onnx` (verified vs Keras, max diff 2.5e-6), `.keras`, `_int8.tflite` (runs on the ESP32-S3). No `.pt`: the model is TensorFlow, not PyTorch.
- `code/` - training/evaluation scripts and the ESP32-S3 firmware + PC app (PlatformIO).
- `parameters_versions/` - REPRODUCIBILITY.md, package versions, training parameters, model_config.h.
- `results/` - test metrics (segmentation + object), seed results (seed 0 only), ESP32 measurements (200 images), jury metrics, precision-latency-energy curve, figures.
- `report/` - Elada_report.pdf and the presentation.

Not included / to complete: seeds 1-4 (only seed 0 trained), energy (USB wattmeter reading during the jury slot), AI-agent workflow diagram (P6 not done), P2/P3 foundation-model work.
