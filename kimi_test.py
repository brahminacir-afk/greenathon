"""Fast train/export a tiny full-int8 FOMO-style litter detector for ESP32-S3.

Optimized for:
- NVIDIA GTX 1650 Ti
- quick training
- visible benchmark output
- ESP32-S3 deployment export

Expected dataset:
  dataset/
    train/images/
    train/labels/
    valid/images/
    valid/labels/

Example:
  python train_esp32_litter_gpu_fast.py --dataset /path/to/dataset --out output_esp32 --size 96 --epochs 30
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


def images(root: Path, splits: tuple[str, ...]) -> list[Path]:
    for split in splits:
        folder = root / split / "images"
        if folder.is_dir():
            return sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return []


def yolo_label(image: Path) -> Path:
    return Path(str(image).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")


def target(image: Path, grid: int) -> np.ndarray:
    result = np.zeros((grid, grid, 2), dtype=np.float32)
    result[..., 0] = 1.0

    label = yolo_label(image)
    if not label.exists():
        return result

    for line in label.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            x, y = float(fields[1]), float(fields[2])
        except ValueError:
            continue

        gx = min(grid - 1, max(0, int(x * grid)))
        gy = min(grid - 1, max(0, int(y * grid)))
        result[gy, gx] = (0.0, 1.0)

    return result


def load_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as photo:
        return np.asarray(photo.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)


def make_dataset(files: list[Path], size: int, training: bool) -> tf.data.Dataset:
    grid = size // 8

    def generator():
        items = files.copy()
        if training:
            random.shuffle(items)
        for path in items:
            x = load_image(path, size)
            if training:
                x = np.clip(x * random.uniform(0.90, 1.10), 0, 255)
            yield x, target(path, grid)

    sig = (
        tf.TensorSpec((size, size, 3), tf.float32),
        tf.TensorSpec((grid, grid, 2), tf.float32),
    )
    ds = tf.data.Dataset.from_generator(generator, output_signature=sig)
    ds = ds.batch(64 if training else 128)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def make_model(size: int) -> tf.keras.Model:
    inp = tf.keras.Input((size, size, 3), name="image")
    x = tf.keras.layers.Rescaling(1 / 255.0)(inp)

    x = tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(16, 1, activation="relu")(x)

    x = tf.keras.layers.DepthwiseConv2D(3, strides=2, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(24, 1, activation="relu")(x)

    x = tf.keras.layers.DepthwiseConv2D(3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(32, 1, activation="relu")(x)

    x = tf.keras.layers.Conv2D(2, 1)(x)  # logits
    return tf.keras.Model(inp, x, name="tiny_litter_fomo")


def weighted_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    cross_entropy = tf.keras.losses.categorical_crossentropy(y_true, y_pred, from_logits=True)
    weight = 1.0 + 11.0 * y_true[..., 1]
    return tf.reduce_mean(cross_entropy * weight)


def foreground_metrics(y_true: tf.Tensor, y_pred: tf.Tensor) -> dict[str, tf.Tensor]:
    y_pred = tf.nn.softmax(y_pred, axis=-1)

    y_true_fg = y_true[..., 1] > 0.5
    y_pred_fg = y_pred[..., 1] > 0.5

    tp = tf.reduce_sum(tf.cast(y_true_fg & y_pred_fg, tf.float32))
    fp = tf.reduce_sum(tf.cast(~y_true_fg & y_pred_fg, tf.float32))
    fn = tf.reduce_sum(tf.cast(y_true_fg & ~y_pred_fg, tf.float32))

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fg_iou": iou,
    }


def precision_metric(y_true, y_pred):
    return foreground_metrics(y_true, y_pred)["precision"]


def recall_metric(y_true, y_pred):
    return foreground_metrics(y_true, y_pred)["recall"]


def f1_metric(y_true, y_pred):
    return foreground_metrics(y_true, y_pred)["f1"]


def fg_iou_metric(y_true, y_pred):
    return foreground_metrics(y_true, y_pred)["fg_iou"]


def save_firmware(model_bytes: bytes, directory: Path, size: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)

    items = [f"0x{b:02x}" for b in model_bytes]
    wrapped = "\n".join(", ".join(items[i:i + 16]) + "," for i in range(0, len(items), 16))

    (directory / "model_data.h").write_text(
        "#pragma once\n"
        "extern const unsigned char g_model[];\n"
        "extern const unsigned int g_model_len;\n",
        encoding="utf-8",
    )

    (directory / "model_data.cpp").write_text(
        '#include "model_data.h"\n'
        f"alignas(16) const unsigned char g_model[] = {{\n{wrapped}\n}};\n"
        f"const unsigned int g_model_len = {len(model_bytes)};\n",
        encoding="utf-8",
    )

    (directory / "model_config.h").write_text(
        "#pragma once\n"
        f"#define MODEL_INPUT_SIZE {size}\n"
        f"#define MODEL_GRID {size // 8}\n"
        "#define MODEL_CELL 8\n"
        "#define MODEL_NUM_CLASSES 2\n"
        "#define MODEL_THRESHOLD 0.50f\n"
        "#define MODEL_ARENA_SIZE (512 * 1024)\n"
        "#define MODEL_NUM_OPS 8\n"
        "#define MODEL_REGISTER_OPS(r) do { "
        "r.AddConv2D(); "
        "r.AddDepthwiseConv2D(); "
        "r.AddSoftmax(); "
        "r.AddMul(); "
        "r.AddQuantize(); "
        "r.AddDequantize(); "
        "r.AddReshape(); "
        "r.AddAdd(); "
        "} while (0)\n"
        'static const char* const MODEL_CLASS_NAMES[2] = {"background", "litter"};\n',
        encoding="utf-8",
    )


def benchmark_model(model: tf.keras.Model, size: int, device: str, batches: int = 50) -> None:
    dummy = tf.random.uniform((1, size, size, 3), 0, 255, dtype=tf.float32)

    # warmup
    for _ in range(10):
        _ = model(dummy, training=False)

    start = time.time()
    for _ in range(batches):
        _ = model(dummy, training=False)
    elapsed = time.time() - start

    ips = batches / elapsed
    ms_per_img = (elapsed / batches) * 1000.0

    print("\n===== BENCHMARK =====")
    print(f"Device: {device}")
    print(f"Input size: {size}x{size}")
    print(f"Images benchmarked: {batches}")
    print(f"Throughput: {ips:.2f} img/s")
    print(f"Latency: {ms_per_img:.2f} ms/image")
    print("=====================\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--out", default="output_esp32", type=Path)
    ap.add_argument("--size", choices=(96, 128), default=96, type=int)
    ap.add_argument("--epochs", default=30, type=int)
    args = ap.parse_args()

    root = args.dataset.resolve()
    train = images(root, ("train",))
    valid = images(root, ("valid", "val"))

    if not train or not valid:
        ap.error("Expected YOLO folders train/images and valid/images.")

    gpus = tf.config.list_physical_devices("GPU")
    print("GPU:", gpus or "not found - CPU training")

    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

        # Faster on GTX 1650 Ti
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    model = make_model(args.size)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=weighted_loss,
        metrics=[precision_metric, recall_metric, f1_metric, fg_iou_metric],
    )

    print(f"Training: {len(train)} images; validation: {len(valid)} images")

    start_train = time.time()
    model.fit(
        make_dataset(train, args.size, True),
        validation_data=make_dataset(valid, args.size, False),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
        ],
    )
    train_time = time.time() - start_train
    print(f"\nTotal training time: {train_time:.2f} s")

    device = "GPU" if gpus else "CPU"
    benchmark_model(model, args.size, device)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "model.keras")

    def representative():
        for x, _ in make_dataset(train[:min(200, len(train))], args.size, False):
            for image in x:
                yield [image[None]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    model_bytes = converter.convert()

    (args.out / "model_int8.tflite").write_bytes(model_bytes)
    save_firmware(model_bytes, args.out / "firmware", args.size)

    print(f"Exported {len(model_bytes) / 1024:.1f} KiB to {args.out.resolve()}")
    print("Firmware files written to:", (args.out / "firmware").resolve())


if __name__ == "__main__":
    main()