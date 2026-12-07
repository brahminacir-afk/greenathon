"""Inspect a TFLite model: tensors, quantization, operators, and firmware op registration.

Reads the FlatBuffer directly (no inference), so the report reflects the real file.

Usage (from the project root):
    python tools/inspect_model.py
    python tools/inspect_model.py --model models/model_int8.tflite --config firmware/include/model_config.h --json models/model_report.json

Exit code 0 = model matches what the firmware expects, 1 = problem found.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# TFLite builtin operator -> MicroMutableOpResolver method name.
RESOLVER_METHODS = {
    "CONV_2D": "AddConv2D",
    "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
    "SOFTMAX": "AddSoftmax",
    "MUL": "AddMul",
    "ADD": "AddAdd",
    "QUANTIZE": "AddQuantize",
    "DEQUANTIZE": "AddDequantize",
    "RESHAPE": "AddReshape",
    "AVERAGE_POOL_2D": "AddAveragePool2D",
    "MAX_POOL_2D": "AddMaxPool2D",
    "FULLY_CONNECTED": "AddFullyConnected",
    "PAD": "AddPad",
    "CONCATENATION": "AddConcatenation",
    "LOGISTIC": "AddLogistic",
    "RELU": "AddRelu",
    "RELU6": "AddRelu6",
    "MEAN": "AddMean",
    "HARD_SWISH": "AddHardSwish",
}

# Builtin INT8 kernels provided by TFLite Micro (and accelerated by ESP-NN where noted).
# Source: tflite-micro kernels + esp-nn README (conv, depthwise conv, softmax, add, mul, pooling, FC).
TFLM_INT8_SUPPORTED = set(RESOLVER_METHODS)
ESP_NN_ACCELERATED = {"CONV_2D", "DEPTHWISE_CONV_2D", "SOFTMAX", "ADD", "MUL",
                      "AVERAGE_POOL_2D", "MAX_POOL_2D", "FULLY_CONNECTED", "RELU", "RELU6"}


def load_schema():
    """Return the generated FlatBuffer schema module (TensorFlow or the 'tflite' package)."""
    try:
        from tensorflow.lite.python import schema_py_generated as schema  # type: ignore
        return schema, "tensorflow"
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    try:
        import tflite as schema  # type: ignore  # pip install tflite
        return schema, "tflite"
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("Install tensorflow or the 'tflite' package to inspect the model "
                         f"(pip install tflite). Details: {exc}")


def _enum_names(enum_cls) -> dict[int, str]:
    return {v: k for k, v in vars(enum_cls).items() if not k.startswith("_") and isinstance(v, int)}


def inspect(model_path: Path) -> dict:
    schema, source = load_schema()
    data = model_path.read_bytes()
    if data[4:8] != b"TFL3":
        raise SystemExit(f"{model_path} is not a TFLite FlatBuffer (missing TFL3 identifier)")
    Model = getattr(schema, "Model")
    model = Model.GetRootAsModel(data, 0) if hasattr(Model, "GetRootAsModel") else Model.GetRootAs(data, 0)
    op_names = _enum_names(schema.BuiltinOperator)
    type_names = _enum_names(schema.TensorType)

    def tensor_info(subgraph, index: int) -> dict:
        t = subgraph.Tensors(index)
        q = t.Quantization()
        scales = [float(q.Scale(i)) for i in range(q.ScaleLength())] if q else []
        zps = [int(q.ZeroPoint(i)) for i in range(q.ZeroPointLength())] if q else []
        name = t.Name().decode() if t.Name() else ""
        return {
            "index": index,
            "name": name,
            "shape": [int(t.Shape(i)) for i in range(t.ShapeLength())],
            "dtype": type_names.get(t.Type(), str(t.Type())),
            "scale": scales[0] if len(scales) == 1 else scales,
            "zero_point": zps[0] if len(zps) == 1 else zps,
            "per_channel": len(scales) > 1,
        }

    sg = model.Subgraphs(0)
    codes = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        code = max(int(oc.BuiltinCode()), int(oc.DeprecatedBuiltinCode()))
        codes.append({"name": op_names.get(code, f"UNKNOWN_{code}"), "version": int(oc.Version())})

    operators = []
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        code = codes[op.OpcodeIndex()]
        operators.append({
            "index": i,
            "op": code["name"],
            "version": code["version"],
            "inputs": [int(op.Inputs(j)) for j in range(op.InputsLength())],
            "outputs": [int(op.Outputs(j)) for j in range(op.OutputsLength())],
        })

    tensors = [tensor_info(sg, i) for i in range(sg.TensorsLength())]
    inputs = [tensor_info(sg, int(sg.Inputs(i))) for i in range(sg.InputsLength())]
    outputs = [tensor_info(sg, int(sg.Outputs(i))) for i in range(sg.OutputsLength())]
    unique_ops = sorted({c["name"] for c in codes})
    try:
        shown = str(model_path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        shown = str(model_path)
    return {
        "model": shown,
        "size_bytes": len(data),
        "schema_source": source,
        "schema_version": int(model.Version()),
        "subgraphs": int(model.SubgraphsLength()),
        "inputs": inputs,
        "outputs": outputs,
        "operator_codes": codes,
        "operators": operators,
        "unique_ops": unique_ops,
        "tensors": tensors,
    }


def parse_registered_ops(config_path: Path) -> tuple[list[str], int | None]:
    text = config_path.read_text(encoding="utf-8")
    macro = re.search(r"#define\s+MODEL_REGISTER_OPS\(r\)(.*)", text)
    methods = re.findall(r"\.(Add\w+)\(", macro.group(1)) if macro else []
    n = re.search(r"#define\s+MODEL_NUM_OPS\s+(\d+)", text)
    return methods, int(n.group(1)) if n else None


def check(report: dict, config_path: Path | None) -> list[str]:
    problems: list[str] = []
    if report["subgraphs"] != 1:
        problems.append(f"expected 1 subgraph, found {report['subgraphs']}")
    if len(report["inputs"]) != 1 or len(report["outputs"]) != 1:
        problems.append("expected exactly one input and one output tensor")
    inp, out = report["inputs"][0], report["outputs"][0]
    if inp["dtype"] != "INT8" or out["dtype"] != "INT8":
        problems.append(f"expected INT8 input/output, got {inp['dtype']} / {out['dtype']}")
    if len(inp["shape"]) != 4 or inp["shape"][3] != 3 or inp["shape"][1] != inp["shape"][2]:
        problems.append(f"unexpected input shape {inp['shape']}")
    elif len(out["shape"]) != 4 or out["shape"][1] * 8 != inp["shape"][1] or out["shape"][3] != 2:
        problems.append(f"unexpected output shape {out['shape']} for input {inp['shape']}")
    for op in report["unique_ops"]:
        if op not in TFLM_INT8_SUPPORTED:
            problems.append(f"operator {op} is not in the list of TFLite Micro INT8 kernels used here")
    for t in report["tensors"]:
        if t["dtype"] == "FLOAT32":
            problems.append(f"float tensor left in model: {t['name']} (not a full-integer model)")

    if config_path is not None and config_path.exists():
        methods, n = parse_registered_ops(config_path)
        needed = {RESOLVER_METHODS[op] for op in report["unique_ops"] if op in RESOLVER_METHODS}
        missing = sorted(needed - set(methods))
        if missing:
            problems.append(f"{config_path.name}: MODEL_REGISTER_OPS is missing {missing}")
        if n is not None and n < len(methods):
            problems.append(f"{config_path.name}: MODEL_NUM_OPS={n} < {len(methods)} registered ops")
        report["firmware_registered_ops"] = methods
        report["firmware_extra_ops"] = sorted(set(methods) - needed)
        size = re.search(r"#define\s+MODEL_INPUT_SIZE\s+(\d+)", config_path.read_text(encoding="utf-8"))
        if size and int(size.group(1)) != inp["shape"][1]:
            problems.append(f"MODEL_INPUT_SIZE={size.group(1)} but model input is {inp['shape'][1]}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "model_int8.tflite")
    ap.add_argument("--config", type=Path, default=ROOT / "firmware" / "include" / "model_config.h")
    ap.add_argument("--json", type=Path, default=None, help="write the full report as JSON")
    args = ap.parse_args()

    report = inspect(args.model)
    problems = check(report, args.config)
    inp, out = report["inputs"][0], report["outputs"][0]

    print(f"Model           : {report['model']} ({report['size_bytes']} bytes, schema v{report['schema_version']})")
    print(f"Input           : {inp['name']} shape={inp['shape']} dtype={inp['dtype']} "
          f"scale={inp['scale']} zero_point={inp['zero_point']}")
    print(f"Output          : {out['name']} shape={out['shape']} dtype={out['dtype']} "
          f"scale={out['scale']} zero_point={out['zero_point']}")
    if inp["dtype"] == "INT8" and isinstance(inp["scale"], float):
        lo = (-128 - inp["zero_point"]) * inp["scale"]
        hi = (127 - inp["zero_point"]) * inp["scale"]
        print(f"Input real range: [{lo:g}, {hi:g}]  -> q = round(value / {inp['scale']:g}) + ({inp['zero_point']})")
    print("Operators       :")
    for op in report["operators"]:
        accel = " [ESP-NN]" if op["op"] in ESP_NN_ACCELERATED else ""
        print(f"  #{op['index']:<2} {op['op']:<20} v{op['version']}  in={op['inputs']} out={op['outputs']}{accel}")
    print(f"Unique ops      : {report['unique_ops']}")
    if "firmware_registered_ops" in report:
        print(f"Firmware ops    : {report['firmware_registered_ops']}")
        if report["firmware_extra_ops"]:
            print(f"  (registered but unused, harmless: {report['firmware_extra_ops']})")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report     : {args.json}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nOK: model is full-INT8 and every operator is registered by the firmware.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
