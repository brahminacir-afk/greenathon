"""Check that firmware/src/model_data.cpp contains exactly the bytes of models/model_int8.tflite.

Usage (from the project root):
    python tools/verify_model_data.py            # check only
    python tools/verify_model_data.py --fix      # regenerate src/model_data.cpp + include/model_data.h

The original model file is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "model_int8.tflite"
DEFAULT_FW = ROOT / "firmware"   # PlatformIO layout: src/model_data.cpp, include/model_data.h

HEADER = ("#pragma once\n"
          "extern const unsigned char g_model[];\n"
          "extern const unsigned int g_model_len;\n")


def parse_model_data(cpp_text: str) -> tuple[bytes, int | None]:
    """Extract the g_model byte array and g_model_len from model_data.cpp."""
    body = re.search(r"g_model\s*\[\s*\]\s*=\s*\{(.*?)\};", cpp_text, re.S)
    if not body:
        raise ValueError("g_model[] array not found")
    values = [int(tok, 16) for tok in re.findall(r"0x([0-9a-fA-F]{1,2})", body.group(1))]
    length = re.search(r"g_model_len\s*=\s*(\d+)", cpp_text)
    return bytes(values), int(length.group(1)) if length else None


def render_model_data(model: bytes) -> str:
    items = [f"0x{b:02x}" for b in model]
    rows = "\n".join(", ".join(items[i:i + 16]) + "," for i in range(0, len(items), 16))
    digest = hashlib.sha256(model).hexdigest()
    return ('#include "model_data.h"\n'
            f"// Generated from model_int8.tflite, sha256={digest}\n"
            "// alignas(16): TFLite Micro requires the FlatBuffer to be aligned.\n"
            f"alignas(16) const unsigned char g_model[] = {{\n{rows}\n}};\n"
            f"const unsigned int g_model_len = {len(model)};\n")


def verify(model_path: Path, cpp_path: Path) -> list[str]:
    model = model_path.read_bytes()
    if not cpp_path.exists():
        return [f"{cpp_path} does not exist"]
    try:
        array, declared = parse_model_data(cpp_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{cpp_path.name}: {exc}"]
    problems = []
    if declared != len(array):
        problems.append(f"g_model_len={declared} but the array holds {len(array)} bytes")
    if array != model:
        first = next((i for i, (a, b) in enumerate(zip(array, model)) if a != b), min(len(array), len(model)))
        problems.append(f"array differs from {model_path.name} (sizes {len(array)} vs {len(model)}, "
                        f"first difference at byte {first})")
    if "alignas(16)" not in cpp_path.read_text(encoding="utf-8"):
        problems.append("g_model is not declared alignas(16)")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--firmware-dir", type=Path, default=DEFAULT_FW,
                    help="folder holding src/model_data.cpp and include/model_data.h (default: firmware/)")
    ap.add_argument("--fix", action="store_true", help="regenerate model_data.cpp/.h when they differ")
    args = ap.parse_args()

    cpp = args.firmware_dir / "src" / "model_data.cpp"
    model = args.model.read_bytes()
    print(f"Model : {args.model} ({len(model)} bytes, sha256={hashlib.sha256(model).hexdigest()})")
    problems = verify(args.model, cpp)
    if not problems:
        print(f"OK    : {cpp} matches the model byte for byte.")
        return 0
    for p in problems:
        print(f"DIFF  : {p}")
    if not args.fix:
        print("Run again with --fix to regenerate model_data.cpp from the .tflite file.")
        return 1
    cpp.parent.mkdir(parents=True, exist_ok=True)
    cpp.write_text(render_model_data(model), encoding="utf-8")
    header = args.firmware_dir / "include" / "model_data.h"
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(HEADER, encoding="utf-8")
    remaining = verify(args.model, cpp)
    print("FIXED : model_data.cpp regenerated." if not remaining else f"STILL WRONG: {remaining}")
    return 0 if not remaining else 1


if __name__ == "__main__":
    sys.exit(main())
