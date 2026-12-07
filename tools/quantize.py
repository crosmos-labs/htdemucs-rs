#!/usr/bin/env python3
"""Pre-quantize RoFormer .safetensors weights to compact Q8 or Q4-mask .safetensors.

Usage:
    python3 tools/quantize.py weights/melroformer.safetensors weights/melroformer-q8.safetensors --mode q8
    python3 tools/quantize.py weights/melroformer.safetensors weights/melroformer-q4.safetensors --mode q4mask
    python3 tools/quantize.py weights/mega.safetensors weights/mega-q8.safetensors --mode q8

Modes:
  - q8:     Per-row symmetric INT8 (I8 + F32 .scale) for transformer projections/FFN and
            mask-MLP hidden layers; remaining tensors (band_split, final mask projection,
            norms, biases, freqs) stored in F16 (or F32 for norms/biases/freqs).
            ~3.5x smaller than FP32, ~1.8x smaller than FP16; -0.03 dB uSDR.
  - q4mask: Same as q8 for transformer weights, plus group-32 symmetric INT4 (U8 packed
            nibbles + F16 .scale) for mask-MLP hidden layers (89% of Kim's parameters!).
            ~5.5x smaller than FP32, ~2.8x smaller than FP16.

Load directly with $MELROFORMER_WEIGHTS=melroformer-q8 / $MEGA_WEIGHTS=mega-q8 (works on
both CPU W8A8/W4A8 SIMD and macOS Metal GPU via instant load-time FP16 upload).
"""
import argparse
import json
import os
import struct
from pathlib import Path
import numpy as np


def load_safetensors(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        meta = header.pop("__metadata__", {})
        tensors = {}
        for name, info in header.items():
            a, b = info["data_offsets"]
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            f.seek(base + a)
            raw = f.read(b - a)
            np_dt = {"F32": np.float32, "F16": np.float16, "F64": np.float64}[dtype]
            tensors[name] = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    return tensors, meta


def save_safetensors(path: Path, tensors: dict, metadata: dict):
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    dt_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int8): "I8",
        np.dtype(np.uint8): "U8",
    }
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        header[name] = {
            "dtype": dt_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for c in chunks:
            f.write(c)


def quantize_i8_per_row(w: np.ndarray):
    w32 = w.astype(np.float32)
    max_abs = np.max(np.abs(w32), axis=1)
    scales = (max_abs / 127.0).astype(np.float32)
    inv = np.divide(127.0, max_abs, out=np.zeros_like(max_abs, dtype=np.float32), where=max_abs > 0.0)
    q = np.clip(np.rint(w32 * inv[:, None]), -127, 127).astype(np.int8)
    return q, scales


def quantize_q4_group32(w: np.ndarray):
    w32 = w.astype(np.float32)
    rows, cols = w32.shape
    assert cols % 32 == 0, f"Q4 requires cols % 32 == 0, got {cols}"
    groups = cols // 32
    wg = w32.reshape(rows, groups, 32)
    max_abs = np.max(np.abs(wg), axis=2)
    scales = (max_abs / 7.0).astype(np.float16)
    inv = np.divide(7.0, max_abs, out=np.zeros_like(max_abs, dtype=np.float32), where=max_abs > 0.0)
    q = (np.clip(np.rint(wg * inv[:, :, None]), -7, 7).astype(np.int32) + 8).astype(np.uint8)
    # Low nibble = elements 0..15, high nibble = elements 16..31 (matches src/quant.rs Q4Matrix)
    packed = (q[:, :, :16] & 0x0F) | (q[:, :, 16:] << 4)
    return packed.reshape(rows, cols // 2), scales.reshape(rows, groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--mode", choices=["q8", "q4mask"], default="q8")
    ap.add_argument("--config", type=Path, default=None, help="optional <model>.json (auto-detected next to input)")
    args = ap.parse_args()

    cfg_path = args.config
    if cfg_path is None:
        base = args.input.stem.split("-")[0]
        cand = args.input.with_name(f"{base}.json")
        if cand.exists():
            cfg_path = cand
    cfg = json.loads(cfg_path.read_text()) if cfg_path else {}
    nl = cfg.get("mask_estimator_linears", 3)
    last_mask_idx = 2 * (nl - 1)

    tensors, meta = load_safetensors(args.input)
    out = {}
    stats = {"i8": 0, "q4": 0, "f16": 0, "f32": 0}

    for name, arr in tensors.items():
        is_tx_lin = arr.ndim == 2 and (
            name.endswith(".to_qkv.weight")
            or name.endswith(".to_gates.weight")
            or name.endswith(".to_out.0.weight")
            or name.endswith(".net.1.weight")
            or name.endswith(".net.4.weight")
        )
        parts = name.split(".")
        is_mask_hidden = (
            arr.ndim == 2
            and name.startswith("mask_estimators.")
            and name.endswith(".weight")
            and len(parts) >= 2
            and parts[-2].isdigit()
            and int(parts[-2]) < last_mask_idx
        )
        if is_mask_hidden and args.mode == "q4mask" and arr.shape[1] % 32 == 0:
            packed, sc = quantize_q4_group32(arr)
            out[name] = packed
            out[f"{name}.scale"] = sc
            stats["q4"] += packed.nbytes + sc.nbytes
        elif is_tx_lin or is_mask_hidden:
            q, sc = quantize_i8_per_row(arr)
            out[name] = q
            out[f"{name}.scale"] = sc
            stats["i8"] += q.nbytes + sc.nbytes
        elif arr.ndim == 2:
            f16 = arr.astype(np.float16)
            out[name] = f16
            stats["f16"] += f16.nbytes
        else:
            f32 = arr.astype(np.float32)
            out[name] = f32
            stats["f32"] += f32.nbytes

    meta["quant_mode"] = args.mode
    save_safetensors(args.output, out, meta)
    in_mb = os.path.getsize(args.input) / 1e6
    out_mb = os.path.getsize(args.output) / 1e6
    print(
        f"{args.input} ({in_mb:.1f} MB) -> {args.output} ({out_mb:.1f} MB, {in_mb/out_mb:.2f}x smaller) "
        f"[i8={stats['i8']/1e6:.1f}MB q4={stats['q4']/1e6:.1f}MB f16={stats['f16']/1e6:.1f}MB f32={stats['f32']/1e6:.1f}MB]"
    )


if __name__ == "__main__":
    main()
