"""qwen4_lora_merger/merge_attn.py - merge the baguvics attention LoRA into a GGUF's attention/DeltaNet projections, offline.

This is the second LoRA of the double merge: the first one (output.weight) is already in the input file,
so this tool must never touch output.weight. The baguvics adapter touches 260 projections instead -
`blk.<N>.<proj>.weight.lora_a` / `.lora_b` pairs on attention and Gated DeltaNet projections (0..39).
For each of them: W' = W + scale * B @ A, stored as Q8_0 (quants.quantize); every other tensor and every
metadata key is copied from the source. The source file is never overwritten.

Scale is per tensor, not one constant: each tensor uses alpha / rank with the tensor's own rank (alpha = 16.0,
so rank-16 tensors get 1.0 and rank-32 tensors get 0.5). One formula for all tensors would be wrong.

The LoRA carries `adapter.lora.alpha`; a file without that key is refused (the scale is unknown). The base GGUF
must hold every tensor the LoRA names, or the tool refuses rather than writing a partial merge.

    python -m qwen4_lora_merger.merge_attn --gguf model.gguf --lora lora.gguf --out merged.gguf
"""
from __future__ import annotations

import argparse
import re

import numpy as np

from qwen4_lora_merger.gguf import reader as gguf
from qwen4_lora_merger.write_guard import check_new_output_path, tensor_by_name
from qwen4_lora_merger import quants as SQ

LORA_SUFFIX = re.compile(r"\.weight\.lora_(a|b)$")   # the adapter's tensor naming, e.g. blk.0.attn_qkv_gate.weight.lora_a
CHUNK_ROWS = 4096                      # rows merged per step: bounds the float32 temporaries (a big W would be ~100 MB x 4)
KEEP_ALL_METADATA = "keep_all"         # --strata mode: copy every metadata key, split.* included
DROP_SPLIT_METADATA = "drop_split"     # default mode: skip split.* so external engines read the file as one, not shards


def _check_pair(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str) -> None:
    """A must be (rank, in) and B (out, rank): both 2-D and sharing the rank"""
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError("the LoRA tensors do not match: %s %s, %s %s" % (name_a, a.shape, name_b, b.shape))


def lora_scales(reader) -> dict[str, float]:
    """tensor base name -> scale (alpha / that tensor's own rank). The rank comes from each lora_a's shape.

    This adapter mixes rank-16 and rank-32 tensors, so every tensor's scale is alpha / its own rank; using one
    scale for all of them would apply the wrong change.
    """
    if "adapter.lora.alpha" not in reader.fields:
        raise ValueError("the LoRA file has no adapter.lora.alpha; the merge scale is unknown, refusing")
    alpha = float(reader.fields["adapter.lora.alpha"].contents())
    tensors = {t.name: t for t in reader.tensors}
    scales: dict[str, float] = {}
    for name in sorted(tensors):
        m = LORA_SUFFIX.search(name)
        if not m:
            raise ValueError("unexpected tensor in the LoRA file: %s" % name)
        base = name[: m.start()]
        if m.group(1) == "b" or base in scales:
            continue
        # every base name needs both halves: a file with only .lora_b (or only .lora_a) is broken, refuse it
        name_a, name_b = base + ".weight.lora_a", base + ".weight.lora_b"
        if name_a not in tensors or name_b not in tensors:
            raise ValueError("%s has no lora_a/lora_b pair in the LoRA file (has a: %s, has b: %s)"
                             % (base, name_a in tensors, name_b in tensors))
        a = SQ.dequantize(np.asarray(tensors[name_a].data), tensors[name_a].tensor_type)   # (rank, in)
        b = SQ.dequantize(np.asarray(tensors[name_b].data), tensors[name_b].tensor_type)   # (out, rank)
        _check_pair(a, b, name_a, name_b)
        scales[base] = alpha / float(a.shape[0])
    if not scales:
        raise ValueError("the LoRA file has no .weight.lora_a/.lora_b tensors to merge")
    return scales


def read_lora_pair(reader, base: str):
    """(A, B) of one tensor's LoRA pair, in float32: A (rank, ne0), B (ne1, rank)"""
    tensors = {t.name: t for t in reader.tensors}
    name_a, name_b = base + ".weight.lora_a", base + ".weight.lora_b"
    if name_a not in tensors or name_b not in tensors:
        raise ValueError("the LoRA file is missing %s or %s" % (name_a, name_b))
    a = SQ.dequantize(np.asarray(tensors[name_a].data), tensors[name_a].tensor_type)   # (rank, ne0)
    b = SQ.dequantize(np.asarray(tensors[name_b].data), tensors[name_b].tensor_type)   # (ne1, rank)
    _check_pair(a, b, name_a, name_b)
    return np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)


def merged_weight(reader, name: str, a: np.ndarray, b: np.ndarray, scale: float, chunk_rows: int = CHUNK_ROWS) -> np.ndarray:
    """W + scale * B @ A for one projection, in row chunks (float32 the whole way).

    Chunks are cut along the first dimension, the output rows, which a quantization block never spans, so a
    chunk boundary cannot split a block and the result equals merging the whole matrix at once.
    """
    t = tensor_by_name(reader, name)
    if len(t.shape) != 2:
        raise ValueError("%s has shape %s; expected two dimensions" % (name, list(t.shape)))
    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
    if a.shape[1] != ne0:
        raise ValueError("lora_a of %s covers %d input values, the tensor has %d rows" % (name, a.shape[1], ne0))
    if b.shape[0] != ne1:
        raise ValueError("lora_b of %s has %d output rows, the tensor has %d" % (name, b.shape[0], ne1))
    bs, ts = SQ.BLOCK[t.tensor_type.name]
    n_elems = ne0 * ne1
    if t.n_bytes != n_elems * ts // bs:
        raise ValueError("%s holds %d bytes; shape (%d, %d) of %s needs %d" % (name, t.n_bytes, ne1, ne0,
                         t.tensor_type.name, n_elems * ts // bs))

    # t.data rows hold whole element rows for float types and whole block rows for quantized types;
    # chunk on the first axis either way, so a chunk never splits a block
    rows_per_chunk = max(1, chunk_rows - chunk_rows % bs) if t.tensor_type.name not in ("F16", "F32") else chunk_rows
    out = np.empty((ne1, ne0), dtype=np.float32)
    for r0 in range(0, ne1, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, ne1)
        w_block = SQ.dequantize(np.ascontiguousarray(t.data[r0:r1]), t.tensor_type)      # (rows, ne0)
        delta = (b[r0:r1] @ a) * np.float32(scale)
        out[r0:r1] = w_block + delta
    return out


def write_merged(out_path: str, src_path: str, src, merged: dict[str, np.ndarray],
                 metadata_mode: str = KEEP_ALL_METADATA) -> int:
    """copy metadata and every tensor of the source, replacing only the merged names; returns the tensor count.

    Each replaced tensor is written as Q8_0 (its shape is unchanged, only the type changes).
    metadata_mode: KEEP_ALL_METADATA copies every key; DROP_SPLIT_METADATA skips split.* keys (same rule as
    qwen4_split_gguf.py), so the output is a single file llama.cpp-class engines do not read as shards.
    """
    check_new_output_path(out_path, src_path)
    writer = gguf.GGUFWriter(out_path, arch="qwen4exp")
    writer.data_alignment = src.alignment          # the engine needs the source's alignment (qwen4_split_gguf.py does the same)
    for key, f in src.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or (metadata_mode == DROP_SPLIT_METADATA and key.startswith("split.")):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        writer.add_key_value(key, f.contents(), vtype, subtype)
    written = 0
    for t in src.tensors:
        if t.name in merged:
            writer.add_tensor(t.name, merged[t.name], raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        written += 1
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return written


def merge(gguf_path: str, lora_path: str, out_path: str,
          metadata_mode: str = KEEP_ALL_METADATA) -> int:
    src = gguf.GGUFReader(gguf_path)
    meta_arch = src.fields["general.architecture"] if "general.architecture" in src.fields else None
    if meta_arch is None or meta_arch.contents() != "qwen4exp":
        raise ValueError("%s is not a qwen4exp model file" % gguf_path)
    # output.weight is never in `merged`: the LPFchan fix is already inside it and this LoRA does not name it
    lora = gguf.GGUFReader(lora_path)
    scales = lora_scales(lora)
    have = {t.name for t in src.tensors}
    missing = sorted(b for b in scales if b + ".weight" not in have)
    if missing:
        raise ValueError("the model file is missing %d tensors the LoRA names, first: %s" % (len(missing), missing[0]))
    merged: dict[str, np.ndarray] = {}
    for base in sorted(scales):
        name = base + ".weight"
        a, b = read_lora_pair(lora, base)
        merged[name] = SQ.quantize(merged_weight(src, name, a, b, scales[base]), "Q8_0")
    written = write_merged(out_path, gguf_path, src, merged, metadata_mode)
    per_scale = sorted(set(scales.values()))
    if metadata_mode == DROP_SPLIT_METADATA:
        print("metadata mode: drop split.* (single-file output for external engines)")
    print("merged %d tensors into Q8_0 (scales %s): %d tensors total, wrote %s"
          % (len(merged), ", ".join("%.4f" % s for s in per_scale), written, out_path))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model GGUF whose attention projections get the LoRA")
    ap.add_argument("--lora", required=True, help="the LoRA GGUF (blk.<N>.<proj>.weight.lora_a / .lora_b)")
    ap.add_argument("--out", required=True, help="a new file; the source is never overwritten")
    ap.add_argument("--strata", action="store_true",
                    help="Strata engine output: keep every metadata key of the input (split.* included); "
                         "default is single-file output with split.* keys removed, for llama.cpp-class engines")
    args = ap.parse_args()
    merge(args.gguf, args.lora, args.out,
          KEEP_ALL_METADATA if args.strata else DROP_SPLIT_METADATA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())