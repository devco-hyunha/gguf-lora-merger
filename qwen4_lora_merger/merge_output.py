"""qwen4_lora_merger/merge_output.py - merge a LoRA into one GGUF's output.weight, offline, before serving.

The Multilingual Fix LoRA (rank 37, alpha = rank) only touches the model's output layer, so the merge is one
linear-algebra step: W' = W + scale * B @ A.  This tool reads the model GGUF and the LoRA GGUF, dequantizes
`output.weight` to float32, adds B @ A (in row chunks, so a 2 GB matrix never has to exist all at once),
re-quantizes to Q6_K (quants.quantize) and writes a new GGUF where every other tensor and every metadata
key is copied from the source.  The source file is never overwritten; `--out` must be a new path.

The LoRA carries `adapter.lora.alpha`; the effective scale is alpha / rank, which is 1.0 for this adapter.
A LoRA file with no alpha key is refused (the scale is unknown).

The merged file keeps every metadata key of the source by default (--strata). The default single-file mode
drops split.* keys, the same rule qwen4_split_gguf.py applies, so llama.cpp-class engines read it as one file.

    python -m qwen4_lora_merger.merge_output --gguf model.gguf --lora lora.gguf --out merged.gguf
"""
from __future__ import annotations

import argparse

import numpy as np

from qwen4_lora_merger.gguf import reader as gguf
from qwen4_lora_merger.write_guard import check_new_output_path
from qwen4_lora_merger import write_guard as GUARD
from qwen4_lora_merger import quants as SQ

LORA_A = "output.weight.lora_a"        # the adapter's two tensors, as LPFchan's file stores them
KEEP_ALL_METADATA = "keep_all"         # --strata mode: copy every metadata key, split.* included
DROP_SPLIT_METADATA = "drop_split"     # default mode: skip split.* so external engines read the file as one, not shards
LORA_B = "output.weight.lora_b"
CHUNK_ROWS = 4096                      # rows merged per step: bounds the float32 temporaries (a whole W is ~2 GB)


def read_lora(reader) -> tuple[np.ndarray, np.ndarray, float]:
    """(A, B, scale) from a LoRA GGUF reader: A (rank, ne0) in float32, B (ne1, rank) in float32"""
    tensors = {t.name: t for t in reader.tensors}
    if LORA_A not in tensors or LORA_B not in tensors:
        raise ValueError("the LoRA file needs %s and %s; it has %s" % (LORA_A, LORA_B, sorted(tensors)))
    if "adapter.lora.alpha" not in reader.fields:
        raise ValueError("the LoRA file has no adapter.lora.alpha; the merge scale is unknown, refusing")
    alpha = float(reader.fields["adapter.lora.alpha"].contents())
    a = SQ.dequantize(np.asarray(tensors[LORA_A].data), tensors[LORA_A].tensor_type)   # (rank, ne0)
    b = SQ.dequantize(np.asarray(tensors[LORA_B].data), tensors[LORA_B].tensor_type)   # (ne1, rank)
    rank = a.shape[0]
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError("the LoRA tensors do not match: %s %s, %s %s" % (LORA_A, a.shape, LORA_B, b.shape))
    return np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32), alpha / float(rank)


def merged_weight(reader, a: np.ndarray, b: np.ndarray, scale: float, chunk_rows: int = CHUNK_ROWS) -> np.ndarray:
    """W + scale * B @ A for a Q5_K or Q6_K output.weight reader tensor, in row chunks (float32 the whole way)"""
    w = output_weight(reader)
    if w.tensor_type.name not in ("Q5_K", "Q6_K"):
        raise ValueError("output.weight is %s; this tool merges into Q5_K or Q6_K" % w.tensor_type.name)
    if len(w.shape) != 2:
        raise ValueError("output.weight has shape %s; expected two dimensions" % (list(w.shape),))
    ne0, ne1 = int(w.shape[0]), int(w.shape[1])
    if a.shape[1] != ne0:
        raise ValueError("lora_a covers %d input values, output.weight has %d rows" % (a.shape[1], ne0))
    if b.shape[0] != ne1:
        raise ValueError("lora_b has %d output rows, output.weight has %d" % (b.shape[0], ne1))
    qtype = w.tensor_type.name
    if w.data.shape[-1] % SQ.BLOCK[qtype][1]:
        raise ValueError("output.weight row bytes are not whole %s blocks" % qtype)
    blocks_per_row = w.data.shape[-1] // SQ.BLOCK[qtype][1]
    if w.data.ndim != 2 or w.data.shape[0] != ne1 or w.data.shape[1] != blocks_per_row * SQ.BLOCK[qtype][1]:
        raise ValueError("output.weight byte layout %s does not match its shape (%d, %d)" % (list(w.data.shape), ne1, ne0))

    out = np.empty((ne1, ne0), dtype=np.float32)
    for r0 in range(0, ne1, chunk_rows):
        r1 = min(r0 + chunk_rows, ne1)
        # a chunk boundary is also a block boundary: chunks hold whole blocks of the last axis
        w_block = SQ.dequantize(np.ascontiguousarray(w.data[r0:r1]), w.tensor_type)      # (rows, ne0)
        delta = (b[r0:r1] @ a) * np.float32(scale)
        out[r0:r1] = w_block + delta
    return out


def output_weight(reader):
    return GUARD.tensor_by_name(reader, "output.weight")


def write_merged(out_path: str, src_path: str, src, wq_bytes: np.ndarray,
                 metadata_mode: str = KEEP_ALL_METADATA) -> int:
    """copy metadata and every tensor of the source, replacing only output.weight; returns the tensor count.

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
        if t.name == "output.weight":
            writer.add_tensor(t.name, wq_bytes, raw_dtype=t.tensor_type)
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
    lora = gguf.GGUFReader(lora_path)
    a, b, scale = read_lora(lora)
    w = merged_weight(src, a, b, scale)
    # Re-quantize to the same type as the input (Q5_K or Q6_K)
    qtype = output_weight(src).tensor_type.name
    wq = SQ.quantize(w, qtype)
    written = write_merged(out_path, gguf_path, src, wq, metadata_mode)
    if metadata_mode == DROP_SPLIT_METADATA:
        print("metadata mode: drop split.* (single-file output for external engines)")
    print("merged into output.weight (scale %.4f, type %s): %d tensors, wrote %s" % (scale, qtype, written, out_path))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model GGUF whose output.weight gets the LoRA")
    ap.add_argument("--lora", required=True, help="the LoRA GGUF (output.weight.lora_a / lora_b)")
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