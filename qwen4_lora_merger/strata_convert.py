"""qwen4_lora_merger/strata_convert.py - Strata engine conversion for merged GGUF files.

This module converts a merged GGUF (with merged tensors like attn_qkv_gate) into the format Strata's engine
expects: split tensors (attn_qkv + attn_gate), MTP block removed, and trunk-only metadata.

The conversion logic is ported from Strata's terminal/tools/qwen4_split_gguf.py.

Usage:
    python -m qwen4_lora_merger.strata_convert --in merged.gguf --out trunk.gguf [--iq1s-as-iq1m]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from qwen4_lora_merger.gguf import reader as gguf
from qwen4_lora_merger.write_guard import default_out_path

IQ1_S_BYTES, IQ1_M_BYTES = 50, 56  # bytes per 256-value block
ROUTED_EXPERTS = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")


def merged_splits(meta: dict) -> dict:
    """source name -> [(target name, first row, end row)], the output-dimension ranges llama.cpp fuses."""
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    n_embd = int(meta[p + "embedding_length"])
    state = int(meta[p + "ssm.state_size"])
    group = int(meta[p + "ssm.group_count"])
    inner = int(meta[p + "ssm.inner_size"])
    hc = int(meta[p + "hyper_connection.count"])
    lr = int(meta[p + "hyper_connection.low_rank"])
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    out = {}
    for l in range(trunk):
        b = "blk.%d." % l
        out[b + "attn_qkv_gate.weight"] = [
            (b + "attn_qkv.weight", 0, qkv_w),
            (b + "attn_gate.weight", qkv_w, qkv_w + gate_w),
        ]
        out[b + "ssm_beta_alpha.weight"] = [
            (b + "ssm_beta.weight", 0, beta_w),
            (b + "ssm_alpha.weight", beta_w, 2 * beta_w),
        ]
        out[b + "hc_attn_down_inject.weight"] = [
            (b + "hc_attn_down.weight", 0, lr),
            (b + "hc_attn_inject.weight", lr, lr + hc),
        ]
        out[b + "hc_ffn_down_inject.weight"] = [
            (b + "hc_ffn_down.weight", 0, lr),
            (b + "hc_ffn_inject.weight", lr, lr + hc),
        ]
    return out


def iq1s_to_iq1m(blocks: np.ndarray) -> np.ndarray:
    """IQ1_S blocks (any uint8 array of whole 50-byte blocks) -> the IQ1_M blocks (n, 56) with the same values."""
    src = np.ascontiguousarray(blocks, dtype=np.uint8).reshape(-1, IQ1_S_BYTES)
    n = src.shape[0]
    d = np.ascontiguousarray(src[:, 0:2]).view("<u2").reshape(n)
    qh = np.ascontiguousarray(src[:, 34:50]).view("<u2").reshape(n, 8)
    hi = [((qh >> (3 * l)) & 7).astype(np.uint8) for l in range(4)]
    sign = ((qh >> 15) & 1).astype(np.uint8)
    scale = (qh >> 12) & 7
    out = np.empty((n, IQ1_M_BYTES), dtype=np.uint8)
    out[:, 0:32] = src[:, 2:34]
    qhm = out[:, 32:48].reshape(n, 8, 2)
    qhm[:, :, 0] = hi[0] | (sign << 3) | (hi[1] << 4) | (sign << 7)
    qhm[:, :, 1] = hi[2] | (sign << 3) | (hi[3] << 4) | (sign << 7)
    sc = np.empty((n, 4), dtype="<u2")
    for k in range(4):
        a, b = scale[:, 2 * k], scale[:, 2 * k + 1]
        sc[:, k] = a | (a << 3) | (b << 6) | (b << 9) | (((d >> (4 * k)) & 0xF) << 12)
    out[:, 48:56] = sc.view(np.uint8).reshape(n, 8)
    return out


def iq1s_tensor_to_iq1m(data: np.ndarray, chunk_blocks: int = 1 << 16) -> np.ndarray:
    """A reader tensor's IQ1_S bytes (last axis: whole rows of blocks) -> the IQ1_M bytes, same leading axes."""
    if data.shape[-1] % IQ1_S_BYTES:
        raise ValueError("an IQ1_S row of %d bytes is not whole blocks" % data.shape[-1])
    flat = data.reshape(-1, IQ1_S_BYTES)
    out = np.empty((flat.shape[0], IQ1_M_BYTES), dtype=np.uint8)
    for i in range(0, flat.shape[0], chunk_blocks):
        out[i : i + chunk_blocks] = iq1s_to_iq1m(flat[i : i + chunk_blocks])
    return out.reshape(*data.shape[:-1], data.shape[-1] // IQ1_S_BYTES * IQ1_M_BYTES)


def convert(in_path: str, out_path: str, iq1s_as_iq1m: bool = False) -> int:
    """Convert a merged GGUF to Strata engine format. Returns 0 on success."""
    src = Path(in_path)
    r = gguf.GGUFReader(str(src))
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        print("this is %r, not a qwen4exp file" % (arch,))
        return 1
    p = "qwen4exp."
    block_count = int(meta[p + "block_count"])
    n_mtp = int(meta.get(p + "nextn_predict_layers", 0) or 0)
    trunk = block_count - n_mtp
    if n_mtp <= 0:
        print("the file has no in-file MTP block (block_count %d); nothing to cut" % block_count)
    splits = merged_splits(meta)
    drop_prefix = "blk.%d." % trunk

    w = gguf.GGUFWriter(out_path, arch="qwen4exp")
    w.data_alignment = r.alignment
    written = transcoded = kept_iq1s = 0
    for key, f in r.fields.items():
        # The output is a single trunk shard: drop split.* so the engine and the packer do not look for
        # shards beside it (the PLE table is supplied separately with --ple-gguf, per qwen4_split_gguf.py).
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        val = f.contents()
        if key == p + "block_count":
            val = trunk
        elif key == p + "nextn_predict_layers":
            continue
        elif key in (p + "attention.compress_ratios", p + "attention.recurrent_layers"):
            val = list(val)[:trunk]
        w.add_key_value(key, val, vtype, subtype)

    for t in r.tensors:
        # Skip the MTP block and the PLE table: the MTP block is a separate drafter, and the PLE table is
        # read from the original shard with --ple-gguf (same rule as qwen4_split_gguf.py).
        if t.name.startswith(drop_prefix) or t.name == "per_layer_token_embd.weight":
            continue
        data = t.data
        if t.name in splits:
            rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            if rows <= 0:
                print("%s: no output rows" % t.name)
                return 1
            row_bytes = data.nbytes // rows
            flat = data.reshape(-1).view(np.uint8)
            for name, r0, r1 in splits[t.name]:
                part = np.ascontiguousarray(flat[r0 * row_bytes : r1 * row_bytes]).reshape(r1 - r0, row_bytes)
                w.add_tensor(name, part, raw_dtype=t.tensor_type)
                written += 1
        elif (
            t.tensor_type == gguf.GGMLQuantizationType.IQ1_S
            and ROUTED_EXPERTS.match(t.name)
            and iq1s_as_iq1m
        ):
            w.add_tensor(t.name, iq1s_tensor_to_iq1m(data), raw_dtype=gguf.GGMLQuantizationType.IQ1_M)
            written += 1
            transcoded += 1
            print(
                "%s: IQ1_S -> IQ1_M (the same values; %d -> %d bytes)"
                % (t.name, data.nbytes, data.nbytes // IQ1_S_BYTES * IQ1_M_BYTES),
                flush=True,
            )
        else:
            if t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and ROUTED_EXPERTS.match(t.name):
                kept_iq1s += 1
            elif t.tensor_type == gguf.GGMLQuantizationType.IQ1_S and iq1s_as_iq1m:
                print("%s: IQ1_S, copied unchanged (not a routed-expert tensor)" % t.name)
            w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
            written += 1
        if written % 64 == 0:
            print("%d tensors" % written, flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(
        "wrote %s: %d tensors, trunk %d (+%d MTP left out), %d splits%s"
        % (
            out_path,
            written,
            trunk,
            n_mtp,
            sum(len(v) for v in splits.values()),
            ", %d IQ1_S -> IQ1_M" % transcoded if iq1s_as_iq1m else "",
        )
    )
    if kept_iq1s:
        print(
            "note: %d routed-expert tensors are IQ1_S; an engine build without IQ1_S expert kernels refuses them at start. "
            "--iq1s-as-iq1m writes them as IQ1_M with the same values." % kept_iq1s
        )
    return 0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_path", required=True, help="the merged GGUF to convert")
    ap.add_argument("--out", help="the output GGUF for Strata engine. "
                                  "Default: <stem>-merged.gguf, with a -<n> suffix if taken")
    ap.add_argument("--iq1s-as-iq1m", action="store_true", help="write IQ1_S routed-expert tensors as IQ1_M")
    a = ap.parse_args()
    out_path = a.out if a.out else default_out_path(a.in_path)
    if a.out is None:
        print("no --out given; writing to %s" % out_path)
    return convert(a.in_path, out_path, a.iq1s_as_iq1m)


if __name__ == "__main__":
    sys.exit(main())
