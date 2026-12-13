"""tests/test_strata_convert.py - tests for Strata engine conversion."""
from __future__ import annotations

import numpy as np
import pytest

from qwen4_lora_merger import strata_convert


def test_merged_splits():
    """Test that merged_splits returns the correct split ranges."""
    meta = {
        "qwen4exp.block_count": 41,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": 2560,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.inner_size": 6144,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 320,
    }
    splits = strata_convert.merged_splits(meta)

    # trunk = 41 - 1 = 40 layers
    assert len(splits) > 0

    # Check blk.0 splits: qkv_w = 2*state*group + inner = 2*128*16 + 6144 = 10240, gate_w = inner = 6144
    blk0_splits = splits["blk.0.attn_qkv_gate.weight"]
    assert len(blk0_splits) == 2
    assert blk0_splits[0] == ("blk.0.attn_qkv.weight", 0, 10240)
    assert blk0_splits[1] == ("blk.0.attn_gate.weight", 10240, 16384)

    # Check ssm_beta_alpha splits: beta_w = inner // state = 6144 // 128 = 48
    beta_alpha_splits = splits["blk.0.ssm_beta_alpha.weight"]
    assert len(beta_alpha_splits) == 2
    assert beta_alpha_splits[0] == ("blk.0.ssm_beta.weight", 0, 48)
    assert beta_alpha_splits[1] == ("blk.0.ssm_alpha.weight", 48, 96)


def test_iq1s_to_iq1m_basic():
    """Test basic IQ1_S to IQ1_M conversion."""
    # Create a minimal IQ1_S block (50 bytes)
    # For this test, we'll just check that the function runs without error
    # and produces the right output size
    blocks = np.zeros((1, 50), dtype=np.uint8)
    result = strata_convert.iq1s_to_iq1m(blocks)

    assert result.shape == (1, 56)
    assert result.dtype == np.uint8


def test_iq1s_tensor_to_iq1m_shape():
    """Test IQ1_S tensor conversion preserves shape structure."""
    # Create a tensor with IQ1_S blocks
    data = np.zeros((10, 100), dtype=np.uint8)  # 10 rows, 100 bytes per row (2 blocks)
    result = strata_convert.iq1s_tensor_to_iq1m(data)

    # Should be (10, 112) - 2 blocks * 56 bytes each
    assert result.shape == (10, 112)
    assert result.dtype == np.uint8


def test_routed_experts_pattern():
    """Test that ROUTED_EXPERTS regex matches the expected tensor names."""
    assert strata_convert.ROUTED_EXPERTS.match("blk.0.ffn_gate_exps.weight")
    assert strata_convert.ROUTED_EXPERTS.match("blk.42.ffn_up_exps.weight")
    assert strata_convert.ROUTED_EXPERTS.match("blk.10.ffn_down_exps.weight")

    # Should not match other tensors
    assert not strata_convert.ROUTED_EXPERTS.match("blk.0.attn_qkv.weight")
    assert not strata_convert.ROUTED_EXPERTS.match("output.weight")


def test_constants():
    """Test that constants are correct."""
    assert strata_convert.IQ1_S_BYTES == 50
    assert strata_convert.IQ1_M_BYTES == 56


def _write_fused_model(path, state=128, group=16, inner=64, hc=4, lr=8, block_count=3, n_mtp=1):
    """A tiny qwen4exp file in the llama.cpp fused layout: block_count layers, the last one is the MTP block.

    block_count is set so trunk = block_count - n_mtp >= 1. Geometry keeps the split widths whole:
    qkv_w = 2*state*group + inner, gate_w = inner, beta_w = inner // state, so the fixture is small but valid.
    """
    from qwen4_lora_merger.gguf import reader as gguf

    trunk = block_count - n_mtp
    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("general.name", "fixture", gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.block_count", block_count, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", n_mtp, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.embedding_length", state, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.state_size", state, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.group_count", group, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.inner_size", inner, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.count", hc, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.low_rank", lr, gguf.GGUFValueType.UINT32)
    # split.* keys mark the source as shards; convert must drop them from the single trunk output
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.tensors.count", 911, gguf.GGUFValueType.UINT32)

    def fused(name, rows):
        w.add_tensor(name, np.ones((rows, 1), dtype=np.float32))

    for l in range(block_count):  # trunk layers plus the MTP block, all in the fused layout
        b = "blk.%d." % l
        fused(b + "attn_qkv_gate.weight", qkv_w + gate_w)
        fused(b + "ssm_beta_alpha.weight", 2 * beta_w)
        fused(b + "hc_attn_down_inject.weight", lr + hc)
        fused(b + "hc_ffn_down_inject.weight", lr + hc)
    # a non-split tensor that is never dropped, and the two the convert must leave out
    w.add_tensor("token_embd.weight", np.ones((4, state), dtype=np.float32))
    w.add_tensor("per_layer_token_embd.weight", np.ones((4, 1), dtype=np.float32))  # PLE table: dropped
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_convert_drops_split_keys_and_ple_and_fuses(tmp_path):
    """convert() produces a single trunk: split.* gone, PLE table and MTP block left out, fused tensors split."""
    from qwen4_lora_merger.gguf import reader as gguf

    src = tmp_path / "fused.gguf"
    out = tmp_path / "trunk.gguf"
    # inner must be >= state so beta_w = inner // state is a whole positive row count
    _write_fused_model(src, state=128, group=16, inner=256, hc=4, lr=8, block_count=3, n_mtp=1)

    assert strata_convert.convert(str(src), str(out)) == 0

    r = gguf.GGUFReader(str(out))
    keys = {k for k in r.fields if not k.startswith("GGUF.")}
    names = [t.name for t in r.tensors]

    # split.* keys are dropped: the trunk is one shard
    assert not any(k.startswith("split.") for k in keys)
    # MTP block tensors are left out; trunk layer 0 keeps its split tensors
    assert "per_layer_token_embd.weight" not in names           # PLE table left out for --ple-gguf
    assert not any(n.startswith("blk.2.") for n in names)       # blk.2 is the MTP block (block_count 3, n_mtp 1)
    assert "blk.0.attn_qkv_gate.weight" not in names            # fused name is gone
    assert "blk.0.attn_qkv.weight" in names                     # split parts are present
    assert "blk.0.attn_gate.weight" in names
    assert "token_embd.weight" in names                         # a plain tensor is copied through
    # block_count is cut to the trunk and nextn_predict_layers is dropped
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    assert meta["qwen4exp.block_count"] == 2                     # trunk = 3 - 1
    assert "qwen4exp.nextn_predict_layers" not in meta


def _write_output_lora_model_and_lora(model_path, lora_path, state=128, group=16, inner=256, hc=4, lr=8):
    """A tiny qwen4exp file with a Q6_K output.weight plus an output LoRA, in the fused layout with a split.* key.

    Enough for cli.merge(--strata) to run one merge step and then convert(): the model carries a Q6_K
    output.weight and the split.*/fused-tensor metadata convert needs; the LoRA carries output.weight.lora_a/b.
    """
    from qwen4_lora_merger import quants as SQ
    from qwen4_lora_merger.gguf import reader as gguf

    qkv_w = 2 * state * group + inner
    gate_w = inner
    beta_w = inner // state
    # output.weight is quantized to Q6_K, whose input dimension must be a multiple of 256 (as in the real file)
    ne0, ne1, rank = 256, 512, 8

    rng = np.random.default_rng(7)
    w = gguf.GGUFWriter(str(model_path), arch="qwen4exp")
    w.add_key_value("general.name", "fixture", gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.block_count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.embedding_length", state, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.state_size", state, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.group_count", group, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.ssm.inner_size", inner, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.count", hc, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.low_rank", lr, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    # one fused block tensor (the MTP block is the only trunk+MTP boundary; blk.1 is MTP here)
    w.add_tensor("blk.0.attn_qkv_gate.weight", np.ones((qkv_w + gate_w, 1), dtype=np.float32))
    w.add_tensor("blk.1.attn_qkv_gate.weight", np.ones((qkv_w + gate_w, 1), dtype=np.float32))  # MTP block
    out = rng.normal(0.0, 0.02, size=(ne1, ne0)).astype(np.float32)
    w.add_tensor("output.weight", SQ.quantize(out, "Q6_K"), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
    w.add_tensor("per_layer_token_embd.weight", np.ones((4, 1), dtype=np.float32))  # PLE table: dropped
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    a = rng.normal(0.0, 0.05, size=(rank, ne0)).astype(np.float16)
    b = rng.normal(0.0, 0.05, size=(ne1, rank)).astype(np.float16)
    lw = gguf.GGUFWriter(str(lora_path), arch="qwen4exp")
    lw.add_key_value("adapter.lora.alpha", float(rank), gguf.GGUFValueType.FLOAT32)
    lw.add_tensor("output.weight.lora_a", a, raw_dtype=gguf.GGMLQuantizationType.F16)
    lw.add_tensor("output.weight.lora_b", b, raw_dtype=gguf.GGMLQuantizationType.F16)
    lw.write_header_to_file()
    lw.write_kv_data_to_file()
    lw.write_tensors_to_file()
    lw.close()


def test_cli_merge_strata_merges_then_converts(tmp_path):
    """cli.merge(strata=True) merges the LoRA and converts to the trunk format in one run, in one command."""
    from qwen4_lora_merger import cli
    from qwen4_lora_merger.gguf import reader as gguf

    model = tmp_path / "model.gguf"
    lora = tmp_path / "lora.gguf"
    out = tmp_path / "trunk.gguf"
    _write_output_lora_model_and_lora(model, lora)

    # classify_lora reads the file: output.weight.lora_a marks it an output LoRA
    assert strata_convert is not None
    rc = cli.merge(str(model), str(lora), None, str(out), strata=True)
    assert rc == 0

    r = gguf.GGUFReader(str(out))
    names = [t.name for t in r.tensors]
    keys = {k for k in r.fields if not k.startswith("GGUF.")}
    # merge happened and convert produced a trunk: split.* gone, PLE table gone, MTP block gone, fused split
    assert not any(k.startswith("split.") for k in keys)
    assert "per_layer_token_embd.weight" not in names
    assert not any(n.startswith("blk.1.") for n in names)       # blk.1 is the MTP block
    assert "blk.0.attn_qkv.weight" in names and "blk.0.attn_gate.weight" in names
    meta = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    assert meta["qwen4exp.block_count"] == 1                     # trunk = 2 - 1
