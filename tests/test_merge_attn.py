"""tests/test_merge_attn.py - the attention LoRA merge tool on small synthetic files (qwen4_lora_merger/merge_attn.py).

    python -m pytest tests/test_merge_attn.py

The fixture copies the real baguvics adapter's shape: one Q6_K tensor kept untouched (stand-in for
output.weight, which the tool must never modify) and four projection pairs - two rank-16 groups and two
rank-32 groups - with adapter.lora.alpha = 16.0, so the scales are 1.0 and 0.5 per tensor.
Checks: every non-target tensor is byte-identical, every metadata key stays, targets become exactly
quantize(dequantize(W) + (alpha / that tensor's own rank) * B @ A, "Q8_0") as Q8_0, and output.weight keeps Q6_K.
"""
from __future__ import annotations

import contextlib
import gc
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_lora_merger.gguf import reader as gguf
from qwen4_lora_merger import quants as SQ
from qwen4_lora_merger import merge_attn as MERGE

# Fixture geometry, mirroring the real adapter's two shapes: (in, rank) of A and (out, rank) of B.
GROUPS = [                                   # (base name, ne0 (input values), ne1 (output rows), rank)
    ("blk.0.attn_q", 256, 512, 16),         # rank-16 group, like blk.0.attn_q in the real file
    ("blk.1.ssm_out", 256, 512, 32),        # rank-32 group, like the real blk.1.ssm_out
    ("blk.2.attn_output", 512, 256, 16),   # a second rank-16 tensor with different ne0/ne1
    ("blk.3.attn_qkv_gate", 256, 256, 32), # a second rank-32 tensor
]
OUT_N, OUT_M = 512, 256                     # output.weight stand-in: (ne0 input values, ne1 output rows)
ALPHA = 16.0                                # the real adapter's alpha: rank-16 -> scale 1.0, rank-32 -> 0.5
SEED = 20261212


def write_model_fixture(path: Path) -> None:
    rng = np.random.default_rng(SEED)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("general.name", "fixture", gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.block_count", 4, gguf.GGUFValueType.UINT32)
    # the real file's value-type spread: BOOL arrays, UINT64 arrays, FLOAT64 scalars, STRING arrays -
    # the merge has to keep every kind identical, so the fixture carries every kind
    w.add_key_value("qwen4exp.attention.recurrent_layers", [True, False], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.BOOL)
    w.add_key_value("qwen4exp.ple.head_offsets", [0, 1024, 2048], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.rope.freq_base", 10000.0, gguf.GGUFValueType.FLOAT64)
    w.add_key_value("tokenizer.gguf.tokens", ["a", "b", "c"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    w.add_key_value("split.count", 1, gguf.GGUFValueType.UINT32)
    w.add_tensor("token_embd.weight", rng.normal(0.0, 0.02, size=(64, 256)).astype(np.float32))
    for base, ne0, ne1, _rank in GROUPS:
        w.add_tensor(base + ".weight", rng.normal(0.0, 0.02, size=(ne1, ne0)).astype(np.float32))
    # the real build's output layer is Q6_K: keep the type and shape, the tool must not change it
    w.add_tensor("output.weight", SQ.quantize(rng.normal(0.0, 0.02, size=(OUT_M, OUT_N)).astype(np.float32), "Q6_K"),
                 raw_dtype=gguf.GGMLQuantizationType.Q6_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_lora_fixture(path: Path) -> None:
    rng = np.random.default_rng(SEED + 1)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("general.type", "adapter", gguf.GGUFValueType.STRING)
    w.add_key_value("adapter.type", "lora", gguf.GGUFValueType.STRING)
    w.add_key_value("adapter.lora.alpha", ALPHA, gguf.GGUFValueType.FLOAT32)
    for base, ne0, ne1, rank in GROUPS:
        a = rng.normal(0.0, 0.05, size=(rank, ne0)).astype(np.float16)     # the adapter's own layout: (rank, ne0)
        b = rng.normal(0.0, 0.05, size=(ne1, rank)).astype(np.float16)     # (ne1, rank)
        w.add_tensor(base + ".weight.lora_a", a, raw_dtype=gguf.GGMLQuantizationType.F16)
        w.add_tensor(base + ".weight.lora_b", b, raw_dtype=gguf.GGMLQuantizationType.F16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def tensor_by_name(reader, name: str):
    return [t for t in reader.tensors if t.name == name][0]


class MergeFixture(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows keeps mapped files briefly (WinError 32)
        self.td = Path(self._td.name)
        self.src, self.lora, self.out = self.td / "model.gguf", self.td / "lora.gguf", self.td / "merged.gguf"
        write_model_fixture(self.src)
        write_lora_fixture(self.lora)

    def tearDown(self):
        gc.collect()
        self._td.cleanup()

    def run_tool(self):
        argv = sys.argv
        # --strata pins this tool-level run to the keep-everything behavior the existing checks assert
        sys.argv = ["qwen4_attn_lora_merge_gguf.py", "--gguf", str(self.src), "--lora", str(self.lora),
                    "--out", str(self.out), "--strata"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(MERGE.main(), 0)
        finally:
            sys.argv = argv

    def test_everything_but_the_targets_is_identical(self):
        self.run_tool()
        targets = {base + ".weight" for base, _, _, _ in GROUPS}
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        meta_out = {k: f.contents() for k, f in r_out.fields.items() if not k.startswith("GGUF.")}
        meta_src = {k: f.contents() for k, f in r_src.fields.items() if not k.startswith("GGUF.")}
        self.assertEqual(meta_out, meta_src)                              # every metadata key stays
        t_src = {t.name: t for t in r_src.tensors}
        t_out = {t.name: t for t in r_out.tensors}
        self.assertEqual(sorted(t_out), sorted(t_src))
        for name, t in t_src.items():
            if name in targets:
                continue
            with self.subTest(name):                                     # every other tensor is byte-identical
                self.assertEqual(t_out[name].tensor_type, t.tensor_type)
                self.assertEqual(list(t_out[name].shape), list(t.shape))
                np.testing.assert_array_equal(np.asarray(t_out[name].data), np.asarray(t.data))
        del r_src, r_out

    def test_targets_are_quantized_merge_with_per_tensor_scale(self):
        self.run_tool()
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        lora = gguf.GGUFReader(str(self.lora))
        scales = MERGE.lora_scales(lora)
        for base, _ne0, _ne1, rank in GROUPS:
            name = base + ".weight"
            with self.subTest(name):
                self.assertEqual(scales[base], ALPHA / rank)             # rank-16 -> 1.0, rank-32 -> 0.5, per tensor
                src_t, out_t = tensor_by_name(r_src, name), tensor_by_name(r_out, name)
                self.assertEqual(out_t.tensor_type, gguf.GGMLQuantizationType.Q8_0)   # saved as Q8_0
                self.assertEqual(list(out_t.shape), list(src_t.shape))               # same shape as the source
                a, b = MERGE.read_lora_pair(lora, base)
                w = MERGE.merged_weight(r_src, name, a, b, scales[base])
                np.testing.assert_array_equal(np.asarray(out_t.data), SQ.quantize(w, "Q8_0"))
                self.assertFalse(np.array_equal(np.asarray(out_t.data), np.asarray(src_t.data)))  # the values moved
        del r_src, r_out

    def test_scales_differ_between_rank_groups(self):
        # one shared scale for all tensors would be wrong: the two rank groups must get different ones
        scales = MERGE.lora_scales(gguf.GGUFReader(str(self.lora)))
        r16 = {scales[base] for base, _, _, rank in GROUPS if rank == 16}
        r32 = {scales[base] for base, _, _, rank in GROUPS if rank == 32}
        self.assertEqual(r16, {1.0})
        self.assertEqual(r32, {0.5})
        self.assertFalse(r16 == r32)

    def test_output_weight_stays_q6_k_untouched(self):
        self.run_tool()
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        src_out, out_out = tensor_by_name(r_src, "output.weight"), tensor_by_name(r_out, "output.weight")
        self.assertEqual(out_out.tensor_type, gguf.GGMLQuantizationType.Q6_K)      # keeps Q6_K (LPFchan fix stays)
        self.assertEqual(list(out_out.shape), list(src_out.shape))
        np.testing.assert_array_equal(np.asarray(out_out.data), np.asarray(src_out.data))  # byte-identical
        del r_src, r_out

    def test_refuses_overwrite_of_the_source(self):
        # --out may not be the source file itself
        src_reader = gguf.GGUFReader(str(self.src))
        with self.assertRaises(ValueError):
            MERGE.write_merged(str(self.src), str(self.src), src_reader, {"output.weight": np.zeros((1, 1), np.uint8)})

    def test_drop_split_mode_removes_only_split_keys(self):
        # default CLI mode: split.* keys are dropped, every other metadata key is identical to the source
        MERGE.merge(str(self.src), str(self.lora), str(self.out), MERGE.DROP_SPLIT_METADATA)
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        meta_out = {k: f.contents() for k, f in r_out.fields.items() if not k.startswith("GGUF.")}
        meta_src = {k: f.contents() for k, f in r_src.fields.items()
                    if not k.startswith("GGUF.") and not k.startswith("split.")}
        self.assertEqual(meta_out, meta_src)                              # all non-split keys stay identical
        self.assertIn("split.count", {k for k in r_src.fields if not k.startswith("GGUF.")})  # fixture had it
        self.assertFalse([k for k in meta_out if k.startswith("split.")])  # no split.* key in the output

    def test_keep_all_mode_is_the_default_and_keeps_split(self):
        # --strata mode: every metadata key of the source, split.* included, stays
        MERGE.merge(str(self.src), str(self.lora), str(self.out), MERGE.KEEP_ALL_METADATA)
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        meta_out = {k: f.contents() for k, f in r_out.fields.items() if not k.startswith("GGUF.")}
        meta_src = {k: f.contents() for k, f in r_src.fields.items() if not k.startswith("GGUF.")}
        self.assertEqual(meta_out, meta_src)                              # every key stays, split.* included
        self.assertEqual(meta_out["split.count"], meta_src["split.count"])

    def test_refuses_missing_alpha_and_absent_target(self):
        lora_no_alpha = self.td / "no-alpha.gguf"
        write_lora_fixture(lora_no_alpha)
        r = gguf.GGUFReader(str(lora_no_alpha))
        r.fields.pop("adapter.lora.alpha", None)
        with self.assertRaises(ValueError):
            MERGE.lora_scales(r)                                        # no alpha key: the scale is unknown
        # a target the model file does not have: the tool refuses instead of a partial merge
        # (fixture without the blk.1.ssm_out pair: its model file lacks blk.1.ssm_out.weight)
        rng = np.random.default_rng(SEED)
        model_no_target = self.td / "no-target.gguf"
        w = gguf.GGUFWriter(str(model_no_target), arch="qwen4exp")
        w.add_key_value("general.name", "fixture-no-target", gguf.GGUFValueType.STRING)
        w.add_tensor("blk.0.attn_q.weight", rng.normal(0.0, 0.02, size=(512, 256)).astype(np.float32))
        w.add_tensor("blk.2.attn_output.weight", rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32))
        w.add_tensor("blk.3.attn_qkv_gate.weight", rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        with self.assertRaises(ValueError):
            MERGE.merge(str(model_no_target), str(self.lora), str(self.out))

    def test_refuses_lora_shapes_that_do_not_fit(self):
        src_reader = gguf.GGUFReader(str(self.src))
        a = np.zeros((16, 256 + 32), np.float32)          # more input values than the tensor has
        b = np.zeros((512, 16), np.float32)
        with self.assertRaises(ValueError):
            MERGE.merged_weight(src_reader, "blk.0.attn_q.weight", a, b, 1.0)

    def test_refuses_a_tensor_outside_the_pair_naming(self):
        # a tensor whose name does not end in .weight.lora_a/.lora_b is not a LoRA pair: refuse the file
        broken = self.td / "broken-name.gguf"
        rng = np.random.default_rng(SEED + 2)
        w = gguf.GGUFWriter(str(broken), arch="qwen4exp")
        w.add_key_value("adapter.lora.alpha", ALPHA, gguf.GGUFValueType.FLOAT32)
        w.add_tensor("blk.0.attn_q.weight.lora_a", rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float16),
                     raw_dtype=gguf.GGMLQuantizationType.F16)
        w.add_tensor("blk.0.foo.weight", rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float16),
                     raw_dtype=gguf.GGMLQuantizationType.F16)   # outside the .weight.lora_a/b naming
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        with self.assertRaises(ValueError):
            MERGE.lora_scales(gguf.GGUFReader(str(broken)))

    def test_refuses_a_lora_missing_one_half_of_a_pair(self):
        # a file with only .lora_b (or only .lora_a) for a base name is broken: refuse it, name both sides
        for drop, keep in (("lora_a", "lora_b"), ("lora_b", "lora_a")):
            with self.subTest(missing=drop):
                broken = self.td / ("no-%s.gguf" % drop)
                rng = np.random.default_rng(SEED + 3)
                w = gguf.GGUFWriter(str(broken), arch="qwen4exp")
                w.add_key_value("adapter.lora.alpha", ALPHA, gguf.GGUFValueType.FLOAT32)
                w.add_tensor("blk.0.attn_q.weight." + keep, rng.normal(0.0, 0.05, size=(16, 256)).astype(np.float16),
                             raw_dtype=gguf.GGMLQuantizationType.F16)   # the lone half, no partner
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                with self.assertRaises(ValueError):
                    MERGE.lora_scales(gguf.GGUFReader(str(broken)))


if __name__ == "__main__":
    unittest.main(verbosity=2)