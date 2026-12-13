"""tests/test_merge_output.py - the LoRA merge tool on a small synthetic file (qwen4_lora_merger/merge_output.py).

    python -m pytest tests/test_merge_output.py

A tiny model GGUF (qwen4exp metadata, F32 tensors, one Q6_K output.weight) and a tiny LoRA GGUF
(output.weight.lora_a / lora_b in F16, adapter.lora.alpha = rank) are built inside the test's own temp folder.
The test checks the AC: every tensor but output.weight is byte-identical, every metadata key is identical,
output.weight stays Q6_K with its shape, and its values equal quantize(dequantized W + B @ A) exactly.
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
from qwen4_lora_merger import merge_output as MERGE

# The synthetic geometry: output.weight is (ne0=256 input values, ne1=512 output rows); the LoRA has rank 8.
NE0, NE1, RANK = 256, 512, 8
ALPHA = float(RANK)                   # alpha = rank, so the effective scale is 1.0 (as in LPFchan's adapter)
SEED = 20261211


def write_model_fixture(path: Path) -> None:
    rng = np.random.default_rng(SEED)
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("general.name", "fixture", gguf.GGUFValueType.STRING)
    w.add_key_value("qwen4exp.block_count", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.embedding_length", NE0, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.compress_ratios", [4], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
    # the real file's value-type spread (qwen4_gguf_meta.py): BOOL arrays, UINT64 arrays, FLOAT64 scalars,
    # STRING arrays - AC2 has to keep every kind identical, so the fixture carries every kind
    w.add_key_value("qwen4exp.attention.recurrent_layers", [True, False], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.BOOL)
    w.add_key_value("qwen4exp.ple.head_offsets", [0, 1024, 2048], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
    w.add_key_value("qwen4exp.rope.freq_base", 10000.0, gguf.GGUFValueType.FLOAT64)
    w.add_key_value("tokenizer.gguf.tokens", ["a", "b", "c"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
    w.add_key_value("split.count", 1, gguf.GGUFValueType.UINT32)
    w.add_tensor("token_embd.weight", rng.normal(0.0, 0.02, size=(64, NE0)).astype(np.float32))
    w.add_tensor("blk.0.attn_q.weight", rng.normal(0.0, 0.02, size=(RANK, NE0)).astype(np.float32))
    # the real build's output layer is Q6_K: keep the type, with the same (ne0, ne1) shape
    out = rng.normal(0.0, 0.02, size=(NE1, NE0)).astype(np.float32)
    w.add_tensor("output.weight", SQ.quantize(out, "Q6_K"), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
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
    a = rng.normal(0.0, 0.05, size=(RANK, NE0)).astype(np.float16)     # the adapter's own layout: (rank, ne0)
    b = rng.normal(0.0, 0.05, size=(NE1, RANK)).astype(np.float16)     # (ne1, rank)
    w.add_tensor(MERGE.LORA_A, a, raw_dtype=gguf.GGMLQuantizationType.F16)
    w.add_tensor(MERGE.LORA_B, b, raw_dtype=gguf.GGMLQuantizationType.F16)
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
        sys.argv = ["qwen4_lora_merge_gguf.py", "--gguf", str(self.src), "--lora", str(self.lora),
                    "--out", str(self.out), "--strata"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(MERGE.main(), 0)
        finally:
            sys.argv = argv

    def test_everything_but_output_weight_is_identical(self):
        self.run_tool()
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        meta_out = {k: f.contents() for k, f in r_out.fields.items() if not k.startswith("GGUF.")}
        meta_src = {k: f.contents() for k, f in r_src.fields.items() if not k.startswith("GGUF.")}
        self.assertEqual(meta_out, meta_src)                              # AC2: every metadata key stays
        t_src = {t.name: t for t in r_src.tensors}
        t_out = {t.name: t for t in r_out.tensors}
        self.assertEqual(sorted(t_out), sorted(t_src))
        for name, t in t_src.items():
            if name == "output.weight":
                continue
            with self.subTest(name):                                     # AC2: every other tensor is byte-identical
                self.assertEqual(t_out[name].tensor_type, t.tensor_type)
                self.assertEqual(list(t_out[name].shape), list(t.shape))
                np.testing.assert_array_equal(np.asarray(t_out[name].data), np.asarray(t.data))
        del r_src, r_out

    def test_output_weight_type_shape_and_values(self):
        self.run_tool()
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        src_out, out_out = tensor_by_name(r_src, "output.weight"), tensor_by_name(r_out, "output.weight")
        self.assertEqual(out_out.tensor_type, gguf.GGMLQuantizationType.Q6_K)      # AC3: the type stays
        self.assertEqual(list(out_out.shape), list(src_out.shape))                # AC3: the shape stays
        # AC2/4: the new values are quantize(dequantized W + B @ A), exactly
        a, b, scale = MERGE.read_lora(gguf.GGUFReader(str(self.lora)))
        self.assertEqual(scale, 1.0)
        expected = SQ.quantize(MERGE.merged_weight(r_src, a, b, scale), "Q6_K")
        np.testing.assert_array_equal(np.asarray(out_out.data), expected)
        # and the values really moved: the output is not the source's bytes
        self.assertFalse(np.array_equal(np.asarray(out_out.data), np.asarray(src_out.data)))
        del r_src, r_out

    def test_refuses_overwrite_of_the_source(self):
        # --out may not be the source file itself
        src_reader = gguf.GGUFReader(str(self.src))
        with self.assertRaises(ValueError):
            MERGE.write_merged(str(self.src), str(self.src), src_reader, np.zeros((1, 1), np.uint8))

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

    def test_default_metadata_mode_keeps_current_behavior(self):
        # existing callers use the default: unchanged behavior keeps every metadata key
        MERGE.merge(str(self.src), str(self.lora), str(self.out))
        r_src, r_out = gguf.GGUFReader(str(self.src)), gguf.GGUFReader(str(self.out))
        meta_out = {k: f.contents() for k, f in r_out.fields.items() if not k.startswith("GGUF.")}
        meta_src = {k: f.contents() for k, f in r_src.fields.items() if not k.startswith("GGUF.")}
        self.assertEqual(meta_out, meta_src)

    def test_refuses_wrong_shapes_and_missing_alpha(self):
        src_reader = gguf.GGUFReader(str(self.src))
        a = np.zeros((RANK, NE0), np.float32)
        b = np.zeros((NE1 + 32, RANK), np.float32)              # more rows than output.weight has
        with self.assertRaises(ValueError):
            MERGE.merged_weight(src_reader, a, b, 1.0)
        lora_no_alpha = self.td / "no-alpha.gguf"
        write_lora_fixture(lora_no_alpha)
        r = gguf.GGUFReader(str(lora_no_alpha))
        r.fields.pop("adapter.lora.alpha", None)
        with self.assertRaises(ValueError):
            MERGE.read_lora(r)


if __name__ == "__main__":
    unittest.main(verbosity=2)