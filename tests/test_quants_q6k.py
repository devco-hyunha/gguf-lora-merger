"""tests/test_quants_q6k.py - proves quants.quantize(x, "Q6_K") is bit-identical to the C reference.

    python -m pytest tests/test_quants_q6k.py        run the comparison

The C reference lives in tests/q6k_ref/ (main.c is a verbatim copy of ggml-quants.c's
quantize_row_q6_K_ref and its dependencies; MIT, Copyright (c) 2023-2026 The ggml authors).
The test builds it with Visual Studio Build Tools 2022 when needed, feeds it fixed float32
inputs (random blocks plus edge cases) over stdin, and compares every output block byte for byte
with quants.quantize. A mismatch prints the first
bad block index, the byte offset inside that block, and both byte values.
Build policy: the exe is a build product, never committed. When no compiler exists the comparison
cannot run, so the test skips with the reason printed; skipping is not the normal outcome.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from qwen4_lora_merger import quants as SQ
from tests.q6k_ref import build as Q6K_BUILD

BS, TS = SQ.BLOCK["Q6_K"]          # 256 values in, 210 bytes out
SEED = 20261211                    # fixed so a failure is reproducible


def _reference_exe():
    """(exe path, None) when a build exists or can be made, (None, reason) when the compare must skip"""
    exe = Q6K_BUILD.EXE
    if exe.is_file():
        return exe, None
    return Q6K_BUILD.build()


def _c_bytes(exe: Path, values: np.ndarray) -> np.ndarray:
    """run the reference on (n, 256) float32 values -> (n, 210) uint8"""
    values = np.ascontiguousarray(values, dtype=np.float32)
    proc = subprocess.run([str(exe)], input=values.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("reference exited %d: %s" % (proc.returncode, proc.stderr.decode("utf-8", "replace")[:200]))
    out = np.frombuffer(proc.stdout, dtype=np.uint8)
    if len(out) % TS:
        raise RuntimeError("reference output %d bytes is not a multiple of %d" % (len(out), TS))
    return out.reshape(-1, TS)


def _cases() -> list[tuple[str, np.ndarray]]:
    """(name, (n, 256) float32 blocks): fixed random blocks plus the edge cases the doc's risks list"""
    rng = np.random.default_rng(SEED)
    cases: list[tuple[str, np.ndarray]] = [
        ("random", rng.normal(0.0, 0.02, size=(16, BS)).astype(np.float32)),
        ("random-wide", rng.normal(0.0, 1.0, size=(64, BS)).astype(np.float32)),
    ]

    def add(name: str, block: np.ndarray, n: int = 8):
        cases.append((name, np.tile(block.reshape(1, BS), (n, 1)).astype(np.float32)))

    add("all-zero", np.zeros(BS, dtype=np.float32))
    mixed = np.zeros(BS, dtype=np.float32)
    mixed[:16] = rng.normal(0.0, 0.02, size=16)          # sub-blocks 1..15 stay zero
    add("one-sub-block", mixed)
    mixed2 = np.zeros(BS, dtype=np.float32)
    mixed2[:32] = rng.normal(0.0, 0.02, size=32)         # exactly two live sub-blocks
    add("two-sub-blocks", mixed2)
    add("constant", np.full(BS, 0.5, dtype=np.float32))
    add("constant-negative", np.full(BS, -1.25, dtype=np.float32))
    add("big-magnitude", rng.uniform(-1e6, 1e6, size=BS).astype(np.float32))
    add("near-nearest-int-limit", rng.uniform(-4e6, 4e6, size=BS).astype(np.float32))
    add("tiny-1e-20", rng.normal(0.0, 1e-20, size=BS).astype(np.float32))
    add("below-group-eps", rng.normal(0.0, 1e-16, size=BS).astype(np.float32))
    add("at-group-eps", np.where(rng.random(BS) < 0.5, 1e-15, 0.0).astype(np.float32))
    add("fp16-subnormal", rng.normal(0.0, 1e-8, size=BS).astype(np.float32))
    # every sub-block built to sit right at a rounding boundary of iscale*x
    edge = rng.integers(-64, 64, size=BS).astype(np.float32) * np.float32(0.5)
    add("half-steps", edge)
    wide = rng.normal(0.0, 1.0, size=BS).astype(np.float32)
    wide[:128] *= 1e3                                   # two very different regimes inside one block
    add("mixed-scales-in-block", wide)
    return cases


class TestQ6KBitIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe, cls.why = _reference_exe()
        if cls.exe is None:
            raise unittest.SkipTest("C reference harness unavailable: %s" % cls.why)

    def test_every_case_matches_bit_for_bit(self):
        for name, values in _cases():
            with self.subTest(case=name):
                mine = SQ.quantize(values, "Q6_K")
                ref = _c_bytes(self.exe, values)
                self.assertEqual(mine.shape, ref.shape)
                self._first_mismatch(mine, ref, name)

    def _first_mismatch(self, mine: np.ndarray, ref: np.ndarray, name: str):
        diff = np.nonzero(mine != ref)
        if len(diff[0]) == 0:
            return
        blk, off = int(diff[0][0]), int(diff[1][0])
        self.fail("Q6_K mismatch in %r: block %d, byte offset %d (value index %d): "
                  "quants=0x%02X reference=0x%02X (%d differing bytes in this block)"
                  % (name, blk, off, blk * TS + off, mine[blk, off], ref[blk, off], int((mine[blk] != ref[blk]).sum())))


if __name__ == "__main__":
    if not sys.warnoptions:
        import warnings
        warnings.simplefilter("ignore")
    unittest.main(verbosity=2)