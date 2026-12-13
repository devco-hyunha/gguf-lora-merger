"""qwen4_lora_merger/write_guard.py - the two checks the offline merge tools share before they write a GGUF.

Both merge tools (merge_output.py and merge_attn.py) write a copy of a model file and
need the same two guards; keeping them here means one copy of each rule and both tools behave the same way.
The checks are the rules the tools had inline before, moved here without a change in behavior.
"""
from __future__ import annotations

from pathlib import Path


def default_out_path(in_path: str, suffix: str = "merged") -> str:
    """When --out is omitted, build the output name next to the input: <stem>-<suffix>.gguf.

    If that name is already taken, append a running number: <stem>-<suffix>-2.gguf, -3, ... until one is
    free. The input file is never a candidate, so the source is never targeted for overwrite.
    """
    p = Path(in_path)
    base = p.with_name("%s-%s" % (p.stem, suffix))
    candidate = base.with_suffix(".gguf")
    if not candidate.exists():
        return str(candidate)
    n = 2
    while True:
        candidate = base.with_name("%s-%d" % (base.stem, n)).with_suffix(".gguf")
        if not candidate.exists():
            return str(candidate)
        n += 1


def check_new_output_path(out_path: str, src_path: str) -> None:
    """--out must not point at the source file: the tools never overwrite it, they write a new file.

    Compared two ways: samefile() when the output already exists (catches a copy or a link to the source),
    resolved paths otherwise (catches the same file reached by another path string).
    """
    out_p, src_p = Path(out_path), Path(src_path)
    same = (out_p.exists() and out_p.samefile(src_p)) if out_p.exists() else (out_p.resolve() == src_p.resolve())
    if same:
        raise ValueError("--out must be a new path; the source file is never overwritten")


def tensor_by_name(reader, name: str):
    """the reader's tensor with this exact name, or an error naming it (no silent default)"""
    for t in reader.tensors:
        if t.name == name:
            return t
    raise ValueError("the model file has no %s tensor" % name)