"""qwen4_lora_merger/cli.py - the single entry point: pick a model, pick 1-2 LoRAs, get one merged GGUF.

    python -m qwen4_lora_merger merge --model <path|hub spec|hub link> --lora <path> [--lora2 <path>] --out <new.gguf>

The model is a local path, a hub spec (see hub.py), or a huggingface.co link (a direct file link or a
repository link whose .gguf files are listed for an interactive pick). Each LoRA file is classified by the
tensors it carries: `output.weight.lora_a` makes it an output LoRA (merge_output), `blk.*.weight.lora_a` an
attention LoRA (merge_attn). With two LoRAs the merges run one after the other; intermediate results go to
files inside a temporary folder and only the final result is written to --out, so the source model is never
overwritten. All refusals (missing alpha, unsupported output.weight type, out = source, ...) come from the
existing merge tools and write_guard; this module adds no new guard logic.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from qwen4_lora_merger import hub, merge_attn, merge_output, strata_convert
from qwen4_lora_merger.gguf import reader as gguf
from qwen4_lora_merger.write_guard import check_new_output_path, default_out_path


def classify_lora(path: str) -> str:
    """"output" or "attn", decided by the LoRA file's own tensor names."""
    r = gguf.GGUFReader(path)
    names = {t.name for t in r.tensors}
    if "output.weight.lora_a" in names:
        return "output"
    if any(n.startswith("blk.") and n.endswith(".weight.lora_a") for n in names):
        return "attn"
    raise ValueError("%s holds neither output.weight.lora_a nor blk.*.weight.lora_a; it is not a LoRA this tool merges" % path)


def count_tensors(path: str) -> int:
    return len(gguf.GGUFReader(path).tensors)


def _merge_one(kind: str, gguf_path: str, lora_path: str, out_path: str, strata: bool) -> None:
    """run one merge tool with a start/end progress line around it."""
    total = count_tensors(gguf_path)
    print("merging %s LoRA %s into %s (%d tensors in the file)" % (kind, lora_path, gguf_path, total))
    mode = merge_output.KEEP_ALL_METADATA if strata else merge_output.DROP_SPLIT_METADATA
    if kind == "output":
        merge_output.merge(gguf_path, lora_path, out_path, mode)
    else:
        merge_attn.merge(gguf_path, lora_path, out_path, mode)
    print("done: %d tensors written to %s" % (count_tensors(out_path), out_path))


def _merge_all(kinds, model_path: str, out: str, strata: bool) -> None:
    """merge 1-2 LoRAs in order, writing the final result to out. Intermediate steps use a temp folder."""
    if len(kinds) == 1:
        _merge_one(kinds[0][0], model_path, kinds[0][1], out, strata)
        return

    # two LoRAs: each step writes a fresh file inside a temporary folder; only the last step writes out
    tmp = tempfile.mkdtemp(prefix="qwen4_lora_merge_")
    try:
        current = model_path
        for i, (kind, lora_path) in enumerate(kinds):
            step_out = out if i == len(kinds) - 1 else "%s/step%d.gguf" % (tmp, i + 1)
            _merge_one(kind, current, lora_path, step_out, strata)
            current = step_out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def merge(model: str, lora: str, lora2: str | None, out: str | None, strata: bool = False) -> int:
    model_path = hub.resolve(model)
    # refuse before building an output name: a value that is neither a local file nor a hub spec would
    # otherwise produce a broken <name>-merged.gguf next to a path that is not a file
    if not Path(model_path).is_file():
        raise ValueError("the model path is not an existing file: %s" % model_path)
    # --out omitted: pick <stem>-merged.gguf next to the model, with a -<n> suffix if that name is taken
    if out is None:
        out = default_out_path(model_path)
        print("no --out given; writing to %s" % out)
    # --out must be a new path with respect to the original model too, not just each step's input
    check_new_output_path(out, model_path)
    # the LoRA inputs go through the same hub resolution as the model: a hub link or spec is
    # downloaded to the cache first, so classify_lora and the merge tools always see a local file
    lora = hub.resolve(lora)
    if lora2:
        lora2 = hub.resolve(lora2)
    kinds = [(classify_lora(lora), lora)]
    if lora2:
        kinds.append((classify_lora(lora2), lora2))

    if not strata:
        # plain merge: the merged file goes straight to --out
        _merge_all(kinds, model_path, out, strata)
        return 0

    # --strata: merge into a temp file, then convert that to the Strata trunk format and write --out.
    # The merged intermediate never shares a name with the source, so the source is never overwritten.
    tmp = tempfile.mkdtemp(prefix="qwen4_lora_merge_")
    try:
        merged = "%s/merged.gguf" % tmp
        _merge_all(kinds, model_path, merged, strata)
        print("converting to Strata trunk format: %s" % merged)
        rc = strata_convert.convert(merged, out)
        if rc != 0:
            print("strata conversion failed (exit %d); no output written, the source is untouched" % rc)
            return rc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m qwen4_lora_merger",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("merge", help="merge 1-2 LoRAs into one new GGUF")
    m.add_argument("--model", required=True, help="model GGUF: a local path, a hub spec (hf-repo:<repo>/<file> or "
                                                  "hf:<repo>/<file>), or a huggingface.co link (a file link, or a "
                                                  "repository link that lists its .gguf files to pick from)")
    m.add_argument("--lora", required=True, help="LoRA GGUF (output.weight or blk.*.attention LoRA)")
    m.add_argument("--lora2", help="second LoRA GGUF, merged after --lora")
    m.add_argument("--out", help="a new file; the source is never overwritten. "
                                 "Default: <model-stem>-merged.gguf, with a -<n> suffix if taken")
    m.add_argument("--strata", action="store_true",
                   help="Strata engine output: merge, then convert to the Strata trunk format (split fused tensors, "
                        "drop the MTP block and split.* keys, leave the PLE table out for --ple-gguf); "
                        "default is a single-file merge for llama.cpp-class engines")
    args = ap.parse_args(argv)
    if args.command == "merge":
        return merge(args.model, args.lora, args.lora2, args.out, args.strata)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())