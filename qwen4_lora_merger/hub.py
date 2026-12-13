"""qwen4_lora_merger/hub.py - download one model file from the Hugging Face hub into a local cache.

The CLI accepts a local path or a hub spec (`hf-repo:<file>` or `hf:<repo>/<file path>`). This module turns
a hub spec into a cached local file using only the standard library (urllib), streaming the download so a
12 GB model file never has to fit in memory. A finished file of the same size is reused; a partial download
lands as `<name>.part` and is renamed only when complete, so an interrupted download can be resumed by
starting over without ever leaving a half file at the final name.
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request
from pathlib import Path

HUB_BASE = "https://huggingface.co"
CACHE_ENV = "GGUF_LORA_MERGER_CACHE"
CHUNK = 1024 * 1024            # 1 MB per read: bounds memory, keeps the progress counter responsive


def parse_model_spec(spec: str):
    """(repo, file path) for a hub spec, or None for a local path.

    Two spellings are accepted so both common notations work:
        hf-repo:<repo>/<file path>   and   hf:<repo>/<file path>
    Example: `hf-repo:unsloth/Qwen4-35B-A3B-GGUF/model-00001-of-00002.gguf`
             -> ("unsloth/Qwen4-35B-A3B-GGUF", "model-00001-of-00002.gguf")
    """
    for prefix in ("hf-repo:", "hf:"):
        if spec.startswith(prefix):
            # a hub repo always has two path segments (owner/name); the rest is the file path
            parts = spec[len(prefix):].split("/", 2)
            if len(parts) != 3 or not all(parts):
                raise ValueError("hub spec %r needs <owner>/<repo>/<file path> after the %r prefix" % (spec, prefix))
            return parts[0] + "/" + parts[1], parts[2]
    return None


def cache_dir() -> Path:
    """where downloads live: GGUF_LORA_MERGER_CACHE, else .cache/ under the repo root, else LOCALAPPDATA."""
    env = os.environ.get(CACHE_ENV)
    if env:
        return Path(env)
    # the repo root is two levels up from this file (qwen4_lora_merger/hub.py -> package -> repo)
    repo_cache = Path(__file__).resolve().parent.parent / ".cache"
    try:
        repo_cache.mkdir(parents=True, exist_ok=True)
        return repo_cache
    except OSError:
        # a read-only or unusual checkout: fall back to the per-user cache
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / "gguf-lora-merger" / "cache"
        raise


def resolve(spec: str) -> str:
    """local path -> unchanged; hub spec -> downloaded cached file path (streamed, resumable)."""
    parsed = parse_model_spec(spec)
    if parsed is None:
        return spec
    repo, file_path = parsed
    # the repo name and the file's subfolder both become one flat directory under the cache root
    dest_dir = cache_dir() / repo.replace("/", "__")
    dest = dest_dir / file_path.replace("/", "__")
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = "%s/%s/resolve/main/%s" % (HUB_BASE, repo, urllib.parse.quote(file_path))
    print("downloading %s" % url)
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        if dest.exists():
            if total and dest.stat().st_size == total:
                print("cache hit: %s (%.2f GB)" % (dest, dest.stat().st_size / 1e9))
                return str(dest)
            print("cached file has the wrong size, downloading again")
        part = dest.with_suffix(dest.suffix + ".part")
        got = 0
        with open(part, "wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    print("\r%.2f GB / %.2f GB" % (got / 1e9, total / 1e9), end="", flush=True)
                else:
                    print("\r%.2f GB downloaded" % (got / 1e9), end="", flush=True)
        if total:
            print()
        if got != total:
            raise RuntimeError("download ended at %d bytes, expected %d; kept the partial file at %s" % (got, total, part))
        part.rename(dest)
    return str(dest)