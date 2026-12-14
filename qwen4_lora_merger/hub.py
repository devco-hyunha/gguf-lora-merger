"""qwen4_lora_merger/hub.py - download one model file from the Hugging Face hub into a local cache.

The CLI accepts a local path, a hub spec (`hf-repo:<file>` or `hf:<repo>/<file path>`), or a hub URL:
a direct file link (`https://huggingface.co/<repo>/resolve/main/<path>`) or a repository link
(`https://huggingface.co/<repo>`, which lists the repo's .gguf files for an interactive pick). This module
turns any of those into a cached local file using only the standard library (urllib), streaming the
download so a 12 GB model file never has to fit in memory. A finished file of the same size is reused; a
partial download lands as `<name>.part` and is renamed only when complete, so an interrupted download can
be resumed by starting over without ever leaving a half file at the final name.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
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


def parse_hub_link(url: str):
    """(repo, file path or None) for a huggingface.co URL, or None for anything else.

    Two link shapes are accepted; a query string such as ?download=true is ignored:
        https://huggingface.co/<owner>/<repo>/resolve/<branch>/<file path>  -> (repo, file path)
        https://huggingface.co/<owner>/<repo>                               -> (repo, None)
    Notes on the actual behaviour: the <branch> in the link is parsed but resolve() always downloads
    from main; a file path the hub does not have falls back to the interactive file-list pick; and
    /tree/... links are not accepted at all (they raise ValueError). A file path of None means
    "ask the hub for the file list later" (see resolve).
    """
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or parts.netloc.lower() != "huggingface.co":
        return None
    segs = [s for s in parts.path.split("/") if s]
    if len(segs) == 2:
        return "/".join(segs), None
    if len(segs) >= 3 and segs[2] == "resolve":
        # segs are <owner>/<repo>/resolve/<branch>/<path segments>: at least five for a file
        if len(segs) < 5:
            raise ValueError("hub link %r has /resolve/<branch> but no file path after it" % url)
        return "/".join(segs[:2]), urllib.parse.unquote("/".join(segs[4:]))
    raise ValueError("hub link %r is not a huggingface.co repository link or a /resolve/main/<file path> file link" % url)


def list_gguf_files(repo: str):
    """the .gguf file paths in a repo, via the hub tree API (standard library only).

    recursive=true so quantization subfolders (e.g. UD-IQ2_XXS/) are included, not just root files.
    """
    url = "%s/api/models/%s/tree/main?recursive=true" % (HUB_BASE, urllib.parse.quote(repo))
    try:
        with urllib.request.urlopen(url) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError("could not list the files of %s on the hub (%s)" % (repo, e)) from e
    if not isinstance(entries, list):
        raise RuntimeError("unexpected file list response for %s from the hub API" % repo)
    files = sorted(e["path"] for e in entries
                   if isinstance(e, dict) and e.get("type") == "file" and e.get("path", "").endswith(".gguf"))
    if not files:
        raise RuntimeError("the repo %s has no .gguf files on its main branch" % repo)
    return files


def _hub_file_exists(repo: str, file_path: str) -> bool:
    """whether the hub has this exact file path (a HEAD request; a missing file is just False)."""
    url = "%s/%s/resolve/main/%s" % (HUB_BASE, repo, urllib.parse.quote(file_path))
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status == 200
    except urllib.error.HTTPError:
        return False


def _pick_file(repo: str) -> str:
    """show the repo's .gguf files with numbers and return the chosen one (interactive only)."""
    if not sys.stdin.isatty():
        raise ValueError("%s is a repository link, not a file link; give a /resolve/main/<file path> link, "
                         "an hf-repo: spec, or run this from a terminal so the file list can be picked" % repo)
    files = list_gguf_files(repo)
    print("GGUF files in %s:" % repo)
    for i, f in enumerate(files, 1):
        print("  %d. %s" % (i, f))
    while True:
        try:
            choice = input("pick a file number [1-%d]: " % len(files)).strip()
            n = int(choice)
        except (EOFError, KeyboardInterrupt):
            raise ValueError("no file picked for %s" % repo)
        except ValueError:
            # not a number: ask again instead of guessing
            print("please enter a number from 1 to %d" % len(files))
            continue
        if 1 <= n <= len(files):
            return files[n - 1]
        print("please enter a number from 1 to %d" % len(files))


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
    """local path -> unchanged; hub spec or hub link -> downloaded cached file path (streamed, resumable)."""
    parsed = parse_model_spec(spec)
    if parsed is None:
        link = parse_hub_link(spec)
        if link is None:
            return spec
        parsed = link
    repo, file_path = parsed
    if file_path is None or not _hub_file_exists(repo, file_path):
        # no file path (repo link), or the path names something the hub does not have as a file:
        # list the repo's .gguf files and let the user pick one.
        # Note: the download below always uses the main branch; a link's <branch> is never used.
        file_path = _pick_file(repo)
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