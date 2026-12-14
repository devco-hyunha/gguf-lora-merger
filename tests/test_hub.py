"""tests/test_hub.py - tests for hub link parsing and repository file picking."""
from __future__ import annotations

import io
import json

import pytest

from qwen4_lora_merger import hub


def test_parse_direct_file_link():
    """A /resolve/main/<path> link gives (repo, file path); the query string is ignored."""
    repo, file_path = hub.parse_hub_link(
        "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/model-00001-of-00002.gguf?download=true")
    assert (repo, file_path) == ("unsloth/Qwen4-35B-A3B-GGUF", "model-00001-of-00002.gguf")


def test_parse_direct_file_link_without_query():
    """The same link shape works without a query string, and keeps subfolder paths."""
    repo, file_path = hub.parse_hub_link(
        "https://huggingface.co/ISTA-DASLab/GSQ-RCO-GGUF/resolve/main/q4/model.gguf")
    assert (repo, file_path) == ("ISTA-DASLab/GSQ-RCO-GGUF", "q4/model.gguf")


def test_parse_repository_link():
    """A plain repository link gives the repo and no file path."""
    assert hub.parse_hub_link("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF") == \
        ("unsloth/Qwen4-35B-A3B-GGUF", None)


def test_non_hub_values_are_not_links():
    """Local paths, other hosts, and hf: specs are not hub links."""
    assert hub.parse_hub_link("C:\\models\\model.gguf") is None
    assert hub.parse_hub_link("model.gguf") is None
    assert hub.parse_hub_link("https://example.com/owner/repo") is None
    # the hf-repo spelling stays with parse_model_spec, not the link parser
    assert hub.parse_hub_link("hf-repo:owner/repo/file.gguf") is None


def test_parse_model_spec_regression():
    """The existing hf-repo:/hf: specs still parse the same way."""
    assert hub.parse_model_spec("hf-repo:unsloth/Qwen4-35B-A3B-GGUF/model-00001-of-00002.gguf") == \
        ("unsloth/Qwen4-35B-A3B-GGUF", "model-00001-of-00002.gguf")
    assert hub.parse_model_spec("hf:owner/repo/file.gguf") == ("owner/repo", "file.gguf")
    assert hub.parse_model_spec("C:\\models\\model.gguf") is None


def test_bare_resolve_link_is_rejected():
    """/resolve/<branch> without a file path is an error, not a silent repo fallback."""
    with pytest.raises(ValueError):
        hub.parse_hub_link("https://huggingface.co/owner/repo/resolve/main")


class _FakeResponse:
    """minimal context-managed stand-in for the urlopen response object."""

    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


def test_list_gguf_files_filters_and_sorts(monkeypatch):
    """only .gguf files from the tree API come back, sorted, non-files filtered out."""
    payload = json.dumps([
        {"type": "directory", "path": "q4"},
        {"type": "file", "path": "b.gguf"},
        {"type": "file", "path": "a.gguf"},
        {"type": "file", "path": "notes.md"},
    ]).encode("utf-8")
    urls = []

    def fake_urlopen(url):
        urls.append(url)
        return _FakeResponse(payload)

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)
    assert hub.list_gguf_files("owner/repo") == ["a.gguf", "b.gguf"]
    # recursive=true so subfolder files (quantization dirs) are listed too
    assert urls == ["https://huggingface.co/api/models/owner/repo/tree/main?recursive=true"]


def test_list_gguf_files_without_gguf_errors(monkeypatch):
    """a repo with no .gguf files raises a clear error instead of an empty list."""
    payload = json.dumps([{"type": "file", "path": "notes.md"}]).encode("utf-8")
    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda url: _FakeResponse(payload))
    with pytest.raises(RuntimeError):
        hub.list_gguf_files("owner/repo")


def test_repository_link_requires_interactive_terminal(monkeypatch):
    """a repository link in a non-interactive run fails with a clear error, no download."""
    monkeypatch.setattr(hub.sys.stdin, "isatty", lambda: False)
    with pytest.raises(ValueError):
        hub.resolve("https://huggingface.co/owner/repo")


def test_repository_link_picks_numbered_file(monkeypatch):
    """an interactive repository link lists the files and downloads the chosen one's cached path."""
    calls = []

    def fake_urlopen(url):
        calls.append(url)
        return _FakeResponse(json.dumps(
            [{"type": "file", "path": "a.gguf"}, {"type": "file", "path": "b.gguf"}]).encode("utf-8"))

    monkeypatch.setattr(hub.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "2")
    monkeypatch.setattr(hub.urllib.request, "urlopen",
                        _PickOnly(fake_urlopen))
    monkeypatch.setattr(hub, "cache_dir", lambda: _FakeCacheDir())
    # the download itself is out of scope here: stop right after the pick with a size mismatch sentinel
    with pytest.raises(_PickDone):
        hub.resolve("https://huggingface.co/owner/repo")
    assert calls == ["https://huggingface.co/api/models/owner/repo/tree/main?recursive=true"]


class _FakeCacheDir:
    """tmp-free stand-in: only / and .replace/mkdir are needed up to the download step."""

    def __truediv__(self, other):
        return _FakeCachePath(str(other))


class _FakeCachePath:
    def __init__(self, name):
        self.name = name
        self.suffix = ""

    def __truediv__(self, other):
        return _FakeCachePath(self.name + "/" + str(other))

    def mkdir(self, **kwargs):
        pass

    def with_suffix(self, suffix):
        return _FakeCachePath(self.name + suffix)


class _PickDone(Exception):
    """raised by the fake urlopen when the download starts: proves the pick reached the download step."""


class _PickOnly:
    """wraps the tree-API fake; the second call (the download) raises _PickDone."""

    def __init__(self, tree_fake):
        self.tree_fake = tree_fake
        self.n = 0

    def __call__(self, url):
        self.n += 1
        if self.n == 1:
            return self.tree_fake(url)
        raise _PickDone