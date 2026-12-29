from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.loader import resolve_runtime_path, runtime_root, source_path_for_config
from config.paths import (
    PathValidationError,
    decode_path_text,
    ensure_within_root,
    resolve_under_root,
)
from parsers.common import DocumentParseError, safe_path
from parsers.html_parser import HTMLParser
from retrieval.errors import IndexCorruptionError
from retrieval.index_manager import IndexBuilder, IndexManager
from scripts.reprocess_data import clean_outputs


def test_decode_path_text_expands_encoded_traversal_and_rejects_nul():
    assert decode_path_text("%2e%2e/secret") == "../secret"
    assert decode_path_text("%252e%252e/secret") == "../secret"
    with pytest.raises(PathValidationError, match="NUL"):
        decode_path_text("safe\x00.txt")
    with pytest.raises(PathValidationError, match="NUL"):
        decode_path_text("safe%00.txt")


def test_relative_paths_cannot_escape_runtime_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "inside").mkdir()
    monkeypatch.setenv("WGLR_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("WGLR_INDEX_PATH", raising=False)

    assert resolve_runtime_path("inside") == (runtime / "inside").resolve()
    with pytest.raises(PathValidationError, match="escapes"):
        resolve_runtime_path("../outside")
    with pytest.raises(PathValidationError, match="escapes"):
        resolve_runtime_path("%2e%2e/outside")


def test_absolute_operator_overrides_remain_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runtime = tmp_path / "runtime"
    external = tmp_path / "external-sources"
    runtime.mkdir()
    external.mkdir()
    monkeypatch.setenv("WGLR_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("WGLR_SOURCE_PATH", str(external))

    with source_path_for_config("./data/fixtures/") as source:
        assert source == external.resolve()

    monkeypatch.setenv("WGLR_INDEX_PATH", str(tmp_path / "external-index"))
    assert resolve_runtime_path("./data/index/", env_var="WGLR_INDEX_PATH") == (
        tmp_path / "external-index"
    ).resolve()


def test_ensure_within_root_rejects_symlink_escape(tmp_path: Path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("nope", encoding="utf-8")
    (root / "link").symlink_to(outside)

    with pytest.raises(PathValidationError, match="escapes"):
        ensure_within_root(root / "link" / "secret.txt", root)


def test_safe_path_rejects_traversal_symlink_and_encoded_escape(tmp_path: Path):
    root = tmp_path / "sources"
    outside = tmp_path / "outside.html"
    root.mkdir()
    (root / "ok.html").write_text("<html><body><p>ok</p></body></html>", encoding="utf-8")
    outside.write_text("<html><body><p>outside</p></body></html>", encoding="utf-8")
    (root / "escape.html").symlink_to(outside)

    assert safe_path(root / "ok.html", root, (".html",)).name == "ok.html"
    with pytest.raises(DocumentParseError, match="escapes"):
        safe_path(root / ".." / "outside.html", root, (".html",))
    with pytest.raises(DocumentParseError, match="escapes"):
        safe_path(root / "escape.html", root, (".html",))
    with pytest.raises(DocumentParseError, match="escapes"):
        HTMLParser(allowed_root=root).parse("%2e%2e/outside.html")


def test_clean_outputs_refuses_to_delete_outside_project(tmp_path: Path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="inside the project"):
        clean_outputs(str(victim))
    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_manifest_symlink_cannot_escape_index(tmp_path: Path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "fixture.html").write_text(
        "<html><body><p>Permit applications require a written receipt.</p></body></html>",
        encoding="utf-8",
    )
    index = tmp_path / "index"
    IndexBuilder(sources, index).build()

    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    target = index / "documents.json"
    target.unlink()
    target.symlink_to(outside)

    manifest_path = index / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["documents.json"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(IndexCorruptionError, match="unsafe path"):
        IndexManager(index)


def test_resolve_under_root_allows_absolute_only_when_requested(tmp_path: Path):
    root = tmp_path / "root"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    assert resolve_under_root(other, root, allow_absolute=True) == other.resolve()
    with pytest.raises(PathValidationError, match="escapes"):
        resolve_under_root(other, root, allow_absolute=False)


def test_runtime_root_normalizes_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WGLR_RUNTIME_DIR", str(runtime / ".." / "runtime"))
    assert runtime_root() == runtime.resolve()
