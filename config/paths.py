"""Normalize untrusted path text and keep relative paths inside an allowed root."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import unquote


class PathValidationError(ValueError):
    """Raised when a configured or operator-supplied path is unsafe."""


def decode_path_text(value: str | Path) -> str:
    """Return a filesystem path string after rejecting NULs and decoding escapes.

    Percent-encoding is expanded so that values such as ``%2e%2e`` cannot hide a
    ``..`` segment from later normalization.  Decoding is repeated until the text
    is stable, with a small bound to avoid pathological inputs.
    """

    text = str(value)
    if "\x00" in text:
        raise PathValidationError("path contains a NUL byte")
    if not text:
        raise PathValidationError("path must be a non-empty string")

    decoded = text
    for _ in range(3):
        nxt = unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
        if "\x00" in decoded:
            raise PathValidationError("path contains a NUL byte")
    if not decoded:
        raise PathValidationError("path must be a non-empty string")
    return decoded


def normalize_path(value: str | Path, *, base: str | Path | None = None) -> Path:
    """Expand, optionally join to ``base``, and resolve the path with realpath."""

    decoded = decode_path_text(value)
    expanded = os.path.expanduser(decoded)
    if base is not None and not os.path.isabs(expanded):
        expanded = os.path.join(os.path.expanduser(str(base)), expanded)
    return Path(os.path.realpath(expanded))


def ensure_within_root(path: str | Path, root: str | Path) -> Path:
    """Return ``path`` after proving its real location stays inside ``root``.

    Normalization happens first so that ``..`` segments and symlink targets are
    visible.  The subsequent prefix check is the containment barrier.
    """

    normalized = os.path.realpath(os.path.expanduser(decode_path_text(path)))
    root_normalized = os.path.realpath(os.path.expanduser(decode_path_text(root)))
    prefix = root_normalized if root_normalized.endswith(os.sep) else root_normalized + os.sep
    if normalized != root_normalized and not normalized.startswith(prefix):
        raise PathValidationError("path escapes the allowed base directory")
    return Path(normalized)


def resolve_under_root(
    value: str | Path,
    root: str | Path,
    *,
    allow_absolute: bool = False,
) -> Path:
    """Resolve ``value`` and keep relative paths inside ``root``.

    Absolute operator paths stay allowed when ``allow_absolute`` is true, which
    preserves explicit ``WGLR_*`` and config overrides that point at external
    directories.  Relative values, including ``..`` and encoded traversal, must
    remain inside ``root``.
    """

    decoded = decode_path_text(value)
    expanded = os.path.expanduser(decoded)
    root_path = normalize_path(root)
    if os.path.isabs(expanded):
        resolved = Path(os.path.realpath(expanded))
        if allow_absolute:
            return resolved
        return ensure_within_root(resolved, root_path)
    joined = os.path.join(str(root_path), expanded)
    return ensure_within_root(joined, root_path)
