"""Dataset archive (``.npz``): moved to :mod:`mesokit_schema.archive`.

This module re-exports it so existing imports keep working. The format is
unchanged (archive format v1, ``FORMAT = "databench-archive"``). New code
imports from ``mesokit_schema.archive``; a dataset folder (``dataset.npz`` +
``manifest.json``) opens with :func:`mesokit_schema.open_dataset`.
"""
from __future__ import annotations

from mesokit_schema.archive import (  # noqa: F401
    FORMAT,
    FORMAT_VERSION,
    FRAME_MEMBER,
    INLINE_MAX_BYTES,
    MANIFEST_MEMBER,
    ArchiveStore,
    LazyCell,
    _reopen_cell,
    archive_sha256,
    cell_shape,
    is_archive,
    open_store,
    read_archive,
    read_manifest,
    resolve,
    write_archive,
)

__all__ = [
    "FORMAT",
    "FORMAT_VERSION",
    "FRAME_MEMBER",
    "INLINE_MAX_BYTES",
    "MANIFEST_MEMBER",
    "ArchiveStore",
    "LazyCell",
    "archive_sha256",
    "cell_shape",
    "is_archive",
    "open_store",
    "read_archive",
    "read_manifest",
    "resolve",
    "write_archive",
]
