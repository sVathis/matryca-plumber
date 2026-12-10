"""One bounded, identity-checked read of a regular file inside the graph.

The graph can be edited by Logseq or replaced by a sync client at any moment.
A size taken from a directory scan says nothing about the file that is opened
a moment later, so the limit, the file type and the identity are all checked on
the open descriptor, and the bytes are accepted only if the file was the same
before and after they were read.

``StatHint`` is a cache hint and nothing more: it lets the index skip files
that look untouched. The revision of a document is the SHA-256 of the bytes
that were read, never the hint.
"""

from __future__ import annotations

import os
import stat as stat_module
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from ..path_sandbox import PathTraversalSecurityError, assert_path_within_graph

MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
READ_ATTEMPTS = 3
_CHUNK = 1024 * 1024

# Reasons a document can be unavailable. They are part of the tool contract.
TOO_LARGE = "too_large"
NOT_REGULAR = "not_a_regular_file"
OUTSIDE_GRAPH = "outside_graph"
READ_FAILED = "read_failed"
UNSTABLE = "changed_during_read"

StatHint = tuple[int, int, int, int, int]


def stat_hint(info: os.stat_result) -> StatHint:
    """Device, inode, size, mtime and ctime: enough to notice almost every change.

    On POSIX the ctime moves on every content change, rename or ``utime`` call
    and cannot be set back, so a same-size replacement with a restored mtime is
    still noticed. Where ctime is a creation time (Windows) an in-place rewrite
    of equal size that also restores the mtime is not; ``GraphIndex.refresh``
    with ``verify=True`` re-reads every file for that case.
    """
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class DocumentReadError(Exception):
    """The file could not be read as one stable, bounded, regular file."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class DocumentBytes:
    """Bytes of one file and the metadata of exactly that revision."""

    data: bytes
    hint: StatHint
    mtime_ns: int


def _same_file(a: os.stat_result, b: os.stat_result, *, same_call: bool = True) -> bool:
    """Whether two stat results describe one unchanged file.

    ``same_call=False`` compares a descriptor stat with a path stat. On Windows
    those can report device and file index in different widths, so only size and
    mtime are compared there.
    """
    if (a.st_size, a.st_mtime_ns) != (b.st_size, b.st_mtime_ns):
        return False
    if not same_call and os.name == "nt":
        return True
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _read_once(path: Path, root: Path, max_bytes: int) -> DocumentBytes:
    try:
        assert_path_within_graph(path, root)
    except PathTraversalSecurityError as exc:
        raise DocumentReadError(OUTSIDE_GRAPH) from exc
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        # A path swapped for a FIFO must not block the whole server on open.
        | getattr(os, "O_NONBLOCK", 0)
    )
    descriptor = -1
    try:
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        if not stat_module.S_ISREG(opened.st_mode):
            raise DocumentReadError(NOT_REGULAR)
        if opened.st_size > max_bytes:
            raise DocumentReadError(TOO_LARGE)
        chunks: list[bytes] = []
        total = 0
        # Read at most one byte past the ceiling: growth after the size check is
        # detected without ever holding more than the ceiling plus one chunk.
        while total <= max_bytes:
            chunk = os.read(descriptor, min(_CHUNK, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_bytes:
            raise DocumentReadError(TOO_LARGE)
        finished = os.fstat(descriptor)
    except DocumentReadError:
        raise
    except OSError as exc:
        raise DocumentReadError(READ_FAILED) from exc
    finally:
        if descriptor >= 0:
            with suppress(OSError):
                os.close(descriptor)
    data = b"".join(chunks)
    if not _same_file(opened, finished) or len(data) != finished.st_size:
        raise DocumentReadError(UNSTABLE)
    # The name must still lead to the file that was read, and still inside the graph.
    try:
        current = os.lstat(path)
        assert_path_within_graph(path, root)
    except PathTraversalSecurityError as exc:
        raise DocumentReadError(OUTSIDE_GRAPH) from exc
    except OSError as exc:
        raise DocumentReadError(UNSTABLE) from exc
    if not stat_module.S_ISREG(current.st_mode):
        raise DocumentReadError(NOT_REGULAR)
    if not _same_file(finished, current, same_call=False):
        raise DocumentReadError(UNSTABLE)
    return DocumentBytes(data=data, hint=stat_hint(current), mtime_ns=current.st_mtime_ns)


def read_document_bytes(
    path: Path, root: Path, *, max_bytes: int = MAX_DOCUMENT_BYTES, attempts: int = READ_ATTEMPTS
) -> DocumentBytes:
    """Read ``path`` as one stable revision of at most ``max_bytes`` bytes.

    Raises :class:`DocumentReadError` with a stable reason. A file that keeps
    changing while it is read is retried ``attempts`` times and then reported as
    ``changed_during_read``; nothing is returned for it.
    """
    last = UNSTABLE
    for _ in range(max(attempts, 1)):
        try:
            return _read_once(path, root, max_bytes)
        except DocumentReadError as exc:
            if exc.reason != UNSTABLE:
                raise
            last = exc.reason
    raise DocumentReadError(last)


__all__ = [
    "MAX_DOCUMENT_BYTES",
    "NOT_REGULAR",
    "OUTSIDE_GRAPH",
    "READ_FAILED",
    "TOO_LARGE",
    "UNSTABLE",
    "DocumentBytes",
    "DocumentReadError",
    "StatHint",
    "read_document_bytes",
    "stat_hint",
]
