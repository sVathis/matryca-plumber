"""One bounded, identity-checked read of a regular file inside the graph.

The graph can be edited by Logseq or replaced by a sync client at any moment.
A size taken from a directory scan says nothing about the file that is opened
a moment later, so the limit, the file type and the identity are all checked on
the open descriptor, and the bytes are accepted only if the file was the same
before and after they were read.

``StatHint`` is a cache hint and nothing more: it lets the index skip files
that look untouched. The revision of a document is the SHA-256 of the bytes
that were read, never the hint. The hint that is returned is taken from the
descriptor the bytes came from, so it can only ever describe those bytes: a
later change to the file gives a different hint and the file is read again.
"""

from __future__ import annotations

import errno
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
SYMLINK_IN_PATH = "symlink_in_path"
READ_FAILED = "read_failed"
UNSTABLE = "changed_during_read"

# On POSIX the ctime is the time of the last change to content or metadata and
# cannot be set by a program. On Windows it is the creation time.
CTIME_IS_CHANGE_TIME = os.name != "nt"
# Whether a file can be opened one path component at a time, relative to an open
# directory, without following a symbolic link at any step.
_WALK_BY_DESCRIPTOR = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)
# Whether a stat of a descriptor and a stat of a path report identical fields.
_DESCRIPTOR_STAT_MATCHES_PATH_STAT = os.name != "nt"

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


def _same_file(a: os.stat_result, b: os.stat_result, *, across_calls: bool = False) -> bool:
    """Whether two stat results describe one file that did not change in between.

    Size, mtime, device and inode are compared, and the ctime wherever it is a
    change time: a writer can put an old mtime back, but not an old ctime.

    ``across_calls`` compares a descriptor stat with a path stat. On Windows
    those can report device and file index in different widths, so only size and
    mtime are compared there.
    """
    if (a.st_size, a.st_mtime_ns) != (b.st_size, b.st_mtime_ns):
        return False
    if across_calls and not _DESCRIPTOR_STAT_MATCHES_PATH_STAT:
        return True
    if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
        return False
    return not CTIME_IS_CHANGE_TIME or a.st_ctime_ns == b.st_ctime_ns


def _file_flags() -> int:
    return (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        # A path swapped for a FIFO must not block the whole server on open.
        | getattr(os, "O_NONBLOCK", 0)
    )


def _open_beneath(root: Path, path: Path) -> tuple[int, int, str]:
    """Open ``path`` by walking down from ``root`` without following any link.

    Returns the file descriptor, the descriptor of its directory and its name in
    that directory. A symbolic link anywhere below ``root`` makes the open fail,
    so a directory swapped for a link while the server runs cannot redirect the
    read outside the graph.
    """
    try:
        parts = path.relative_to(root).parts
    except ValueError as exc:
        raise DocumentReadError(OUTSIDE_GRAPH) from exc
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise DocumentReadError(OUTSIDE_GRAPH)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
    directory = os.open(root, directory_flags)
    try:
        for name in parts[:-1]:
            deeper = os.open(name, directory_flags | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = deeper
        return os.open(parts[-1], _file_flags(), dir_fd=directory), directory, parts[-1]
    except OSError as exc:
        with suppress(OSError):
            os.close(directory)
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            raise DocumentReadError(SYMLINK_IN_PATH) from exc
        raise


def _read_bounded(descriptor: int, max_bytes: int) -> tuple[bytes, os.stat_result]:
    """Bytes of an open regular file and its stat after the read; never more than the limit."""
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
    data = b"".join(chunks)
    if not _same_file(opened, finished) or len(data) != finished.st_size:
        raise DocumentReadError(UNSTABLE)
    return data, finished


def _read_once(path: Path, root: Path, max_bytes: int) -> DocumentBytes:
    try:
        assert_path_within_graph(path, root)
    except PathTraversalSecurityError as exc:
        raise DocumentReadError(OUTSIDE_GRAPH) from exc
    descriptor = directory = -1
    try:
        if _WALK_BY_DESCRIPTOR:
            descriptor, directory, name = _open_beneath(root, path)
        else:
            descriptor = os.open(path, _file_flags())
        data, finished = _read_bounded(descriptor, max_bytes)
        # The name must still lead to the file that was read. With a directory
        # descriptor the check cannot be redirected by a link swapped in above it.
        if directory >= 0:
            current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        else:
            current = os.lstat(path)
            assert_path_within_graph(path, root)
    except DocumentReadError:
        raise
    except PathTraversalSecurityError as exc:
        raise DocumentReadError(OUTSIDE_GRAPH) from exc
    except FileNotFoundError as exc:
        raise DocumentReadError(UNSTABLE) from exc
    except OSError as exc:
        raise DocumentReadError(READ_FAILED) from exc
    finally:
        for open_descriptor in (descriptor, directory):
            if open_descriptor >= 0:
                with suppress(OSError):
                    os.close(open_descriptor)
    if not stat_module.S_ISREG(current.st_mode):
        raise DocumentReadError(NOT_REGULAR)
    if not _same_file(finished, current, across_calls=True):
        # Replaced or rewritten after the bytes were read: they are already out of date.
        raise DocumentReadError(UNSTABLE)
    # The hint is the descriptor's own stat wherever that is comparable with the
    # path stat the index takes on its next scan. It then describes the bytes
    # that were read and nothing later, even if the file changes after this line.
    described = finished if _DESCRIPTOR_STAT_MATCHES_PATH_STAT else current
    return DocumentBytes(data=data, hint=stat_hint(described), mtime_ns=described.st_mtime_ns)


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
    "CTIME_IS_CHANGE_TIME",
    "MAX_DOCUMENT_BYTES",
    "NOT_REGULAR",
    "OUTSIDE_GRAPH",
    "READ_FAILED",
    "SYMLINK_IN_PATH",
    "TOO_LARGE",
    "UNSTABLE",
    "DocumentBytes",
    "DocumentReadError",
    "StatHint",
    "read_document_bytes",
    "stat_hint",
]
