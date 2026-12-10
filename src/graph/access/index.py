"""Discovery, parsing and a stat-validated in-process index of the whole graph.

The graph may be edited by Logseq or a sync client at any time, and the MCP
stdio process has no file watcher. ``GraphIndex.refresh`` therefore re-stats
every discovered file on each call and re-reads only files whose stat hint
(device, inode, size, mtime, ctime) changed. The hint only decides what to
re-read; a document's revision is the SHA-256 of the bytes that were read.

A file that cannot be read as one stable, bounded, regular file is never served
from an earlier parse: its record is dropped and it is listed as unavailable
with a reason. Nothing is persisted and nothing is written to the graph.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat as stat_module
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from logseq_matryca_parser.logseq_markdown import detect_tab_size_from_markdown

from ..bounded_page_parse import parse_page_text_bounded
from ..path_sandbox import resolved_graph_root
from .layout import GraphLayout, PageKind
from .model import (
    BULLET_LINE,
    LOCATOR,
    PROPERTY_LINE,
    UUID_TEXT,
    BlockRecord,
    DocumentRecord,
    PropertyEntry,
    extract_references,
    parse_block_ref,
    property_key,
    split_reference_list,
)
from .reader import (
    MAX_DOCUMENT_BYTES,
    NOT_REGULAR,
    TOO_LARGE,
    DocumentReadError,
    StatHint,
    read_document_bytes,
    stat_hint,
)
from .textnorm import fold_key

_SYNTHETIC_PARSER_KEYS = frozenset({"heading_level"})


def _norm_key(key: str) -> str:
    return property_key(key)


def _locate_properties(
    lines: list[str], first: int, last: int, parser_keys: set[str]
) -> tuple[PropertyEntry, ...]:
    """Return on-disk property lines in ``[first, last]`` the parser also saw."""
    found: list[PropertyEntry] = []
    seen: set[str] = set()
    for number in range(first, last + 1):
        match = PROPERTY_LINE.match(lines[number - 1])
        if match is None:
            continue
        key = match.group(1)
        if _norm_key(key) not in parser_keys or _norm_key(key) in seen:
            continue
        seen.add(_norm_key(key))
        found.append(PropertyEntry(key=key, value=match.group(2).strip(), line=number))
    return tuple(found)


def build_document(
    layout: GraphLayout,
    rel_path: str,
    kind: PageKind,
    data: bytes,
    mtime_ns: int,
) -> DocumentRecord:
    """Parse one file's bytes into a :class:`DocumentRecord` (never raises on content)."""
    sha = hashlib.sha256(data).hexdigest()
    file_title = layout.page_title_for_relpath(rel_path)
    journal_date = layout.journal_date_for_relpath(rel_path) if kind == "journal" else None
    base_title = layout.journal_title(journal_date) if journal_date else file_title
    parse_error: str | None = None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        parse_error = "invalid_utf8"
    line_ending = "\r\n" if "\r\n" in text else "\n"
    normalized = text.replace("\r\n", "\n")
    lines = normalized.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    doc = DocumentRecord(
        rel_path=rel_path,
        kind=kind,
        title=base_title,
        file_title=file_title,
        journal_date=journal_date,
        aliases=(),
        page_properties=(),
        lines=lines,
        line_ending=line_ending,
        sha256=sha,
        size=len(data),
        mtime_ns=mtime_ns,
        parse_error=parse_error,
    )
    if parse_error is not None or not normalized.strip():
        return doc

    parsed = parse_page_text_bounded(
        normalized,
        mode="stack",
        page_title=file_title,
        tab_size=detect_tab_size_from_markdown(normalized),
    )
    page = parsed.page
    if not parsed.ok or page is None:
        doc.parse_error = parsed.error or "parse_error"
        return doc

    blocks: list[BlockRecord] = []
    total = len(lines)

    def visit(node: Any, parent: int | None, depth: int) -> int | None:
        start, end = node.line_start, node.line_end
        if not isinstance(start, int) or not isinstance(end, int) or not 1 <= start <= end <= total:
            doc.parse_error = "parser_line_range_out_of_bounds"
            return None
        raw_props = dict(node.properties or {})
        parser_keys = {_norm_key(str(k)) for k in raw_props if k not in _SYNTHETIC_PARSER_KEYS}
        props = _locate_properties(lines, start, end, parser_keys)
        persisted: str | None = None
        for prop in props:
            if property_key(prop.key) == "id" and UUID_TEXT.match(prop.value):
                persisted = prop.value.lower()
        index = len(blocks)
        own = "\n".join(lines[start - 1 : end])
        record = BlockRecord(
            rel_path=rel_path,
            index=index,
            parent=parent,
            depth=depth,
            line_start=start,
            line_end=end,
            subtree_end=end,
            bulleted=BULLET_LINE.match(lines[start - 1]) is not None,
            is_pre_block=False,
            properties=props,
            persisted_id=persisted,
            refs=extract_references(own, props),
        )
        blocks.append(record)
        for child in node.children or []:
            child_index = visit(child, index, depth + 1)
            if child_index is not None:
                record.children.append(child_index)
        return index

    roots: list[int] = []
    for root_node in page.root_nodes or []:
        root_index = visit(root_node, None, 0)
        if root_index is not None:
            roots.append(root_index)
    if doc.parse_error is not None:
        return doc

    # Subtree extent: up to the line before the next block that is not a descendant.
    for position, block in enumerate(blocks):
        follower = position + 1
        while follower < len(blocks) and blocks[follower].depth > block.depth:
            follower += 1
        end = blocks[follower].line_start - 1 if follower < len(blocks) else total
        while end > block.line_end and not lines[end - 1].strip():
            end -= 1
        block.subtree_end = max(end, block.line_end)

    first_block_line = blocks[0].line_start if blocks else total + 1
    page_keys = {_norm_key(str(k)) for k in (page.properties or {})}
    page_props = _locate_properties(lines, 1, first_block_line - 1, page_keys)
    if blocks and not blocks[0].bulleted:
        leading = lines[: blocks[0].line_start - 1]
        if all(not ln.strip() or PROPERTY_LINE.match(ln) or ln.strip() == "---" for ln in leading):
            blocks[0].is_pre_block = True

    # Logseq treats the first block's properties as page properties.
    effective = list(page_props)
    if blocks and blocks[0].is_pre_block:
        effective += [p for p in blocks[0].properties if property_key(p.key) != "id"]
    aliases: list[str] = []
    for prop in effective:
        if property_key(prop.key) in {"alias", "aliases"}:
            aliases += split_reference_list(prop.value)
        elif property_key(prop.key) == "title" and prop.value.strip() and journal_date is None:
            doc.title = prop.value.strip()
    doc.page_properties = tuple(effective)
    doc.page_refs = extract_references("\n".join(lines[: first_block_line - 1]), page_props)
    doc.aliases = tuple(dict.fromkeys(aliases))
    doc.blocks = blocks
    doc.roots = roots
    return doc


@dataclass(frozen=True)
class BlockHandle:
    """A block together with the document that owns it."""

    doc: DocumentRecord
    block: BlockRecord


@dataclass(frozen=True)
class UnavailableDocument:
    """A file that exists in the graph but could not be read on the last refresh.

    Nothing of its content is held: an earlier parse is discarded the moment a
    re-read fails, so old text is never presented as the current file.
    """

    rel_path: str
    kind: PageKind
    title: str
    journal_date: date | None
    reason: str
    # Names this file answers to: always the ones its file name gives, plus the
    # title, aliases and block ids of the last successful read in this process.
    # They are used for one thing only, to refuse a request that names this file
    # instead of letting it fall through to some other page. They are never returned.
    # What is remembered describes an earlier revision at best. The file is
    # unreadable now precisely because it could not be read again, so its current
    # names and ids are never known: the remembered ones can show that a name or
    # id is taken, and can never show that one is free.
    names: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    block_ids: frozenset[str] = frozenset()

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.rel_path,
            "kind": self.kind,
            "title": self.title,
            "journal_date": self.journal_date.isoformat() if self.journal_date else None,
            "status": "unavailable",
            "reason": self.reason,
        }


@dataclass
class RefreshStats:
    scanned: int = 0
    parsed: int = 0
    removed: int = 0
    skipped_symlinks: int = 0
    skipped_other: int = 0
    unavailable: int = 0
    verified: bool = False
    # Files whose bytes differed although their stat hint had not moved (verify only).
    changed_without_stat_change: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolving a page reference: one document, several, or none."""

    doc: DocumentRecord | None
    candidates: tuple[DocumentRecord, ...]
    tier: str | None
    # Files that match at the deciding tier but could not be read. When there is
    # one, ``doc`` is always ``None``: the name belongs, or may belong, to a file
    # whose content is unknown, so no other document is chosen in its place.
    unavailable: tuple[UnavailableDocument, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) + len(self.unavailable) > 1

    @property
    def blocked(self) -> bool:
        return bool(self.unavailable)


class GraphIndex:
    """Fresh-on-access view of every page and journal in one graph."""

    def __init__(self, graph_root: str | Path) -> None:
        self._refreshed_once = False
        self._exact_titles: dict[str, list[str]] = {}
        self._casefold_titles: dict[str, list[str]] = {}
        self._alias_names: dict[str, list[str]] = {}
        self.root = resolved_graph_root(graph_root)
        self._lock = threading.RLock()
        self.layout = GraphLayout.discover(self.root)
        self._config_fp: tuple[StatHint, str] | None = None
        self._docs: dict[str, DocumentRecord] = {}
        self._fingerprints: dict[str, StatHint] = {}
        self._unavailable: dict[str, UnavailableDocument] = {}
        self._generation = 0
        # Distinguishes this in-process index from any earlier or later one, so a
        # cursor issued before a restart can be told apart from a current one.
        self.instance = secrets.token_hex(4)
        self.last_stats = RefreshStats()
        self._names: dict[str, list[str]] = {}
        self._journals: dict[date, str] = {}
        self._ids: dict[str, list[tuple[str, int]]] = {}
        self._page_links: dict[str, list[tuple[str, int]]] = {}
        self._unresolved_links: dict[str, list[tuple[str, int]]] = {}
        self._block_links: dict[str, list[tuple[str, int]]] = {}
        self._attachments: dict[str, list[tuple[str, int]]] = {}
        self._doc_links: dict[str, list[str]] = {}
        self._doc_attachments: dict[str, list[str]] = {}
        self._blocked_exact: dict[str, list[str]] = {}
        self._blocked_casefold: dict[str, list[str]] = {}
        self._blocked_alias: dict[str, list[str]] = {}
        self._blocked_names: dict[str, list[str]] = {}
        self._blocked_ids: dict[str, list[str]] = {}

    # -- discovery and refresh -------------------------------------------------

    def _config_fingerprint(
        self, known: tuple[StatHint, str] | None, verify: bool
    ) -> tuple[StatHint, str] | None:
        """Stat hint and content hash of ``logseq/config.edn``, or ``None`` without one.

        As for documents, the hint only decides whether to read again; a change is
        a change of content. With ``verify`` the file is read whatever the hint says.
        """
        path = self.root / "logseq" / "config.edn"
        try:
            hint = stat_hint(os.stat(path))
        except OSError:
            return None
        if known is not None and known[0] == hint and not verify:
            return known
        try:
            read = read_document_bytes(path, self.root, max_bytes=MAX_DOCUMENT_BYTES)
        except DocumentReadError:
            # Unreadable now: keep the layout in use and look again on the next call.
            return known
        return (read.hint, hashlib.sha256(read.data).hexdigest())

    def _unavailable_entry(
        self, rel: str, kind: PageKind, reason: str, known: DocumentRecord | None = None
    ) -> UnavailableDocument:
        """Describe an unreadable file, remembering what it was last known to be called.

        ``known`` is the record that is being dropped. Without one, what an entry
        of the previous refresh remembered is carried over, so a file that stays
        unreadable keeps blocking the names and block ids it had when it was read.
        """
        day = self.layout.journal_date_for_relpath(rel) if kind == "journal" else None
        file_title = self.layout.page_title_for_relpath(rel)
        title = self.layout.journal_title(day) if day else file_title
        names = [title, file_title]
        if day is not None:
            names.append(day.isoformat())
        aliases: tuple[str, ...] = ()
        block_ids: frozenset[str] = frozenset()
        previous = self._unavailable.get(rel)
        if known is not None:
            names.append(known.title)
            aliases = known.aliases
            block_ids = frozenset(b.persisted_id for b in known.blocks if b.persisted_id)
        elif previous is not None:
            names += previous.names
            aliases, block_ids = previous.aliases, previous.block_ids
        return UnavailableDocument(
            rel, kind, title, day, reason, tuple(dict.fromkeys(names)), aliases, block_ids
        )

    def _discover(
        self, stats: RefreshStats, unavailable: dict[str, UnavailableDocument]
    ) -> dict[str, tuple[PageKind, Path, os.stat_result]]:
        found: dict[str, tuple[PageKind, Path, os.stat_result]] = {}
        for kind, directory in self.layout.source_dirs():
            base = self.root / directory
            try:
                base_stat = os.lstat(base)
            except OSError:
                continue
            if stat_module.S_ISLNK(base_stat.st_mode) or not stat_module.S_ISDIR(base_stat.st_mode):
                stats.skipped_other += 1
                continue
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                for name in sorted(filenames):
                    if not name.endswith(".md") or name.startswith("."):
                        continue
                    path = Path(dirpath) / name
                    try:
                        st = os.lstat(path)
                    except OSError:
                        continue
                    if stat_module.S_ISLNK(st.st_mode):
                        stats.skipped_symlinks += 1
                        continue
                    rel = path.relative_to(self.root).as_posix()
                    if not stat_module.S_ISREG(st.st_mode):
                        unavailable[rel] = self._unavailable_entry(rel, kind, NOT_REGULAR)
                        continue
                    if st.st_size > MAX_DOCUMENT_BYTES:
                        # A cheap early answer only; the reader enforces the limit itself.
                        unavailable[rel] = self._unavailable_entry(rel, kind, TOO_LARGE)
                        continue
                    found[rel] = (kind, path, st)
        return found

    def refresh(self, *, verify: bool = False) -> RefreshStats:
        """Reconcile the index with the files on disk. Cheap when nothing changed.

        A file is re-read when its stat hint moved. With ``verify`` every file is
        re-read and compared by content, whatever its hint says.

        A file that cannot be read loses its record and is listed in
        :meth:`unavailable_documents`; it is tried again on the next refresh.
        """
        with self._lock:
            stats = RefreshStats(verified=verify)
            config_fp = self._config_fingerprint(self._config_fp, verify)
            # A configuration change invalidates everything derived from the old layout,
            # including the lookup tables, even when the new directories are empty.
            changed = not self._refreshed_once
            self._refreshed_once = True
            config_changed = (config_fp[1] if config_fp else None) != (
                self._config_fp[1] if self._config_fp else None
            )
            self._config_fp = config_fp
            if config_changed:
                self.layout = GraphLayout.discover(self.root)
                self._docs.clear()
                self._fingerprints.clear()
                # Names remembered under the old layout no longer mean the same files.
                self._unavailable = {}
                changed = True
            unavailable: dict[str, UnavailableDocument] = {}
            found = self._discover(stats, unavailable)
            stats.scanned = len(found) + len(unavailable)
            for rel in [r for r in self._docs if r not in found]:
                if rel in unavailable:
                    # Still there but no longer readable: keep what it was called.
                    entry = unavailable[rel]
                    unavailable[rel] = self._unavailable_entry(
                        rel, entry.kind, entry.reason, self._docs[rel]
                    )
                del self._docs[rel]
                self._fingerprints.pop(rel, None)
                stats.removed += 1
                changed = True
            for rel, (kind, path, st) in found.items():
                known = self._docs.get(rel)
                hint_unchanged = known is not None and self._fingerprints.get(rel) == stat_hint(st)
                if hint_unchanged and not verify:
                    continue
                try:
                    read = read_document_bytes(path, self.root, max_bytes=MAX_DOCUMENT_BYTES)
                except DocumentReadError as exc:
                    unavailable[rel] = self._unavailable_entry(rel, kind, exc.reason, known)
                    if known is not None:
                        del self._docs[rel]
                        self._fingerprints.pop(rel, None)
                        changed = True
                    continue
                if known is not None and hashlib.sha256(read.data).hexdigest() == known.sha256:
                    # Same bytes (touched, or re-saved unchanged): not a new revision.
                    self._fingerprints[rel] = read.hint
                    known.mtime_ns = read.mtime_ns
                    continue
                if hint_unchanged:
                    stats.changed_without_stat_change.append(rel)
                self._docs[rel] = build_document(self.layout, rel, kind, read.data, read.mtime_ns)
                self._fingerprints[rel] = read.hint
                stats.parsed += 1
                changed = True
            if unavailable != self._unavailable:
                self._unavailable = unavailable
                changed = True
            stats.unavailable = len(unavailable)
            stats.skipped_other += len(unavailable)
            if changed:
                self._generation += 1
                self._rebuild_lookups()
            self.last_stats = stats
            return stats

    @contextmanager
    def exclusive(self, *, verify: bool = False) -> Iterator[GraphIndex]:
        """Refresh, then hold the index for one whole request.

        Tool calls run on worker threads against one shared index. Without this, a
        refresh in one request could swap the lookup tables while another request is
        still walking the previous generation.
        """
        with self._lock:
            self.refresh(verify=verify)
            yield self

    # -- lookups ---------------------------------------------------------------

    def _rebuild_lookups(self) -> None:
        names: dict[str, list[str]] = {}
        exact: dict[str, list[str]] = {}
        casefolded: dict[str, list[str]] = {}
        aliases: dict[str, list[str]] = {}
        journals: dict[date, str] = {}
        ids: dict[str, list[tuple[str, int]]] = {}

        def add(table: dict[str, list[str]], key: str, rel: str) -> None:
            if key and rel not in table.setdefault(key, []):
                table[key].append(rel)

        for rel in sorted(self._docs):
            doc = self._docs[rel]
            titles = {doc.title, doc.file_title}
            if doc.journal_date is not None:
                journals.setdefault(doc.journal_date, rel)
                titles.add(doc.journal_date.isoformat())
            for title in titles:
                add(exact, " ".join(title.split()), rel)
                add(casefolded, " ".join(title.split()).casefold(), rel)
                add(names, fold_key(title), rel)
            for alias in doc.aliases:
                add(aliases, " ".join(alias.split()).casefold(), rel)
                add(names, fold_key(alias), rel)
            for block in doc.blocks:
                if block.persisted_id:
                    ids.setdefault(block.persisted_id, []).append((rel, block.index))
        self._names, self._journals, self._ids = names, journals, ids
        self._exact_titles, self._casefold_titles, self._alias_names = exact, casefolded, aliases

        blocked_exact: dict[str, list[str]] = {}
        blocked_casefold: dict[str, list[str]] = {}
        blocked_alias: dict[str, list[str]] = {}
        blocked_names: dict[str, list[str]] = {}
        blocked_ids: dict[str, list[str]] = {}
        for rel in sorted(self._unavailable):
            entry = self._unavailable[rel]
            for title in entry.names:
                add(blocked_exact, " ".join(title.split()), rel)
                add(blocked_casefold, " ".join(title.split()).casefold(), rel)
                add(blocked_names, fold_key(title), rel)
            for alias in entry.aliases:
                add(blocked_alias, " ".join(alias.split()).casefold(), rel)
                add(blocked_names, fold_key(alias), rel)
            for uuid in entry.block_ids:
                add(blocked_ids, uuid, rel)
        self._blocked_exact, self._blocked_casefold = blocked_exact, blocked_casefold
        self._blocked_alias, self._blocked_names = blocked_alias, blocked_names
        self._blocked_ids = blocked_ids

        page_links: dict[str, list[tuple[str, int]]] = {}
        unresolved: dict[str, list[tuple[str, int]]] = {}
        block_links: dict[str, list[tuple[str, int]]] = {}
        attachments: dict[str, list[tuple[str, int]]] = {}
        doc_links: dict[str, list[str]] = {}
        doc_attachments: dict[str, list[str]] = {}
        for rel in sorted(self._docs):
            doc = self._docs[rel]
            for target in doc.page_refs.page_refs:
                linked = self.resolve_document(target)
                if linked is not None and rel not in doc_links.setdefault(linked.rel_path, []):
                    doc_links[linked.rel_path].append(rel)
            for asset in doc.page_refs.attachments:
                if rel not in doc_attachments.setdefault(asset, []):
                    doc_attachments[asset].append(rel)
            for block in doc.blocks:
                here = (rel, block.index)
                for target in block.refs.page_refs:
                    resolved = self.resolve_document(target)
                    if resolved is not None:
                        bucket = page_links.setdefault(resolved.rel_path, [])
                    else:
                        bucket = unresolved.setdefault(fold_key(target), [])
                    if here not in bucket:
                        bucket.append(here)
                for uuid in block.refs.block_refs:
                    block_links.setdefault(uuid, []).append(here)
                for asset in block.refs.attachments:
                    attachments.setdefault(asset, []).append(here)
        self._page_links, self._unresolved_links = page_links, unresolved
        self._block_links, self._attachments = block_links, attachments
        self._doc_links, self._doc_attachments = doc_links, doc_attachments

    def page_level_backlinks(self, rel_path: str) -> list[DocumentRecord]:
        """Documents whose page-level properties link to ``rel_path``."""
        return [self._docs[rel] for rel in self._doc_links.get(rel_path, [])]

    def page_level_attachments(self) -> dict[str, list[DocumentRecord]]:
        """Asset path → documents that name it in page-level properties."""
        return {
            asset: [self._docs[rel] for rel in rels]
            for asset, rels in sorted(self._doc_attachments.items())
        }

    @property
    def generation(self) -> int:
        return self._generation

    def documents(self) -> list[DocumentRecord]:
        return [self._docs[rel] for rel in sorted(self._docs)]

    def unavailable_documents(self) -> list[UnavailableDocument]:
        """Files that exist but could not be read on the last refresh, by path."""
        return [self._unavailable[rel] for rel in sorted(self._unavailable)]

    def unavailable(self, rel_path: str) -> UnavailableDocument | None:
        return self._unavailable.get(rel_path)

    def unavailable_with_block_id(self, uuid: str) -> list[UnavailableDocument]:
        """Unreadable files in which a block with this id was last seen."""
        return [self._unavailable[rel] for rel in self._blocked_ids.get(uuid.strip().lower(), [])]

    def documents_with_unseen_ids(self) -> list[tuple[str, str, str]]:
        """Files whose current block ids this index cannot see.

        Each entry is ``(path, state, reason)`` with ``state`` ``"unavailable"`` (the
        file could not be read) or ``"unparseable"`` (it was read but not parsed).
        An unreadable file is always listed, whether or not it was read earlier:
        what is remembered of it belongs to an older revision. While this list is
        not empty, nobody can say that a given id is unused in the graph.
        """
        unseen = [(u.rel_path, "unavailable", u.reason) for u in self.unavailable_documents()]
        unseen += [
            (d.rel_path, "unparseable", d.parse_error) for d in self.documents() if d.parse_error
        ]
        return unseen

    def unavailable_named(self, reference: str) -> list[UnavailableDocument]:
        """Unreadable files that hold the name ``reference`` resolves to."""
        return list(self.resolve(reference).unavailable)

    def document(self, rel_path: str) -> DocumentRecord | None:
        return self._docs.get(rel_path)

    def journal(self, day: date) -> DocumentRecord | None:
        rel = self._journals.get(day)
        return self._docs.get(rel) if rel else None

    def journal_dates(self) -> list[date]:
        return sorted(self._journals)

    def documents_named(self, name: str) -> list[DocumentRecord]:
        return [self._docs[rel] for rel in self._names.get(fold_key(name), [])]

    def resolve(self, reference: str) -> Resolution:
        """Identify the document a reference names, strictest interpretation first.

        Tiers: exact path, exact title, case-insensitive title, alias, then
        accent-insensitive title or alias, then a journal date in any accepted form.
        The first tier with any match decides. If that tier matches several
        documents the result is ambiguous and no document is chosen; identity is
        never settled by picking the first of several.

        Unreadable files take part in every tier, under the names their file name
        gives them and the names they had when last read. A tier that an unreadable
        file matches is still the deciding tier, and then no document is returned:
        a request for a page that cannot be read right now is not answered by a
        different page that merely has that name as an alias.
        """
        text = reference.strip()
        if text.startswith("[[") and text.endswith("]]"):
            text = text[2:-2].strip()
        if not text:
            return Resolution(None, (), None)
        if text.endswith(".md"):
            if text in self._docs:
                return Resolution(self._docs[text], (self._docs[text],), "path")
            if text in self._unavailable:
                return Resolution(None, (), "path", (self._unavailable[text],))
        spaced = " ".join(text.split())
        tiers = (
            ("title", self._exact_titles.get(spaced), self._blocked_exact.get(spaced)),
            (
                "title_casefold",
                self._casefold_titles.get(spaced.casefold()),
                self._blocked_casefold.get(spaced.casefold()),
            ),
            (
                "alias",
                self._alias_names.get(spaced.casefold()),
                self._blocked_alias.get(spaced.casefold()),
            ),
            (
                "normalized",
                self._names.get(fold_key(text)),
                self._blocked_names.get(fold_key(text)),
            ),
        )
        for tier, rels, blocked in tiers:
            if rels or blocked:
                docs = tuple(self._docs[rel] for rel in rels or ())
                unreadable = tuple(self._unavailable[rel] for rel in blocked or ())
                chosen = docs[0] if len(docs) == 1 and not unreadable else None
                return Resolution(chosen, docs, tier, unreadable)
        day = self.layout.parse_date_reference(text)
        if day is not None:
            journal = self.journal(day)
            unreadable = tuple(
                entry for entry in self.unavailable_documents() if entry.journal_date == day
            )
            if journal is not None or unreadable:
                docs = (journal,) if journal is not None else ()
                return Resolution(None if unreadable else journal, docs, "journal_date", unreadable)
        return Resolution(None, (), None)

    def resolve_document(self, reference: str) -> DocumentRecord | None:
        """Return the one document ``reference`` names.

        ``None`` if there is none, if there are several, or if an unreadable file
        holds the name.
        """
        return self.resolve(reference).doc

    def blocks_with_id(self, uuid: str) -> list[BlockHandle]:
        out: list[BlockHandle] = []
        for rel, idx in self._ids.get(uuid.strip().lower(), []):
            doc = self._docs[rel]
            out.append(BlockHandle(doc, doc.blocks[idx]))
        return out

    def duplicate_ids(self) -> dict[str, list[str]]:
        return {
            uuid: [f"{rel}#L{self._docs[rel].blocks[idx].line_start}" for rel, idx in places]
            for uuid, places in self._ids.items()
            if len(places) > 1
        }

    def resolve_block(self, reference: str) -> tuple[BlockHandle | None, str | None]:
        """Resolve a persisted UUID or a ``path#Lline`` locator.

        Returns ``(handle, None)`` or ``(None, error_code)``.
        """
        kind, text = parse_block_ref(reference)
        if kind == "uuid":
            if text in self._blocked_ids:
                # The id was last seen in a file that cannot be read now. A block
                # with the same id elsewhere is not known to be the one meant.
                return None, "document_unavailable"
            hits = self.blocks_with_id(text)
            if not hits:
                return None, "block_not_found"
            if len(hits) > 1:
                return None, "block_id_ambiguous"
            return hits[0], None
        match = LOCATOR.match(text) if kind == "locator" else None
        if match is None:
            return None, "invalid_block_reference"
        doc = self._docs.get(match.group("path"))
        if doc is None:
            if match.group("path") in self._unavailable:
                return None, "document_unavailable"
            return None, "document_not_found"
        line = int(match.group("line"))
        for block in doc.blocks:
            if block.line_start == line:
                return BlockHandle(doc, block), None
        return None, "block_not_found"

    def _handles(self, places: list[tuple[str, int]]) -> list[BlockHandle]:
        return [BlockHandle(self._docs[rel], self._docs[rel].blocks[idx]) for rel, idx in places]

    def page_backlinks(self, rel_path: str) -> list[BlockHandle]:
        return self._handles(self._page_links.get(rel_path, []))

    def unresolved_backlinks(self, name: str) -> list[BlockHandle]:
        return self._handles(self._unresolved_links.get(fold_key(name), []))

    def block_backlinks(self, uuid: str) -> list[BlockHandle]:
        return self._handles(self._block_links.get(uuid.strip().lower(), []))

    def attachment_references(self) -> dict[str, list[BlockHandle]]:
        return {asset: self._handles(places) for asset, places in sorted(self._attachments.items())}

    def unresolved_block_refs(self) -> dict[str, list[BlockHandle]]:
        return {
            uuid: self._handles(places)
            for uuid, places in sorted(self._block_links.items())
            if uuid not in self._ids
        }


_INDEXES: dict[str, GraphIndex] = {}
_INDEXES_LOCK = threading.Lock()


def get_graph_index(graph_root: str | Path, *, refresh: bool = True) -> GraphIndex:
    """Return the process-wide index for ``graph_root``.

    With ``refresh`` (the default) it is reconciled with disk first. Concurrent
    callers should pass ``refresh=False`` and work inside ``index.exclusive()``.
    """
    key = str(resolved_graph_root(graph_root))
    with _INDEXES_LOCK:
        index = _INDEXES.get(key)
        if index is None:
            index = GraphIndex(key)
            _INDEXES[key] = index
    if refresh:
        index.refresh()
    return index


def reset_graph_indexes_for_tests() -> None:
    with _INDEXES_LOCK:
        _INDEXES.clear()


__all__ = [
    "MAX_DOCUMENT_BYTES",
    "BlockHandle",
    "GraphIndex",
    "Resolution",
    "RefreshStats",
    "UnavailableDocument",
    "build_document",
    "get_graph_index",
    "reset_graph_indexes_for_tests",
]
