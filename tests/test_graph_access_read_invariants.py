# ruff: noqa: E501 - literal fixtures read better unwrapped
"""Invariants of the read-only surface of ``src.graph.access``.

Three groups, all on temporary synthetic graphs:

* reading: the byte ceiling is enforced on the bytes that are read, a file that
  cannot be re-read is never answered from an earlier parse, and file metadata
  is only a hint for what to re-read;
* paging: a cursor is honoured only for the graph state, the index instance and
  the arguments it was issued for;
* size: every result stays under the response ceiling, and whatever was left
  out is either on a later page or marked as truncated with its total.
"""

from __future__ import annotations

import hashlib
import os
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from src.graph.access import index as index_module
from src.graph.access import mutations, reader, service
from src.graph.access.index import GraphIndex, get_graph_index, reset_graph_indexes_for_tests
from src.graph.access.reader import DocumentReadError, read_document_bytes, stat_hint

from tests.graph_access_support import CONFIG, build_graph

DAY = "journals/2031_01_10.md"
OTHER = "journals/2031_01_12.md"


@pytest.fixture(autouse=True)
def _fresh_indexes() -> None:
    reset_graph_indexes_for_tests()


def small_graph(root: Path, files: dict[str, str]) -> Path:
    return build_graph(root, {"logseq/config.edn": CONFIG, **files})


@pytest.fixture
def graph(tmp_path: Path) -> Path:
    return small_graph(
        tmp_path / "graph",
        {
            DAY: "- alpha one\n- alpha two\n",
            OTHER: "- beta one\n- beta two\n- beta three\n",
            "pages/Hub.md": "- hub block\n",
        },
    )


def error_code(result: dict[str, Any]) -> str:
    assert not result["ok"], result
    return str(result["error"]["code"])


def headings(result: dict[str, Any]) -> list[str]:
    assert result["ok"], result
    return [item["heading"] for item in result["items"]]


def assert_within_ceiling(result: dict[str, Any]) -> None:
    assert service.json_bytes(result) <= service.MAX_RESPONSE_BYTES, service.json_bytes(result)


# -- reading: bounded, stable, never stale ---------------------------------------


def test_unchanged_files_are_not_read_again(graph: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = get_graph_index(graph)
    generation = index.generation
    reads: list[Path] = []
    original = index_module.read_document_bytes

    def counting(path: Path, root: Path, **kwargs: Any) -> Any:
        reads.append(path)
        return original(path, root, **kwargs)

    monkeypatch.setattr(index_module, "read_document_bytes", counting)
    index.refresh()
    assert reads == [] and index.generation == generation and index.last_stats.parsed == 0


def test_a_touched_file_with_the_same_bytes_is_not_a_new_revision(graph: Path) -> None:
    index = get_graph_index(graph)
    generation, revision = index.generation, index.document(DAY).sha256  # type: ignore[union-attr]
    later = time.time_ns() + 5_000_000_000
    os.utime(graph / DAY, ns=(later, later))
    index.refresh()
    doc = index.document(DAY)
    assert doc is not None and doc.sha256 == revision and doc.mtime_ns == later
    assert index.generation == generation and index.last_stats.parsed == 0


def test_reader_enforces_the_ceiling_on_the_bytes_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "graph"
    (root / "pages").mkdir(parents=True)
    path = root / "pages" / "big.md"
    path.write_bytes(b"x" * 5000)
    with pytest.raises(DocumentReadError) as too_large:
        read_document_bytes(path, root, max_bytes=100)
    assert too_large.value.reason == reader.TOO_LARGE

    # The size seen at open is under the limit, but the file is longer when it is read:
    # the limit still holds, and no more than the limit plus one byte is ever requested.
    real_fstat = os.fstat
    calls = {"fstat": 0}
    requested: list[int] = []

    class Shrunk:
        def __init__(self, info: os.stat_result) -> None:
            self._info = info

        def __getattr__(self, name: str) -> Any:
            return 50 if name == "st_size" else getattr(self._info, name)

    def lying_fstat(descriptor: int) -> Any:
        calls["fstat"] += 1
        info = real_fstat(descriptor)
        return Shrunk(info) if calls["fstat"] == 1 else info

    real_read = os.read

    def recording_read(descriptor: int, count: int) -> bytes:
        requested.append(count)
        return real_read(descriptor, count)

    monkeypatch.setattr(reader.os, "fstat", lying_fstat)
    monkeypatch.setattr(reader.os, "read", recording_read)
    with pytest.raises(DocumentReadError) as grew:
        read_document_bytes(path, root, max_bytes=100)
    assert grew.value.reason == reader.TOO_LARGE
    assert sum(requested) <= 101


def test_a_file_that_grows_after_discovery_is_unavailable_not_read_whole(
    graph: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "MAX_DOCUMENT_BYTES", 200)
    index = get_graph_index(graph)
    assert index.document(DAY) is not None
    discover = GraphIndex._discover

    def discover_then_grow(self: GraphIndex, *args: Any) -> Any:
        found = discover(self, *args)
        with (graph / DAY).open("ab") as handle:
            handle.write(b"- grown\n" * 100)
        return found

    monkeypatch.setattr(GraphIndex, "_discover", discover_then_grow)
    (graph / DAY).write_text("- alpha changed\n", encoding="utf-8")
    index.refresh()
    assert index.document(DAY) is None
    blocked = index.unavailable(DAY)
    assert blocked is not None and blocked.reason == reader.TOO_LARGE
    assert headings(service.query_blocks(index, {"text": "alpha"})) == []


def test_a_file_changed_while_it_is_read_is_retried_then_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "graph"
    (root / "pages").mkdir(parents=True)
    path = root / "pages" / "busy.md"
    path.write_bytes(b"- first\n")
    real_read = os.read
    state = {"interfere": 1}

    def read_while_another_writer_saves(descriptor: int, count: int) -> bytes:
        data = real_read(descriptor, count)
        if data and state["interfere"] > 0:
            state["interfere"] -= 1
            with path.open("ab") as handle:
                handle.write(b"- written during the read\n")
        return data

    monkeypatch.setattr(reader.os, "read", read_while_another_writer_saves)
    result = read_document_bytes(path, root)
    # The first attempt saw a file that changed under it; the bytes returned are one
    # whole later revision, and the hint describes exactly that revision.
    assert result.data == path.read_bytes() == b"- first\n- written during the read\n"
    assert result.hint == stat_hint(os.lstat(path))

    # A writer that saves once during every attempt: no attempt sees a stable file.
    real_fstat = os.fstat
    calls = {"fstat": 0}

    def fstat_then_save(descriptor: int) -> os.stat_result:
        info = real_fstat(descriptor)
        calls["fstat"] += 1
        if calls["fstat"] % 2 == 1:  # the stat taken right after opening
            with path.open("ab") as handle:
                handle.write(b"- one more save\n")
        return info

    monkeypatch.setattr(reader.os, "fstat", fstat_then_save)
    with pytest.raises(DocumentReadError) as unstable:
        read_document_bytes(path, root, attempts=3)
    assert unstable.value.reason == reader.UNSTABLE and calls["fstat"] == 6


def test_a_failed_reread_drops_the_record_and_says_so(
    graph: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = get_graph_index(graph)
    assert headings(service.query_blocks(index, {"text": "alpha"})) == ["alpha one", "alpha two"]
    generation = index.generation
    original = index_module.read_document_bytes

    def failing(path: Path, root: Path, **kwargs: Any) -> Any:
        if path.name == Path(DAY).name:
            raise DocumentReadError(reader.READ_FAILED)
        return original(path, root, **kwargs)

    monkeypatch.setattr(index_module, "read_document_bytes", failing)
    (graph / DAY).write_text("- alpha rewritten by a sync client\n", encoding="utf-8")
    index.refresh()

    # The earlier parse is gone: not the old text, not its hash, not its blocks.
    assert index.document(DAY) is None and index.journal(date(2031, 1, 10)) is None
    assert index.generation > generation
    found = service.query_blocks(index, {"text": "alpha"})
    assert headings(found) == []
    assert found["unavailable_documents"] == [{"path": DAY, "reason": "read_failed"}]

    overview = service.graph_overview(index)
    assert overview["counts"]["unavailable_documents"] == 1
    assert overview["diagnostics"]["unavailable_documents"] == [
        {"path": DAY, "reason": "read_failed"}
    ]

    listing = service.list_pages(
        index,
        kind="journal",
        date_from="2031-01-09",
        date_to="2031-01-12",
        include_missing_dates=True,
    )
    assert [(i["journal_date"], i["status"]) for i in listing["items"]] == [
        ("2031-01-09", "missing"),
        ("2031-01-10", "unavailable"),
        ("2031-01-11", "missing"),
        ("2031-01-12", "ok"),
    ]
    for read in (
        service.read_pages(index, refs=["2031-01-10"]),
        service.read_pages(index, date_from="2031-01-10", date_to="2031-01-10"),
    ):
        (item,) = read["items"]
        assert item["status"] == "unavailable" and item["reason"] == "read_failed"
        assert "markdown" not in item and "sha256" not in item
    assert error_code(service.get_block(index, f"{DAY}#L1")) == "document_unavailable"
    assert error_code(service.get_references(index, "2031-01-10")) == "document_unavailable"
    resolved = service.resolve_reference(index, "2031-01-10")
    assert resolved["journal"]["exists"] is True and resolved["journal"]["readable"] is False
    assert resolved["matches"] == [] and resolved["unavailable"][0]["path"] == DAY
    assert resolved["safe_to_create_page"] is False

    # A write must not treat the unreadable journal as a missing one and create over it.
    for create in (False, True):
        refused = mutations.append_blocks(
            index, "2031-01-10", [{"text": "x"}], create_journal_if_missing=create
        )
        assert error_code(refused) == "document_unavailable"
    assert (graph / DAY).read_text(encoding="utf-8") == "- alpha rewritten by a sync client\n"

    # Once the file can be read again it comes back, with the new content.
    monkeypatch.setattr(index_module, "read_document_bytes", original)
    index.refresh()
    assert headings(service.query_blocks(index, {"text": "alpha"})) == [
        "alpha rewritten by a sync client"
    ]
    assert index.unavailable_documents() == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a non-regular file type")
def test_a_path_that_stops_being_a_regular_file_is_unavailable(graph: Path) -> None:
    index = get_graph_index(graph)
    assert index.document(DAY) is not None
    (graph / DAY).unlink()
    os.mkfifo(graph / DAY)  # opening it for reading would block without O_NONBLOCK
    index.refresh()
    assert index.document(DAY) is None
    blocked = index.unavailable(DAY)
    assert blocked is not None and blocked.reason == reader.NOT_REGULAR
    assert headings(service.query_blocks(index, {"text": "alpha"})) == []


def test_same_size_replacement_with_a_restored_mtime_is_noticed(graph: Path) -> None:
    index = get_graph_index(graph)
    path = graph / DAY
    before = os.lstat(path)
    replacement = path.with_name("incoming.tmp")
    replacement.write_text("- gamma one\n- gamma two\n", encoding="utf-8")
    assert replacement.stat().st_size == before.st_size
    os.replace(replacement, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.lstat(path)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    index.refresh()
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "gamma one",
        "gamma two",
    ]


@pytest.mark.skipif(os.name == "nt", reason="ctime is a creation time on Windows")
def test_same_size_rewrite_in_place_with_a_restored_mtime_is_noticed(graph: Path) -> None:
    index = get_graph_index(graph)
    path = graph / DAY
    before = os.lstat(path)
    time.sleep(0.05)  # let the filesystem clock move so the ctime can differ
    with path.open("r+b") as handle:
        handle.write(b"- gamma one\n- gamma two\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.lstat(path)
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    index.refresh()
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "gamma one",
        "gamma two",
    ]


def test_verify_rereads_every_file_whatever_the_metadata_says(
    graph: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = get_graph_index(graph)
    # Model a filesystem whose metadata does not move at all when a file changes.
    monkeypatch.setattr(index_module, "stat_hint", lambda info: (0, 0, 0, 0, 0))
    monkeypatch.setattr(reader, "stat_hint", lambda info: (0, 0, 0, 0, 0))
    index.refresh(verify=True)
    generation = index.generation
    (graph / DAY).write_text("- delta one\n- delta two\n", encoding="utf-8")

    index.refresh()
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "alpha one",
        "alpha two",
    ]
    assert service.graph_overview(index)["diagnostics"]["verified"] is False

    index.refresh(verify=True)
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "delta one",
        "delta two",
    ]
    assert index.generation > generation
    diagnostics = service.graph_overview(index)["diagnostics"]
    assert diagnostics["verified"] is True and diagnostics["changed_without_stat_change"] == [DAY]

    # A verified refresh that finds nothing new changes nothing.
    generation = index.generation
    index.refresh(verify=True)
    assert index.generation == generation and index.last_stats.changed_without_stat_change == []


# -- paging: a cursor belongs to one snapshot and one call -------------------------


EVERYTHING = {"depth": {"min": 0}}


def test_cursor_is_refused_after_an_insert_a_delete_or_an_edit(graph: Path) -> None:
    def first_page() -> tuple[GraphIndex, dict[str, Any]]:
        index = get_graph_index(graph)
        page = service.query_blocks(index, EVERYTHING, limit=2)
        assert page["next_cursor"] and page["stopped_by"] == "limit"
        return index, page

    def changes() -> list[Any]:
        return [
            # insert before the offset: without the check, 'alpha two' would be returned twice
            lambda: (graph / "journals" / "2031_01_01.md").write_text(
                "- earlier\n", encoding="utf-8"
            ),
            # delete before the offset: without the check, 'beta one' would be skipped
            lambda: (graph / DAY).unlink(),
            # edit in place
            lambda: (graph / OTHER).write_text(
                "- beta one\n- beta 2\n- beta three\n", encoding="utf-8"
            ),
        ]

    for change in changes():
        index, page = first_page()
        change()
        index.refresh()
        expired = service.query_blocks(index, EVERYTHING, limit=2, cursor=page["next_cursor"])
        assert error_code(expired) == "cursor_expired"
        assert expired["error"]["details"]["graph_generation"] == index.generation
        assert "without a cursor" in expired["error"]["message"]
        # Starting again gives one consistent listing: nothing twice, nothing missing.
        collected: list[str] = []
        cursor = None
        while True:
            again = service.query_blocks(index, EVERYTHING, limit=2, cursor=cursor)
            collected += [item["ref"] for item in again["items"]]
            cursor = again["next_cursor"]
            if cursor is None:
                break
        whole = service.query_blocks(index, EVERYTHING, limit=500)
        assert collected == [item["ref"] for item in whole["items"]]
        assert len(set(collected)) == len(collected) == whole["total"]


def test_read_pages_cursor_is_refused_when_the_page_changed(graph: Path) -> None:
    index = get_graph_index(graph)
    (graph / OTHER).write_text("".join(f"- line {n:03d}\n" for n in range(60)), encoding="utf-8")
    index.refresh()
    first = service.read_pages(index, refs=["2031-01-12"], max_chars=200)
    assert first["items"][0]["truncated"] and first["stopped_by"] == "max_chars"
    # A line is inserted above the place where the cursor would resume.
    text = (graph / OTHER).read_text(encoding="utf-8")
    (graph / OTHER).write_text("- inserted at the top\n" + text, encoding="utf-8")
    index.refresh()
    resumed = service.read_pages(
        index, refs=["2031-01-12"], max_chars=200, cursor=first["next_cursor"]
    )
    assert error_code(resumed) == "cursor_expired"


def test_cursor_is_refused_for_other_arguments_but_not_for_another_page_size(graph: Path) -> None:
    index = get_graph_index(graph)
    page = service.query_blocks(index, EVERYTHING, limit=2)
    cursor = page["next_cursor"]
    other_filter = service.query_blocks(index, {"text": "beta"}, limit=2, cursor=cursor)
    assert error_code(other_filter) == "cursor_mismatch"
    other_order = service.query_blocks(index, EVERYTHING, descending=True, limit=2, cursor=cursor)
    assert error_code(other_order) == "cursor_mismatch"
    other_tool = service.list_pages(index, cursor=cursor)
    assert error_code(other_tool) == "cursor_mismatch"
    other_target = service.read_pages(index, refs=["2031-01-12"], max_chars=200)
    assert error_code(service.read_pages(index, refs=["2031-01-10"], cursor=cursor)) in {
        "cursor_mismatch",
        "invalid_cursor",
    }
    assert other_target["ok"]
    # Page size and text budget do not decide which entries exist or their order.
    wider = service.query_blocks(index, EVERYTHING, limit=3, max_chars=500, cursor=cursor)
    assert [i["heading"] for i in page["items"]] == ["hub block", "alpha one"]
    assert [i["heading"] for i in wider["items"]] == ["alpha two", "beta one", "beta two"]


def test_cursor_is_refused_after_a_restart(graph: Path) -> None:
    index = get_graph_index(graph)
    page = service.query_blocks(index, EVERYTHING, limit=2)
    reset_graph_indexes_for_tests()  # a new process builds a new index over the same files
    restarted = get_graph_index(graph)
    assert restarted.generation == index.generation  # the counter alone would not tell them apart
    refused = service.query_blocks(restarted, EVERYTHING, limit=2, cursor=page["next_cursor"])
    assert error_code(refused) == "cursor_expired"


def test_cursor_survives_when_nothing_changed(graph: Path) -> None:
    index = get_graph_index(graph)
    page = service.query_blocks(index, EVERYTHING, limit=2)
    later = time.time_ns() + 5_000_000_000
    os.utime(graph / DAY, ns=(later, later))  # touched, same bytes
    index.refresh()
    assert service.query_blocks(index, EVERYTHING, limit=2, cursor=page["next_cursor"])["ok"]


@pytest.mark.parametrize("cursor", ["1", "0:12", "abc", "a.b.c.d", "x.1.y.-1", "x.1.y.1-2", "...."])
def test_malformed_cursors_are_rejected(graph: Path, cursor: str) -> None:
    index = get_graph_index(graph)
    assert error_code(service.query_blocks(index, EVERYTHING, cursor=cursor)) == "invalid_cursor"
    assert error_code(service.list_pages(index, cursor=cursor)) == "invalid_cursor"
    assert (
        error_code(service.read_pages(index, refs=["2031-01-10"], cursor=cursor))
        == "invalid_cursor"
    )
    assert error_code(service.get_references(index, "Hub", cursor=cursor)) == "invalid_cursor"


# -- size: every result is bounded, and says what it left out ----------------------


def test_large_outline_is_paged_by_top_level_block_under_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = 400
    text = "".join(
        f"- root {n:04d}\n\t- child a of {n:04d}\n\t- child b of {n:04d}\n" for n in range(roots)
    )
    graph = small_graph(tmp_path / "graph", {"pages/Outline.md": text})
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 24_000)
    index = get_graph_index(graph)
    seen: list[str] = []
    children = 0
    cursor = None
    calls = 0
    while True:
        page = service.read_pages(index, refs=["Outline"], content="outline", cursor=cursor)
        assert page["ok"], page
        assert_within_ceiling(page)
        calls += 1
        (item,) = page["items"]
        for node in item["outline"]:
            seen.append(node["heading"])
            assert "children_truncated" not in node
            children += len(node["children"])
        cursor = page["next_cursor"]
        assert item["truncated"] is (cursor is not None)
        if cursor is None:
            break
        assert page["stopped_by"] == "response_bytes"
    assert calls > 3
    assert seen == [f"root {n:04d}" for n in range(roots)] and children == 2 * roots


def test_one_oversized_subtree_is_pruned_with_markers_and_still_makes_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = (
        "- only root\n" + "".join(f"\t- child {n:04d}\n" for n in range(1500)) + "- second root\n"
    )
    graph = small_graph(tmp_path / "graph", {"pages/Wide.md": text})
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 24_000)
    index = get_graph_index(graph)
    first = service.read_pages(index, refs=["Wide"], content="outline")
    assert_within_ceiling(first)
    (root,) = first["items"][0]["outline"]
    assert root["heading"] == "only root" and root["child_count"] == 1500
    assert root["children_truncated"] is True and root["children_total"] == 1500
    assert 0 < len(root["children"]) < 1500
    assert [c["heading"] for c in root["children"]] == [
        f"child {n:04d}" for n in range(len(root["children"]))
    ]
    # The next page continues with the next top-level block instead of repeating this one.
    second = service.read_pages(
        index, refs=["Wide"], content="outline", cursor=first["next_cursor"]
    )
    assert [n["heading"] for n in second["items"][0]["outline"]] == ["second root"]
    assert second["next_cursor"] is None


def test_context_lists_are_capped_with_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "- parent\n" + "".join(f"\t- child {n:02d}\n" for n in range(12))
    text += "".join(f"- sibling {n:02d}\n" for n in range(9))
    graph = small_graph(tmp_path / "graph", {"pages/Lists.md": text})
    monkeypatch.setattr(service, "MAX_INCLUDE_ITEMS", 5)
    index = get_graph_index(graph)
    block = service.get_block(
        index, "pages/Lists.md#L1", include=["children", "following_siblings", "ancestors"]
    )["block"]
    assert len(block["children"]) == 5 and block["children_truncated"] is True
    assert block["children_total"] == 12 == block["child_count"]
    assert len(block["following_siblings"]) == 5 and block["following_siblings_total"] == 9
    assert block["ancestors"] == [] and "ancestors_truncated" not in block
    found = service.query_blocks(index, {"text": "parent"}, include=["children"])["items"][0]
    assert found["children_total"] == 12 and len(found["children"]) == 5


def test_high_degree_references_are_paged_in_every_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linkers = 120
    targets = 90
    assets = 40
    files = {
        "pages/Hub.md": "ref:: "
        + ", ".join(f"[[Target {n:03d}]]" for n in range(5))
        + "\n\n"
        + "".join(
            f"- to [[Target {n:03d}]] ![a](../assets/file_{n % assets:03d}.pdf)\n"
            for n in range(targets)
        ),
        "pages/Property Linker.md": "related:: [[Hub]]\n\n- body\n",
    }
    for n in range(linkers):
        files[f"journals/2031_03_{n % 28 + 1:02d}.md"] = (
            files.get(f"journals/2031_03_{n % 28 + 1:02d}.md", "")
            + f"- entry {n:03d} mentions [[Hub]]\n"
        )
    graph = small_graph(tmp_path / "graph", files)
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 30_000)
    index = get_graph_index(graph)
    collected: dict[str, list[str]] = {
        "incoming": [],
        "page_level": [],
        "pages": [],
        "attachments": [],
    }
    cursor = None
    calls = 0
    totals: dict[str, Any] = {}
    while True:
        page = service.get_references(index, "Hub", limit=25, cursor=cursor)
        assert page["ok"], page
        assert_within_ceiling(page)
        calls += 1
        seen_totals = {
            "incoming": page["incoming_total"],
            "page_level": page["incoming_page_level_total"],
            **page["outgoing_totals"],
        }
        assert totals in ({}, seen_totals)
        totals = seen_totals
        assert all(len(part) <= 25 for part in (page["incoming"], page["outgoing"]["pages"]))
        collected["incoming"] += [item["ref"] for item in page["incoming"]]
        collected["page_level"] += [
            item["document"]["path"] for item in page["incoming_page_level"]
        ]
        collected["pages"] += [item["name"] for item in page["outgoing"]["pages"]]
        collected["attachments"] += [item["path"] for item in page["outgoing"]["attachments"]]
        cursor = page["next_cursor"]
        if cursor is None:
            assert page["stopped_by"] is None
            break
        assert page["stopped_by"] in {"limit", "response_bytes"}
    assert calls > 4
    assert totals == {
        "incoming": linkers,
        "page_level": 1,
        "pages": targets,
        "blocks": 0,
        "attachments": assets,
    }
    assert len(collected["incoming"]) == len(set(collected["incoming"])) == linkers
    assert collected["page_level"] == ["pages/Property Linker.md"]
    assert collected["pages"] == [f"Target {n:03d}" for n in range(targets)]
    assert sorted(collected["attachments"]) == [f"assets/file_{n:03d}.pdf" for n in range(assets)]


def test_origins_of_one_reference_are_capped_with_a_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "".join(f"- again [[Same Target]] {n}\n" for n in range(30))
    graph = small_graph(tmp_path / "graph", {"pages/Repeats.md": text})
    monkeypatch.setattr(service, "MAX_INCLUDE_ITEMS", 7)
    index = get_graph_index(graph)
    (entry,) = service.get_references(index, "Repeats", direction="outgoing")["outgoing"]["pages"]
    assert len(entry["from"]) == 7 and entry["from_truncated"] is True and entry["from_total"] == 30


def join_markdown(pages: list[dict[str, Any]]) -> str:
    """Rejoin the pieces of one file exactly as the contract describes."""
    text = ""
    previous_partial = False
    for position, page in enumerate(pages):
        (item,) = page["items"]
        if position and not previous_partial:
            text += "\n"
        text += item["markdown"]
        previous_partial = "last_line_to_char" in item.get("markdown_partial", {})
    return text


def test_worst_case_json_line_is_returned_in_pieces_under_the_real_ceiling(tmp_path: Path) -> None:
    # Control characters take six bytes each in JSON; quotes and backslashes take two.
    hostile = "\x01" * 90_000 + '"\\' * 20_000
    body = f"- before\n- {hostile}\n- after\n"
    graph = small_graph(tmp_path / "graph", {"pages/Hostile.md": body})
    index = get_graph_index(graph)
    pages: list[dict[str, Any]] = []
    cursor = None
    while True:
        page = service.read_pages(index, refs=["Hostile"], max_chars=60_000, cursor=cursor)
        assert page["ok"], page
        assert_within_ceiling(page)
        pages.append(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert len(pages) > 3
    assert any("last_line_to_char" in p["items"][0].get("markdown_partial", {}) for p in pages)
    assert join_markdown(pages) == body.rstrip("\n")


def test_oversized_block_and_property_are_cut_with_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_value = "v" * 30_000
    long_text = "\n".join(f"  line {n} " + "t" * 200 for n in range(400))
    body = f"- record\n  note:: {long_value}\n- big block\n{long_text}\n- small\n"
    graph = small_graph(tmp_path / "graph", {"pages/Big.md": body})
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 20_000)
    index = get_graph_index(graph)

    summary = service.query_blocks(index, {"page": "Big"}, limit=1)
    assert_within_ceiling(summary)
    (record,) = summary["items"]
    (note,) = [p for p in record["properties"] if p["key"] == "note"]
    assert note["value_truncated"] is True and note["value_chars"] == 30_000
    assert long_value.startswith(note["value"]) and "properties" in record["truncated_fields"]
    assert summary["next_cursor"] is not None  # the other blocks are on later pages

    block = service.get_block(index, "pages/Big.md#L3")
    assert_within_ceiling(block)
    cut = block["block"]
    assert cut["markdown_truncated"] is True and "markdown" in cut["truncated_fields"]
    assert cut["markdown"] and body.split("\n", 2)[2].startswith(cut["markdown"])
    # The lines are still reported, so the whole text can be read with read_pages.
    assert cut["lines"] == {"start": 3, "end": 403, "subtree_end": 403}

    full = service.query_blocks(index, {"page": "Big"}, detail="full", limit=50)
    assert_within_ceiling(full)
    assert full["total"] == 3 and len(full["items"]) < 3 and full["next_cursor"]
    assert full["stopped_by"] in {"max_chars", "response_bytes"}


def test_page_listing_is_paged_by_bytes_as_well_as_by_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {f"pages/Page {n:03d}.md": f"note:: {'n' * 300}\n\n- body {n}\n" for n in range(120)}
    graph = small_graph(tmp_path / "graph", files)
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 16_000)
    index = get_graph_index(graph)
    titles: list[str] = []
    cursor = None
    while True:
        page = service.list_pages(index, kind="page", limit=500, cursor=cursor)
        assert page["ok"] and page["total"] == 120
        assert_within_ceiling(page)
        titles += [item["title"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break
        assert page["stopped_by"] == "response_bytes"
    assert titles == [f"Page {n:03d}" for n in range(120)]


def test_a_result_over_the_ceiling_becomes_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    @service.bounded
    def unforeseen() -> dict[str, Any]:
        return service.ok(blob="x" * 5000)

    assert unforeseen()["ok"] is True
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 1000)
    refused = unforeseen()
    assert error_code(refused) == "response_too_large"
    assert refused["error"]["details"]["max_response_bytes"] == 1000


def test_overview_reports_the_limits_it_enforces(graph: Path) -> None:
    limits = service.graph_overview(get_graph_index(graph))["limits"]
    assert limits["max_response_bytes"] == service.MAX_RESPONSE_BYTES
    assert limits["max_include_items"] == service.MAX_INCLUDE_ITEMS
    assert limits["max_document_bytes"] == index_module.MAX_DOCUMENT_BYTES


# -- review of the fix branch: identity, resolution, reference entries, outline bytes --


@pytest.mark.skipif(not reader.CTIME_IS_CHANGE_TIME, reason="needs a change time (POSIX ctime)")
def test_rewrite_between_the_read_and_the_path_check_is_never_cached(
    graph: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = get_graph_index(graph)
    path = graph / DAY
    original = path.read_bytes()
    replacement = b"- gamma one\n- gamma two\n"
    assert len(replacement) == len(original)
    path.write_bytes(b"- alpha 111\n- alpha 222\n")  # make the index read the file again
    real_fstat = os.fstat
    calls = {"fstat": 0}

    def fstat_then_another_writer(descriptor: int) -> os.stat_result:
        info = real_fstat(descriptor)
        calls["fstat"] += 1
        if calls["fstat"] == 2:
            # The read of the first attempt is complete. Before the reader looks at the
            # path again, another program rewrites the file in place with the same
            # length and puts the old mtime back.
            before = os.lstat(path)
            time.sleep(0.05)
            with path.open("r+b") as handle:
                handle.write(replacement)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return info

    monkeypatch.setattr(reader.os, "fstat", fstat_then_another_writer)
    result = read_document_bytes(path, graph)
    # The first attempt is discarded; what is returned is the file as it now is, under
    # a hint that describes exactly those bytes.
    assert result.data == replacement and calls["fstat"] == 4
    assert result.hint == stat_hint(os.lstat(path))

    calls["fstat"] = 0
    path.write_bytes(b"- alpha 333\n- alpha 444\n")
    index.refresh()
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "gamma one",
        "gamma two",
    ]
    index.refresh()
    assert headings(service.query_blocks(index, {"page": "2031-01-10"})) == [
        "gamma one",
        "gamma two",
    ]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_a_directory_swapped_for_a_link_does_not_redirect_a_read(tmp_path: Path) -> None:
    graph = small_graph(tmp_path / "graph", {"pages/deep/Inside.md": "- inside\n"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "Inside.md").write_text("- secret outside the graph\n", encoding="utf-8")
    index = get_graph_index(graph)
    assert headings(service.query_blocks(index, {"text": "inside"})) == ["inside"]
    path = graph / "pages" / "deep" / "Inside.md"
    (graph / "pages" / "deep").rename(graph / "pages" / "deep.moved")
    os.symlink(outside, graph / "pages" / "deep")
    # A path that now runs through a link is refused by the reader itself.
    with pytest.raises(DocumentReadError) as refused:
        read_document_bytes(path, graph)
    assert refused.value.reason in {reader.SYMLINK_IN_PATH, reader.OUTSIDE_GRAPH}
    index.refresh()
    assert headings(service.query_blocks(index, {"text": "secret"})) == []


def unreadable(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Make reads of the named files fail, as a sync client holding them would."""
    original = index_module.read_document_bytes

    def failing(path: Path, root: Path, **kwargs: Any) -> Any:
        if path.name in names:
            raise DocumentReadError(reader.READ_FAILED)
        return original(path, root, **kwargs)

    monkeypatch.setattr(index_module, "read_document_bytes", failing)


ALIAS_FILES = {
    "pages/Alpha.md": "- alpha body\n",
    "pages/Beta.md": "alias:: Alpha\n\n- beta body\n",
    "journals/2031_05_01.md": "- a note about [[Alpha]]\n",
}


@pytest.mark.parametrize("read_before", [True, False])
def test_an_unreadable_page_is_not_answered_by_another_pages_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_before: bool
) -> None:
    graph = small_graph(tmp_path / "graph", ALIAS_FILES)
    if read_before:
        index = get_graph_index(graph)
        assert index.resolve("Alpha").doc.rel_path == "pages/Alpha.md"  # type: ignore[union-attr]
        (graph / "pages" / "Alpha.md").write_text("- alpha changed\n", encoding="utf-8")
    unreadable(monkeypatch, "Alpha.md")
    index = get_graph_index(graph)
    beta_before = (graph / "pages" / "Beta.md").read_bytes()

    resolution = index.resolve("Alpha")
    assert resolution.doc is None and resolution.tier == "title"
    assert [u.rel_path for u in resolution.unavailable] == ["pages/Alpha.md"]
    assert index.resolve("Beta").doc.rel_path == "pages/Beta.md"  # type: ignore[union-attr]

    (item,) = service.read_pages(index, refs=["Alpha"])["items"]
    assert item["status"] == "unavailable" and item["path"] == "pages/Alpha.md"
    assert "markdown" not in item
    assert error_code(service.get_references(index, "Alpha")) == "document_unavailable"
    assert error_code(service.query_blocks(index, {"page": "Alpha"})) == "document_unavailable"
    resolved = service.resolve_reference(index, "Alpha")
    assert resolved["matches"] == [] and resolved["safe_to_create_page"] is False
    assert [u["path"] for u in resolved["unavailable"]] == ["pages/Alpha.md"]
    # The link in the journal still means the page called Alpha, not the page with that alias.
    assert service.get_references(index, "Beta", direction="incoming")["incoming_total"] == 0

    for dry_run in (True, False):
        refused = mutations.append_blocks(
            index, "Alpha", [{"text": "must not land"}], dry_run=dry_run
        )
        assert error_code(refused) == "document_unavailable"
        assert refused["error"]["details"]["path"] == "pages/Alpha.md"
    assert error_code(mutations.create_page(index, title="Alpha", dry_run=False)) in {
        "document_unavailable",
        "already_exists",
    }
    assert (graph / "pages" / "Beta.md").read_bytes() == beta_before
    # Writing to the alias holder under its own name still works.
    assert mutations.append_blocks(index, "Beta", [{"text": "fine"}], dry_run=True)["ok"]


def test_names_and_ids_last_seen_in_an_unreadable_file_stay_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = "44444444-4444-4444-8444-444444444444"
    graph = small_graph(
        tmp_path / "graph",
        {
            "pages/Gamma.md": f"alias:: Delta\n\n- gamma block\n  id:: {shared}\n",
            "pages/Délta.md": "- accented lookalike\n",
            "pages/Copy.md": f"- copied block\n  id:: {shared}\n",
        },
    )
    index = get_graph_index(graph)
    assert index.resolve("Delta").doc.rel_path == "pages/Gamma.md"  # type: ignore[union-attr]
    assert index.resolve_block(shared) == (None, "block_id_ambiguous")
    unreadable(monkeypatch, "Gamma.md")
    (graph / "pages" / "Gamma.md").write_text("- rewritten\n", encoding="utf-8")
    index.refresh()

    # 'Delta' was Gamma's alias. The accent-insensitive lookalike must not take its place.
    resolution = index.resolve("Delta")
    assert resolution.doc is None and resolution.tier == "alias"
    assert [u.rel_path for u in resolution.unavailable] == ["pages/Gamma.md"]
    assert error_code(mutations.append_blocks(index, "Delta", [{"text": "x"}], dry_run=False)) == (
        "document_unavailable"
    )
    # The id had two holders. With one unreadable it must not quietly mean the other.
    assert index.resolve_block(shared) == (None, "document_unavailable")
    assert error_code(service.get_block(index, shared)) == "document_unavailable"
    refused = mutations.update_block(index, shared, text="overwritten", dry_run=False)
    assert error_code(refused) == "document_unavailable"
    assert (graph / "pages" / "Copy.md").read_text(encoding="utf-8").startswith("- copied block\n")
    resolved = service.resolve_reference(index, shared)
    assert resolved["matches"] == [] and resolved["unavailable"][0]["path"] == "pages/Gamma.md"
    # Still refused on later calls, while the file stays unreadable.
    index.refresh()
    assert index.resolve("Delta").doc is None
    assert index.resolve_block(shared) == (None, "document_unavailable")
    # Nothing remembered about the file is ever returned.
    described = index.unavailable("pages/Gamma.md").describe()  # type: ignore[union-attr]
    assert set(described) == {"path", "kind", "title", "journal_date", "status", "reason"}


def test_oversized_reference_entries_keep_their_identity_and_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_name = "Long " + "n" * 9000
    long_asset = "assets/" + "a" * 9000 + ".pdf"
    cited = "55555555-5555-4555-8555-555555555555"
    files = {
        "pages/Source.md": (
            f"- first [[Short One]]\n- second [[{long_name}]]\n- third [[Short Two]]\n"
            f"- fourth ![x](../{long_asset})\n- fifth (({cited}))\n"
        ),
        "pages/Cited.md": f"- cited block {'c' * 9000}\n  id:: {cited}\n",
    }
    graph = small_graph(tmp_path / "graph", files)
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 6000)
    index = get_graph_index(graph)
    pages: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    attachments: list[dict[str, Any]] = []
    cursor = None
    while True:
        page = service.get_references(index, "Source", direction="outgoing", cursor=cursor)
        assert page["ok"], page
        assert_within_ceiling(page)
        pages += page["outgoing"]["pages"]
        blocks += page["outgoing"]["blocks"]
        attachments += page["outgoing"]["attachments"]
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert page["outgoing_totals"] == {"pages": 3, "blocks": 1, "attachments": 1}
    assert [p["name"] for p in pages][0::2] == ["Short One", "Short Two"]

    long_page = pages[1]
    assert long_name.startswith(long_page["name"]) and long_page["name_truncated"] is True
    assert long_page["name_chars"] == len(long_name)
    assert long_page["name_sha256"] == hashlib.sha256(long_name.encode()).hexdigest()
    assert long_page["from"] == ["pages/Source.md#L2"] and "resolved" in long_page

    (asset,) = attachments
    assert long_asset.startswith(asset["path"]) and asset["path_chars"] == len(long_asset)
    assert asset["path_sha256"] == hashlib.sha256(long_asset.encode()).hexdigest()
    assert asset["exists"] is False and asset["from"] == ["pages/Source.md#L4"]

    (block,) = blocks
    assert (
        block["uuid"] == cited
        and block["status"] == "ok"
        and block["from"] == ["pages/Source.md#L5"]
    )
    assert block["resolved"]["ref"] == cited
    assert block["resolved"]["document"]["path"] == "pages/Cited.md"
    assert block["resolved"]["lines"] == {"start": 1, "end": 2, "subtree_end": 2}


def test_a_requested_reference_too_long_for_a_page_is_still_named(
    graph: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 6000)
    index = get_graph_index(graph)
    wanted = "No such page " + "z" * 20_000
    result = service.read_pages(index, refs=[wanted])
    assert_within_ceiling(result)
    (item,) = result["items"]
    assert item["status"] == "missing" and wanted.startswith(item["requested"])
    assert item["requested_chars"] == len(wanted) and item["requested_truncated"] is True


def test_outline_of_many_small_blocks_pages_under_the_real_ceiling(tmp_path: Path) -> None:
    # Small nodes make the bytes of the nesting itself a large share of the result.
    roots = 900
    text = "".join(f"- r{n}\n\t- a\n\t- b\n\t\t- c\n" for n in range(roots))
    graph = small_graph(tmp_path / "graph", {"pages/Dense.md": text})
    index = get_graph_index(graph)
    seen: list[str] = []
    nodes = 0
    cursor = None
    calls = 0

    def count(node: dict[str, Any]) -> int:
        return 1 + sum(count(child) for child in node.get("children", []))

    while True:
        page = service.read_pages(index, refs=["Dense"], content="outline", cursor=cursor)
        assert page["ok"], page.get("error")
        assert_within_ceiling(page)
        calls += 1
        (item,) = page["items"]
        assert item["outline"], "a page must make progress"
        seen += [node["heading"] for node in item["outline"]]
        nodes += sum(count(node) for node in item["outline"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert calls > 3
    assert seen == [f"r{n}" for n in range(roots)] and nodes == 4 * roots


def test_many_small_files_page_under_the_ceiling_in_every_content_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = [f"2031_{month:02d}_{day:02d}" for month in (6, 7, 8, 9) for day in range(1, 29)]
    graph = small_graph(tmp_path / "graph", {f"journals/{d}.md": f"- {d}\n" for d in days})
    monkeypatch.setattr(service, "MAX_RESPONSE_BYTES", 20_000)
    index = get_graph_index(graph)
    for content in ("markdown", "outline", "none"):
        paths: list[str] = []
        cursor = None
        while True:
            page = service.read_pages(
                index, date_from="2031-06-01", date_to="2031-09-30", content=content, cursor=cursor
            )
            assert page["ok"], (content, page.get("error"))
            assert_within_ceiling(page)
            assert page["items"]
            paths += [item["path"] for item in page["items"]]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert paths == [f"journals/{d}.md" for d in days], content


def test_the_first_result_of_a_query_respects_max_chars(tmp_path: Path) -> None:
    body = "- long block\n" + "".join(f"  line {n} {'x' * 60}\n" for n in range(200)) + "- next\n"
    graph = small_graph(tmp_path / "graph", {"pages/Text.md": body})
    index = get_graph_index(graph)
    result = service.query_blocks(index, {"page": "Text"}, detail="full", max_chars=500)
    first = result["items"][0]
    assert first["markdown_truncated"] is True and "markdown" in first["truncated_fields"]
    assert body.startswith(first["markdown"]) and first["markdown"].endswith("x" * 60)
    assert first["lines"] == {"start": 1, "end": 201, "subtree_end": 201}
    assert sum(len(item["markdown"]) for item in result["items"]) <= 500
    # Without a budget problem the same block comes back whole and unmarked.
    whole = service.query_blocks(index, {"page": "Text"}, detail="full", max_chars=60_000)
    assert "markdown_truncated" not in whole["items"][0]
    assert whole["items"][0]["markdown"] == body.split("- next")[0].rstrip("\n")


def test_a_config_change_that_keeps_size_and_mtime_is_found_by_verify(tmp_path: Path) -> None:
    files = {
        "journals/2031_01_10.md": "- in journals\n",
        "diary/2031_01_10.md": "- in the diary\n",
    }
    graph = small_graph(tmp_path / "graph", files)
    config = graph / "logseq" / "config.edn"
    config.write_text('{:journals-directory "journals"}\n', encoding="utf-8")
    index = get_graph_index(graph)
    assert headings(service.query_blocks(index, {"source": "journals"})) == ["in journals"]
    before = os.lstat(config)
    replacement = '{:journals-directory "diary"}   \n'
    assert len(replacement) == before.st_size
    with config.open("r+b") as handle:
        handle.write(replacement.encode())
    os.utime(config, ns=(before.st_atime_ns, before.st_mtime_ns))
    index.refresh(verify=True)
    assert index.layout.describe()["journals_directory"] == "diary"
    assert headings(service.query_blocks(index, {"source": "journals"})) == ["in the diary"]


# -- write tools respect what the index knows about unreadable files -----------------


HELD = "66666666-6666-4666-8666-666666666666"


def test_an_id_held_by_an_unreadable_file_cannot_be_given_to_another_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = small_graph(
        tmp_path / "graph",
        {
            "pages/Holder.md": f"- holder block\n  id:: {HELD}\n",
            "pages/Other.md": "- other block\n",
        },
    )
    index = get_graph_index(graph)
    unreadable(monkeypatch, "Holder.md")
    (graph / "pages" / "Holder.md").write_text(
        f"- holder block, edited\n  id:: {HELD}\n", encoding="utf-8"
    )
    index.refresh()
    assert index.blocks_with_id(HELD) == [] and index.unavailable("pages/Holder.md") is not None
    other_before = (graph / "pages" / "Other.md").read_bytes()

    # An id chosen by the caller: refused in preview and when applying.
    for dry_run in (True, False):
        appended = mutations.append_blocks(
            index, "Other", [{"text": "new", "properties": {"id": HELD}}], dry_run=dry_run
        )
        assert error_code(appended) == "document_unavailable", appended
        assert appended["error"]["details"]["path"] == "pages/Holder.md"
        created = mutations.create_page(
            index,
            title="Fresh",
            blocks=[{"text": "x", "properties": {"id": HELD}}],
            dry_run=dry_run,
        )
        assert error_code(created) == "document_unavailable"
        updated = mutations.update_block(
            index,
            "pages/Other.md#L1",
            set_properties={"id": HELD},
            expected_sha256=index.document("pages/Other.md").sha256,  # type: ignore[union-attr]
            dry_run=dry_run,
        )
        assert not updated["ok"]
    assert (graph / "pages" / "Other.md").read_bytes() == other_before
    assert not (graph / "pages" / "Fresh.md").exists()

    # The check under the commit lock knows about unreadable files too.
    refusal = mutations._id_refusal(index, HELD, chosen=False)
    assert refusal is not None and refusal.kind == "held_by_unreadable"
    assert refusal.path == "pages/Holder.md"
    change = mutations._Change(
        "append_blocks",
        "pages/Late.md",
        "page",
        None,
        f"- late\n  id:: {HELD}\n".encode(),
        {},
        [HELD],
        None,
    )
    late = mutations._commit(index, change, dry_run=False)
    assert error_code(late) == "id_conflict" and not (graph / "pages" / "Late.md").exists()

    # A derived id never lands on the held one, and other writes still work.
    derived = iter([HELD, "77777777-7777-4777-8777-777777777777"])
    with monkeypatch.context() as patched:
        patched.setattr(mutations.uuid_module, "uuid5", lambda *_args: next(derived))
        assert mutations._Ids(index, "seed").mint() == "77777777-7777-4777-8777-777777777777"
    assert mutations.append_blocks(index, "Other", [{"text": "plain"}], dry_run=True)["ok"]

    # When the file is readable again the id is simply in use, as before.
    monkeypatch.undo()
    index.refresh()
    taken = mutations.append_blocks(
        index, "Other", [{"text": "new", "properties": {"id": HELD}}], dry_run=True
    )
    assert error_code(taken) == "invalid_property"
    assert len(index.blocks_with_id(HELD)) == 1 and index.duplicate_ids() == {}


def test_a_chosen_id_is_refused_while_a_never_read_file_could_hold_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = small_graph(
        tmp_path / "graph",
        {
            "pages/Hidden.md": f"- hidden block\n  id:: {HELD}\n",
            "pages/Other.md": "- other block\n",
        },
    )
    unreadable(monkeypatch, "Hidden.md")
    index = get_graph_index(graph)  # Hidden.md has never been read by this index
    assert index.documents_with_unseen_ids() == [("pages/Hidden.md", "unavailable", "read_failed")]
    for dry_run in (True, False):
        refused = mutations.append_blocks(
            index, "Other", [{"text": "new", "properties": {"id": HELD}}], dry_run=dry_run
        )
        assert error_code(refused) == "document_unavailable"
        assert refused["error"]["details"]["path"] == "pages/Hidden.md"
    # An id the server derives is tied to the file and position, so it stays allowed.
    assert mutations.update_block(
        index,
        "pages/Other.md#L1",
        persist_id=True,
        expected_sha256=index.document("pages/Other.md").sha256,  # type: ignore[union-attr]
        dry_run=True,
    )["ok"]


def test_append_does_not_read_an_unresolvable_block_reference_as_a_page_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = small_graph(
        tmp_path / "graph",
        {
            "pages/Holder.md": f"- holder block\n  id:: {HELD}\n",
            f"pages/{HELD}.md": "- a page whose title is that id\n",
            "pages/Aliased.md": f"alias:: (({HELD}))\n\n- a page with the reference as alias\n",
        },
    )
    index = get_graph_index(graph)
    titled = graph / "pages" / f"{HELD}.md"
    before = {path: path.read_bytes() for path in (titled, graph / "pages" / "Aliased.md")}
    # Readable: the reference means the block.
    preview = mutations.append_blocks(index, HELD, [{"text": "child"}], dry_run=True)
    assert preview["ok"] and preview["path"] == "pages/Holder.md"

    unreadable(monkeypatch, "Holder.md")
    (graph / "pages" / "Holder.md").write_text(f"- edited\n  id:: {HELD}\n", encoding="utf-8")
    index.refresh()
    for target in (HELD, f"(({HELD}))"):
        for dry_run in (True, False):
            refused = mutations.append_blocks(index, target, [{"text": "child"}], dry_run=dry_run)
            assert error_code(refused) == "document_unavailable", refused
            assert refused["error"]["details"]["path"] == "pages/Holder.md"
    assert {path: path.read_bytes() for path in before} == before

    # The same id in two readable files is ambiguous, and is not a page name either.
    monkeypatch.undo()
    (graph / "pages" / "Twin.md").write_text(f"- twin\n  id:: {HELD}\n", encoding="utf-8")
    index.refresh()
    for dry_run in (True, False):
        ambiguous = mutations.append_blocks(index, HELD, [{"text": "child"}], dry_run=dry_run)
        assert error_code(ambiguous) == "block_id_ambiguous"
    assert {path: path.read_bytes() for path in before} == before


CHOSEN = "88888888-8888-4888-8888-888888888888"


def choose_id(index: GraphIndex, dry_run: bool) -> dict[str, Any]:
    return mutations.append_blocks(
        index, "Other", [{"text": "new", "properties": {"id": CHOSEN}}], dry_run=dry_run
    )


def test_a_file_that_appears_unreadable_before_the_commit_stops_a_chosen_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = small_graph(tmp_path / "graph", {"pages/Other.md": "- other block\n"})
    index = get_graph_index(graph)
    other = graph / "pages" / "Other.md"
    before = other.read_bytes()
    assert choose_id(index, dry_run=True)["ok"]  # nothing stands in the way yet

    # Between the reservation of the id and the commit, a sync client delivers a file
    # nobody has read, which holds the same id and cannot be read at that moment.
    unreadable(monkeypatch, "Arrived.md")
    real_commit = mutations._commit
    reserved: list[list[str]] = []

    def commit_after_sync(index: GraphIndex, change: Any, dry_run: bool) -> dict[str, Any]:
        reserved.append(list(change.chosen_ids))
        (graph / "pages" / "Arrived.md").write_text(
            f"- arrived\n  id:: {CHOSEN}\n", encoding="utf-8"
        )
        return real_commit(index, change, dry_run)

    monkeypatch.setattr(mutations, "_commit", commit_after_sync)
    refused = choose_id(index, dry_run=False)
    assert reserved == [[CHOSEN]]  # the id was reserved before the file appeared
    assert error_code(refused) == "document_unavailable"
    assert refused["error"]["details"]["path"] == "pages/Arrived.md"
    assert other.read_bytes() == before

    # The same sequence with an id the server derives goes through: that id is tied to
    # the file being written and cannot be in the file that arrived.
    derived = mutations.update_block(
        index,
        "pages/Other.md#L1",
        persist_id=True,
        expected_sha256=index.document("pages/Other.md").sha256,  # type: ignore[union-attr]
        dry_run=False,
    )
    assert derived["ok"] and derived["applied"] is True
    assert reserved[-1] == []


def test_a_changed_file_that_became_unreadable_may_hold_ids_nobody_saw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = small_graph(
        tmp_path / "graph",
        {"pages/Known.md": "- known block\n", "pages/Other.md": "- other block\n"},
    )
    index = get_graph_index(graph)  # Known.md is read, and has no ids
    unreadable(monkeypatch, "Known.md")
    (graph / "pages" / "Known.md").write_text(f"- known block\n  id:: {CHOSEN}\n", encoding="utf-8")
    index.refresh()
    # What is remembered of Known.md is its earlier revision, without this id.
    assert index.unavailable_with_block_id(CHOSEN) == []
    assert index.documents_with_unseen_ids() == [("pages/Known.md", "unavailable", "read_failed")]
    before = (graph / "pages" / "Other.md").read_bytes()
    for dry_run in (True, False):
        refused = choose_id(index, dry_run=dry_run)
        assert error_code(refused) == "document_unavailable"
        assert refused["error"]["details"]["path"] == "pages/Known.md"
    assert (graph / "pages" / "Other.md").read_bytes() == before

    monkeypatch.undo()
    index.refresh()
    assert error_code(choose_id(index, dry_run=True)) == "invalid_property"  # now simply in use


def test_a_chosen_id_is_refused_while_a_file_cannot_be_parsed(tmp_path: Path) -> None:
    graph = small_graph(tmp_path / "graph", {"pages/Other.md": "- other block\n"})
    (graph / "pages" / "Broken.md").write_bytes(b"- \xff\xfe\n  id:: " + CHOSEN.encode() + b"\n")
    index = get_graph_index(graph)
    assert index.documents_with_unseen_ids() == [("pages/Broken.md", "unparseable", "invalid_utf8")]
    before = (graph / "pages" / "Other.md").read_bytes()
    for dry_run in (True, False):
        refused = choose_id(index, dry_run=dry_run)
        assert error_code(refused) == "document_unparseable"
        assert refused["error"]["details"]["path"] == "pages/Broken.md"
    assert (graph / "pages" / "Other.md").read_bytes() == before
    # Ordinary writes and derived ids are not affected.
    assert mutations.append_blocks(index, "Other", [{"text": "plain"}], dry_run=True)["ok"]
    (graph / "pages" / "Broken.md").unlink()
    index.refresh()
    applied = choose_id(index, dry_run=False)
    assert applied["ok"] and applied["applied"] is True
    assert len(index.blocks_with_id(CHOSEN)) == 1
