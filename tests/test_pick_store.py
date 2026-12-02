from __future__ import annotations

import json

import pytest

from src.pick import parse_selection
from src.pick_store import PickStore


def item(item_id: str, url: str, title: str = "T", source: str = "rss") -> dict:
    return {
        "id": item_id,
        "source_type": source,
        "title": title,
        "url": url,
        "published_at": "2026-11-25T00:00:00Z",
        "metadata": {},
        "processing": None,
    }


def scored(base: dict, score: float | None) -> dict:
    return {**base, "processing": {"analysis": {"score": score, "reason": "because", "summary": "s", "tags": []}}}


@pytest.fixture()
def store(tmp_path):
    return PickStore(tmp_path / "pick.db")


def test_upsert_dedupes_across_runs_by_id_and_url(store):
    first = store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "run1")
    assert first == {"added": 2, "duplicates": 0}

    # Same id again, and a different id carrying the same URL (tracking params ignored).
    again = store.upsert_items(
        [item("a", "https://x.com/1"), item("c", "https://X.com/2/?utm_source=feed")], "run2"
    )
    assert again == {"added": 0, "duplicates": 2}
    assert len(store.list_items(signature="s")) == 2


def test_seq_numbers_are_stable_and_global(store):
    store.upsert_items([item("a", "https://x.com/1")], "run1")
    store.upsert_items([item("b", "https://x.com/2")], "run2")
    rows = {r["seq"]: r for r in store.get_many([1, 2])}
    assert rows[1]["id"] == "a" and rows[2]["id"] == "b"


def test_score_state_and_stale_detection(store):
    base = item("a", "https://x.com/1")
    store.upsert_items([base, item("b", "https://x.com/2")], "run1")
    store.save_scored("a", scored(base, 7.5), signature="v1")

    states = {r["seq"]: r["state"] for r in store.list_items(signature="v1")}
    assert states == {1: "scored", 2: "unscored"}

    # A changed model/rubric signature makes the old score stale, not lost.
    states = {r["seq"]: r["state"] for r in store.list_items(signature="v2")}
    assert states[1] == "stale"
    assert [r["seq"] for r in store.list_items(signature="v2", status="stale")] == [1]
    assert [r["seq"] for r in store.list_items(signature="v1", status="unscored")] == [2]
    assert store.list_items(signature="v1", status="scored")[0]["score"] == 7.5


def test_filters_sort_and_search_are_safe(store):
    store.upsert_items(
        [item("a", "https://x.com/1", "Rust 100%_fast", "rss"), item("b", "https://x.com/2", "Other", "hackernews")], "r"
    )
    store.save_scored("b", scored(item("b", "https://x.com/2"), 9.0), signature="s")
    assert [r["source"] for r in store.list_items(signature="s", source="hackernews")] == ["hackernews"]
    assert [r["seq"] for r in store.list_items(signature="s", sort="score")] == [2, 1]
    # LIKE wildcards in the search text are matched literally.
    assert [r["seq"] for r in store.list_items(signature="s", query="100%_")] == [1]
    # A lone "%" matches only the title that literally contains one, not everything.
    assert [r["seq"] for r in store.list_items(signature="s", query="%")] == [1]
    # An injection-looking value is just text.
    assert store.list_items(signature="s", query="x' OR '1'='1") == []


def test_non_http_urls_are_not_exposed_as_links(store):
    store.upsert_items([item("a", "javascript:alert(1)")], "r")
    assert store.list_items(signature="s")[0]["url"] == ""


def test_parse_selection():
    assert parse_selection("3, 1,5-7,3") == [1, 3, 5, 6, 7]
    for bad in ("", "0", "a", "5-2", "1-99999"):
        with pytest.raises(ValueError):
            parse_selection(bad)
    json.dumps(parse_selection("1"))  # plain ints, JSON-safe


def tagged(base: dict, tags: list[str], score: float = 5.0) -> dict:
    return {
        **base,
        "processing": {"analysis": {"score": score, "reason": "r", "summary": "sum", "tags": tags}},
    }


def test_archive_hides_and_restores_without_losing_scores(store):
    a, b = item("a", "https://x.com/1"), item("b", "https://x.com/2")
    store.upsert_items([a, b], "r")
    store.save_scored("a", tagged(a, ["Rust"]), signature="s")

    assert store.set_archived([1], True) == 1
    assert [r["seq"] for r in store.list_items(signature="s")] == [2]  # default view hides archived
    archived = store.list_items(signature="s", archived="yes")
    assert [r["seq"] for r in archived] == [1] and archived[0]["archived"] is True
    assert archived[0]["score"] == 5.0  # score kept while archived
    assert len(store.list_items(signature="s", archived="any")) == 2

    assert store.set_archived([1], False) == 1
    assert [r["seq"] for r in store.list_items(signature="s")] == [2, 1]
    assert store.set_archived([], True) == 0


def test_tag_filter_is_case_and_hash_insensitive_and_ands(store):
    a, b, c = item("a", "https://x.com/1"), item("b", "https://x.com/2"), item("c", "https://x.com/3")
    store.upsert_items([a, b, c], "r")
    store.save_scored("a", tagged(a, ["Rust", "#Performance"]), signature="s")
    store.save_scored("b", tagged(b, ["rust", "Security"]), signature="s")
    # c stays unscored: it has no tags and must never match a tag filter.

    def seqs(**kw):
        return sorted(r["seq"] for r in store.list_items(signature="s", **kw))

    assert seqs(tags=["#RUST"]) == [1, 2]
    assert seqs(tags=["rust", "performance"]) == [1]  # both tags required
    assert seqs(tags=["security"]) == [2]
    assert seqs(tags=["nonexistent"]) == []
    assert seqs(tags=["x') OR 1=1 --"]) == []  # parameterised, not interpolated


def test_tag_facets_count_across_variants_and_ignore_unscored(store):
    a, b, c = item("a", "https://x.com/1"), item("b", "https://x.com/2"), item("c", "https://x.com/3")
    store.upsert_items([a, b, c], "r")
    store.save_scored("a", tagged(a, ["Rust", "Performance"]), signature="s")
    store.save_scored("b", tagged(b, ["rust"]), signature="s")
    facets = store.tag_facets(signature="s")
    assert facets[0]["key"] == "rust" and facets[0]["count"] == 2
    assert {f["key"] for f in facets} == {"rust", "performance"}
    store.set_archived([2], True)
    assert [f["count"] for f in store.tag_facets(signature="s") if f["key"] == "rust"] == [1]


def test_view_has_card_fields(store):
    a = {**item("a", "https://x.com/1"), "content": "<p>Hello   <b>world</b></p>", "metadata": {"feed_name": "Lobsters"}}
    store.upsert_items([a], "r")
    view = store.list_items(signature="s")[0]
    assert view["feed"] == "Lobsters" and view["excerpt"] == "Hello world" and view["tags"] == []
    store.save_scored("a", tagged(a, ["Rust"]), signature="s")
    view = store.list_items(signature="s")[0]
    assert view["summary"] == "sum" and view["tags"] == ["rust"]


def test_database_without_archived_column_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE items (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, url_key TEXT NOT NULL,
        source TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL, published_at TEXT, first_seen TEXT NOT NULL,
        last_seen TEXT NOT NULL, run_id TEXT, item_json TEXT NOT NULL, scored_json TEXT, score REAL, reason TEXT,
        scored_at TEXT, scored_sig TEXT);
        INSERT INTO items (id,url_key,source,title,url,first_seen,last_seen,item_json)
        VALUES ('a','k','rss','T','https://x.com/1','2026-01-01','2026-01-01','{"metadata":{}}');"""
    )
    conn.commit()
    conn.close()

    migrated = PickStore(path)
    rows = migrated.list_items(signature="s")
    assert len(rows) == 1 and rows[0]["archived"] is False
    PickStore(path)  # opening again is a no-op, not an error


# ---- configuration editor -------------------------------------------------------------------

@pytest.fixture()
def cfg_service(tmp_path, monkeypatch):
    from pathlib import Path

    from src.pick import PickService

    example = Path(__file__).resolve().parents[1] / "data" / "config.example.json"
    config = tmp_path / "config.json"
    config.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    service = PickService(runs_root=tmp_path / "mcp-runs")
    monkeypatch.setattr(service, "config_path", lambda: config)
    return service, config


def test_config_read_returns_file_text(cfg_service):
    service, config = cfg_service
    assert service.read_config_text() == {"path": str(config), "text": config.read_text(encoding="utf-8")}


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("{not json", "Not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ('{"ai": {"provider": "nonsense-provider"}}', "rejected by Horizon"),
    ],
)
def test_config_rejects_bad_input_without_touching_the_file(cfg_service, text, fragment):
    service, config = cfg_service
    before = config.read_bytes()
    with pytest.raises(ValueError, match=fragment):
        service.save_config_text(text)
    assert config.read_bytes() == before
    assert not (service.data_dir / "config-backups").exists()


def test_config_save_validates_backs_up_and_replaces_atomically(cfg_service):
    service, config = cfg_service
    original = json.loads(config.read_text(encoding="utf-8"))
    edited = json.loads(json.dumps(original))
    edited["sources"]["rss"].append({"name": "New feed", "url": "https://example.com/feed.xml", "enabled": True})

    result = service.save_config_text(json.dumps(edited))

    saved = json.loads(config.read_text(encoding="utf-8"))
    assert saved["sources"]["rss"][-1]["name"] == "New feed"
    assert result["saved"] is True and result["backup"].startswith("config-")
    backup = service.data_dir / "config-backups" / result["backup"]
    assert json.loads(backup.read_text(encoding="utf-8")) == original  # previous version kept
    assert not list(config.parent.glob(".config.*"))  # no temp files left behind


def test_config_backups_are_pruned(cfg_service, monkeypatch):
    service, config = cfg_service
    monkeypatch.setattr(type(service), "KEEP_BACKUPS", 3)
    backups = service.data_dir / "config-backups"
    backups.mkdir(parents=True)
    for i in range(6):
        (backups / f"config-2026010{i}T000000.json").write_text("{}", encoding="utf-8")
    service.save_config_text(config.read_text(encoding="utf-8"))
    kept = sorted(p.name for p in backups.glob("config-*.json"))
    assert len(kept) == 3 and kept[0] > "config-20260103"  # oldest ones removed


def test_config_too_large_is_rejected(cfg_service):
    service, _ = cfg_service
    with pytest.raises(ValueError, match="too large"):
        service.check_config_text(" " * 1_100_000)


def test_archive_counts(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2"), item("c", "https://x.com/3")], "r")
    assert store.archive_counts() == {"active": 3, "archived": 0}
    store.set_archived([1, 3], True)
    assert store.archive_counts() == {"active": 1, "archived": 2}


# ---- source picker --------------------------------------------------------------------------

def test_source_options_reflect_enabled_sources_in_config(tmp_path):
    from pathlib import Path

    from src.models import Config
    from src.pick import PickService
    from src.storage.manager import _expand_env_vars

    example = json.loads((Path(__file__).resolve().parents[1] / "data" / "config.example.json").read_text(encoding="utf-8"))
    example["sources"]["telegram"]["enabled"] = False
    config = Config.model_validate(_expand_env_vars(example))

    options = {o["id"]: o for o in PickService(runs_root=tmp_path / "r").source_options(config)}
    assert {"hackernews", "rss", "reddit", "github", "telegram"} <= set(options)
    assert options["rss"]["enabled"] and options["rss"]["detail"].endswith("configured")
    assert options["hackernews"]["enabled"]
    assert options["telegram"]["enabled"] is False


@pytest.fixture()
def ui_client():
    from starlette.testclient import TestClient

    from src.pick_ui import app

    return TestClient(app, base_url="http://127.0.0.1:8766")


HEADERS = {"X-Horizon-UI": "1"}


@pytest.mark.parametrize(
    "sources",
    [[], None, "rss", ["rss", "not-a-source"], [1], ["rss; rm -rf /"]],
)
def test_fetch_rejects_empty_or_unknown_sources(ui_client, sources):
    # An empty list would mean "all sources" downstream, so the server must refuse it.
    response = ui_client.post("/api/fetch", json={"hours": 6, "sources": sources}, headers=HEADERS)
    assert response.status_code == 400
    assert response.json()["error"] == "Choose at least one valid source."


def test_fetch_requires_ui_header_and_validates_hours(ui_client):
    assert ui_client.post("/api/fetch", json={"hours": 6, "sources": ["rss"]}).status_code == 403
    response = ui_client.post("/api/fetch", json={"hours": 9999, "sources": ["rss"]}, headers=HEADERS)
    assert response.status_code == 400 and "hours" in response.json()["error"]


def test_tag_variants_collapse_to_one_kebab_case_form(store):
    a, b = item("a", "https://x.com/1"), item("b", "https://x.com/2")
    store.upsert_items([a, b], "r")
    store.save_scored("a", tagged(a, ["Software Engineering"]), signature="s")
    store.save_scored("b", tagged(b, ["#software_engineering", "AI"]), signature="s")
    for variant in ("software-engineering", "Software Engineering", "software_engineering"):
        assert sorted(r["seq"] for r in store.list_items(signature="s", tags=[variant])) == [1, 2]
    assert store.tag_facets(signature="s")[0] == {"tag": "software-engineering", "key": "software-engineering", "count": 2}


def test_boards_hold_posts_many_to_many_and_survive_archive(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2"), item("c", "https://x.com/3")], "r")
    sec = store.create_board("  Security  ")
    dist = store.create_board("Distributed")
    assert sec["name"] == "Security"

    assert store.add_to_board(sec["id"], [1, 2]) == 2
    assert store.add_to_board(sec["id"], [2, 99]) == 0  # already there / unknown post
    store.add_to_board(dist["id"], [2])

    store.set_archived([1], True)
    on_board = store.list_items(signature="s", board=sec["id"], archived="any")
    assert sorted(i["seq"] for i in on_board) == [1, 2]  # archived posts stay on the board
    assert {i["seq"]: i["boards"] for i in on_board}[2] == [sec["id"], dist["id"]]

    inbox = store.list_items(signature="s", archived="no", hide_boarded=True)
    assert [i["seq"] for i in inbox] == [3]
    assert len(store.list_items(signature="s", archived="no", hide_boarded=False)) == 2

    assert [(b["name"], b["count"]) for b in store.list_boards()] == [("Security", 2), ("Distributed", 1)]
    assert store.remove_from_board(sec["id"], [1]) == 1


def test_board_rename_delete_reorder_and_validation(store):
    a, b = store.create_board("A"), store.create_board("B")
    store.reorder_boards([b["id"], a["id"]])
    assert [x["name"] for x in store.list_boards()] == ["B", "A"]
    store.rename_board(a["id"], "Alpha")
    with pytest.raises(ValueError):
        store.create_board("   ")
    with pytest.raises(ValueError):
        store.rename_board(999, "x")
    store.upsert_items([item("a", "https://x.com/1")], "r")
    store.add_to_board(a["id"], [1])
    store.delete_board(a["id"])
    assert [x["name"] for x in store.list_boards()] == ["B"]
    assert len(store.list_items(signature="s", archived="any")) == 1  # the post itself survives


def test_retention_purge_spares_posts_on_a_board(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "r", seen_at="2020-01-01T00:00:00+00:00")
    board = store.create_board("Keep")
    store.add_to_board(board["id"], [1])
    assert store.delete_unscored_older_than(30) == 1
    assert [i["seq"] for i in store.list_items(signature="s", archived="any")] == [1]


# ---- ideas ----------------------------------------------------------------------------------

def test_idea_is_saved_updated_and_removed_without_touching_the_post(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "r")
    assert store.list_items(signature="s")[0]["idea"] is None

    first = store.save_idea(1, "  Move to hybrid RAG\r\nto cut cost  ", "  Digital   twin ")
    assert (first["note"], first["project"], first["status"]) == ("Move to hybrid RAG\nto cut cost", "Digital twin", "todo")

    second = store.save_idea(1, "Hybrid RAG", "Digital twin", "doing")
    assert second["created_at"] == first["created_at"] and second["status"] == "doing"
    assert store.idea_summary() == {"count": 1, "archived": 0, "projects": ["Digital twin"]}
    assert {r["seq"]: r["idea"] and r["idea"]["note"] for r in store.list_items(signature="s")} == {1: "Hybrid RAG", 2: None}

    assert store.remove_ideas([1, 2]) == 1
    assert store.idea_summary() == {"count": 0, "archived": 0, "projects": []}
    assert len(store.list_items(signature="s")) == 2


@pytest.mark.parametrize(
    "kwargs",
    [{"seq": 99}, {"status": "someday"}, {"note": "x" * 4001}, {"project": "p" * 61}, {"note": None}, {"project": 5}],
)
def test_idea_rejects_bad_input(store, kwargs):
    store.upsert_items([item("a", "https://x.com/1")], "r")
    with pytest.raises(ValueError):
        store.save_idea(**{"seq": 1, **kwargs})
    assert store.idea_summary()["count"] == 0


def test_ideas_view_filters_searches_notes_and_keeps_archived_and_boarded_posts(store):
    store.upsert_items([item(k, f"https://x.com/{k}", f"Title {k}") for k in "abc"], "r")
    store.save_idea(1, "use hybrid retrieval", "Twin")
    store.save_idea(2, "100% offline mode", "Other", "done")
    store.set_archived([1], True)
    store.add_to_board(store.create_board("B")["id"], [2])

    def seqs(**kw):
        return sorted(r["seq"] for r in store.list_items(signature="s", archived="any", ideas_only=True, **kw))

    assert seqs() == [1, 2]
    assert seqs(idea_status="done") == [2]
    assert seqs(idea_project="Twin") == [1]
    assert seqs(idea_status="done", idea_project="Twin") == []
    assert seqs(query="HYBRID") == [1]  # matches the note
    assert seqs(query="other") == [2]  # matches the project
    assert seqs(query="Title b") == [2]  # still matches the headline
    assert seqs(query="100%") == [2] and seqs(query="_") == []  # wildcards stay literal
    # Outside the ideas view, search stays title-only.
    assert store.list_items(signature="s", archived="any", query="hybrid") == []


def test_ideas_sort_by_when_they_were_marked(store, monkeypatch):
    import src.pick_store as module

    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "r")
    stamps = iter(["2026-01-02T00:00:00+00:00", "2026-01-01T00:00:00+00:00"])
    monkeypatch.setattr(module, "_now", lambda: next(stamps))
    store.save_idea(1)
    store.save_idea(2)
    assert [r["seq"] for r in store.list_items(signature="s", ideas_only=True)] == [1, 2]
    assert [r["seq"] for r in store.list_items(signature="s", ideas_only=True, sort="oldest")] == [2, 1]


def test_retention_purge_spares_ideas(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "r", seen_at="2020-01-01T00:00:00+00:00")
    store.save_idea(1)
    assert store.delete_unscored_older_than(30) == 1
    assert [i["seq"] for i in store.list_items(signature="s", archived="any")] == [1]


def test_idea_api_roundtrip(ui_client, cfg_service, monkeypatch):
    import src.pick_ui as ui

    service, _ = cfg_service
    monkeypatch.setattr(ui, "_service", service)
    monkeypatch.setattr(service, "signature", lambda ctx=None: "s")
    service.store.upsert_items([item("a", "https://x.com/1")], "r")

    body = {"seq": 1, "note": "n", "project": "Twin", "status": "todo"}
    assert ui_client.post("/api/ideas/save", json=body).status_code == 403  # UI header required
    assert ui_client.post("/api/ideas/save", json={**body, "seq": "1"}, headers=HEADERS).status_code == 400
    assert ui_client.post("/api/ideas/save", json=body, headers=HEADERS).json()["idea"]["note"] == "n"

    listed = ui_client.get("/api/items", params={"ideas": "yes", "idea_project": "Twin"}).json()
    assert [i["idea"]["project"] for i in listed["items"]] == ["Twin"]
    assert listed["ideas"] == {"count": 1, "archived": 0, "projects": ["Twin"]}
    assert ui_client.get("/api/items", params={"ideas": "yes", "idea_status": "nope"}).status_code == 400

    assert ui_client.post("/api/ideas/remove", json={"seqs": [1]}, headers=HEADERS).json()["changed"] == 1
    assert ui_client.get("/api/items", params={"ideas": "yes"}).json()["items"] == []


def test_ideas_leave_the_inbox_like_board_posts_and_return_when_removed(store):
    a, b = item("a", "https://x.com/1"), item("b", "https://x.com/2")
    store.upsert_items([a, b], "r")
    store.save_scored("a", tagged(a, ["rag"]), signature="s")
    store.save_idea(1, "keep my note")

    def inbox(**kw):
        return [r["seq"] for r in store.list_items(signature="s", hide_boarded=True, **kw)]

    assert inbox() == [2]
    assert store.tag_facets(signature="s", hide_boarded=True) == []  # its tags leave with it
    assert len(store.list_items(signature="s", hide_boarded=False)) == 2  # box unticked: still visible
    assert [r["seq"] for r in store.list_items(signature="s", ideas_only=True, hide_boarded=True)] == [1]
    store.remove_ideas([1])
    assert inbox() == [2, 1]


def test_adding_several_ideas_keeps_existing_notes(store):
    store.upsert_items([item("a", "https://x.com/1"), item("b", "https://x.com/2")], "r")
    store.save_idea(1, "mine", "Twin", "doing")
    assert store.add_ideas([1, 2, 99]) == 1  # already there / unknown post
    assert store.add_ideas([]) == 0
    ideas = {r["seq"]: r["idea"] for r in store.list_items(signature="s", ideas_only=True)}
    assert (ideas[1]["note"], ideas[1]["project"], ideas[1]["status"]) == ("mine", "Twin", "doing")
    assert (ideas[2]["note"], ideas[2]["status"]) == ("", "todo")


def test_store_totals_survive_an_empty_list(ui_client, cfg_service, monkeypatch):
    import src.pick_ui as ui

    service, _ = cfg_service
    monkeypatch.setattr(ui, "_service", service)
    monkeypatch.setattr(service, "signature", lambda ctx=None: "s")
    service.store.upsert_items([item("a", "https://x.com/1")], "r")

    assert ui_client.post("/api/ideas/add", json={"seqs": [1]}, headers=HEADERS).json()["changed"] == 1
    inbox = ui_client.get("/api/items", params={"hide_boarded": "yes"}).json()
    assert inbox["items"] == [] and inbox["total"] == 1 and inbox["sources"] == ["rss"]


def test_posts_can_be_archived_from_a_board_or_ideas_and_restored(ui_client, cfg_service, monkeypatch):
    import src.pick_ui as ui

    service, _ = cfg_service
    monkeypatch.setattr(ui, "_service", service)
    monkeypatch.setattr(service, "signature", lambda ctx=None: "s")
    store = service.store
    store.upsert_items([item(k, f"https://x.com/{k}") for k in "abcd"], "r")
    board = store.create_board("B")["id"]
    store.add_to_board(board, [1, 2])
    store.save_idea(3, "note")

    def view(**params):
        data = ui_client.get("/api/items", params=params).json()
        return sorted(i["seq"] for i in data["items"]), data["counts"]

    assert ui_client.post("/api/archive", json={"seqs": [1, 3], "archived": True}, headers=HEADERS).json()["changed"] == 2
    assert view(board=board) == ([2], {"active": 1, "archived": 1})
    assert view(board=board, archived="yes")[0] == [1]
    assert view(ideas="yes") == ([], {"active": 0, "archived": 1})
    assert view(ideas="yes", archived="yes")[0] == [3]
    assert view(hide_boarded="yes") == ([4], {"active": 1, "archived": 0})  # Inbox counts only its own posts
    assert view()[1] == {"active": 2, "archived": 2}

    assert [(b["count"], b["archived"]) for b in store.list_boards()] == [(2, 1)]  # still a member
    assert store.idea_summary()["archived"] == 1
    ui_client.post("/api/archive", json={"seqs": [1, 3], "archived": False}, headers=HEADERS)
    assert view(board=board)[0] == [1, 2] and view(ideas="yes")[0] == [3]
