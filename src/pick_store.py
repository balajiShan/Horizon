"""SQLite store for the pick workflow: one row per article, across all runs.

Items are keyed by Horizon's stable item id and also deduplicated by normalised
URL, so the same article fetched in several runs (or via several sources) is one
row with one score. `seq` is a small integer that never changes and is what the
CLI and UI use to select items.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import normalize_tag, normalize_tags
from .orchestrator import _deduplication_url_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    id           TEXT NOT NULL UNIQUE,
    url_key      TEXT NOT NULL,
    source       TEXT NOT NULL,
    title        TEXT NOT NULL,
    url          TEXT NOT NULL,
    published_at TEXT,
    first_seen   TEXT NOT NULL,
    last_seen    TEXT NOT NULL,
    run_id       TEXT,
    item_json    TEXT NOT NULL,
    scored_json  TEXT,
    score        REAL,
    reason       TEXT,
    scored_at    TEXT,
    scored_sig   TEXT,
    archived     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS items_url_key ON items(url_key);
CREATE INDEX IF NOT EXISTS items_first_seen ON items(first_seen);
CREATE TABLE IF NOT EXISTS boards (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    position   INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS board_items (
    board_id INTEGER NOT NULL,
    seq      INTEGER NOT NULL,
    added_at TEXT NOT NULL,
    PRIMARY KEY (board_id, seq)
);
CREATE INDEX IF NOT EXISTS board_items_seq ON board_items(seq);
CREATE TABLE IF NOT EXISTS ideas (
    seq        INTEGER PRIMARY KEY,
    note       TEXT NOT NULL DEFAULT '',
    project    TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL DEFAULT 'todo',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

MAX_BOARD_NAME = 60
MAX_IDEA_NOTE = 4000
MAX_IDEA_PROJECT = 60
IDEA_STATUSES = ("todo", "doing", "done")

SORTS = {
    "newest": "first_seen DESC, seq DESC",
    "oldest": "first_seen ASC, seq ASC",
    "score": "score IS NULL, score DESC, seq DESC",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def url_key(url: str) -> str:
    return json.dumps(_deduplication_url_key(url))


class PickStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(items)")}
            if "archived" not in columns:  # database created before archiving existed
                conn.execute("ALTER TABLE items ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            self._canonicalize_stored_tags(conn)

    @staticmethod
    def _canonicalize_stored_tags(conn: sqlite3.Connection) -> int:
        """Rewrite tags of already-scored items to the canonical form (idempotent)."""
        changed = 0
        for row in conn.execute("SELECT seq, scored_json FROM items WHERE scored_json IS NOT NULL").fetchall():
            data = json.loads(row["scored_json"])
            analysis = (data.get("processing") or {}).get("analysis")
            tags = analysis.get("tags") if isinstance(analysis, dict) else None
            if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
                continue
            fixed = normalize_tags(tags)
            if fixed != tags:
                analysis["tags"] = fixed
                conn.execute("UPDATE items SET scored_json = ? WHERE seq = ?", (json.dumps(data), row["seq"]))
                changed += 1
        return changed

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.create_function("norm_tag", 1, lambda v: normalize_tag(v) if v is not None else "", deterministic=True)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # -- writing ---------------------------------------------------------------

    def upsert_items(
        self, items: list[dict[str, Any]], run_id: str | None, seen_at: str | None = None
    ) -> dict[str, int]:
        """Insert unseen items. Known ids / URLs only get their last_seen refreshed."""
        added = duplicates = 0
        now = seen_at or _now()
        with self._conn() as conn:
            for item in items:
                key = url_key(str(item["url"]))
                seen = conn.execute(
                    "SELECT seq FROM items WHERE id = ? OR url_key = ? LIMIT 1", (item["id"], key)
                ).fetchone()
                if seen:
                    conn.execute("UPDATE items SET last_seen = ? WHERE seq = ?", (now, seen["seq"]))
                    duplicates += 1
                    continue
                conn.execute(
                    "INSERT INTO items (id, url_key, source, title, url, published_at, first_seen,"
                    " last_seen, run_id, item_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        item["id"], key, item["source_type"], item["title"], str(item["url"]),
                        item.get("published_at"), now, now, run_id,
                        json.dumps({**item, "processing": None}),
                    ),
                )
                added += 1
        return {"added": added, "duplicates": duplicates}

    def save_scored(self, item_id: str, scored: dict[str, Any], signature: str) -> None:
        analysis = ((scored.get("processing") or {}).get("analysis")) or {}
        with self._conn() as conn:
            conn.execute(
                "UPDATE items SET scored_json = ?, score = ?, reason = ?, scored_at = ?, scored_sig = ?"
                " WHERE id = ?",
                (json.dumps(scored), analysis.get("score"), analysis.get("reason"), _now(), signature, item_id),
            )

    def set_archived(self, seqs: list[int], archived: bool) -> int:
        if not seqs:
            return 0
        marks = ",".join("?" * len(seqs))
        with self._conn() as conn:
            cur = conn.execute(f"UPDATE items SET archived = ? WHERE seq IN ({marks})", [int(archived), *seqs])
            return cur.rowcount

    def archive_counts(
        self, board: int | None = None, ideas_only: bool = False, hide_boarded: bool = False
    ) -> dict[str, int]:
        """Active / archived totals for one place: a board, the ideas list, or the Inbox."""
        where, args = self._filters("", "all", "any", None, None, None, board, hide_boarded, ideas_only)
        sql = "SELECT archived, COUNT(*) FROM items" + (" WHERE " + " AND ".join(where) if where else "")
        with self._conn() as conn:
            rows = conn.execute(sql + " GROUP BY archived", args).fetchall()
        counts = {int(flag): n for flag, n in rows}
        return {"active": counts.get(0, 0), "archived": counts.get(1, 0)}

    def delete_unscored_older_than(self, days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        with self._conn() as conn:
            # Posts pinned to a focus board or marked as an idea are never purged.
            cur = conn.execute(
                "DELETE FROM items WHERE scored_json IS NULL AND first_seen < ?"
                " AND seq NOT IN (SELECT seq FROM board_items)"
                " AND seq NOT IN (SELECT seq FROM ideas)",
                (cutoff,),
            )
            return cur.rowcount

    # -- focus boards ----------------------------------------------------------

    @staticmethod
    def _board_name(name: str) -> str:
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("Give the board a name.")
        if len(name) > MAX_BOARD_NAME:
            raise ValueError(f"Board names are at most {MAX_BOARD_NAME} characters.")
        return name

    def list_boards(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT b.id, b.name, (SELECT COUNT(*) FROM board_items bi WHERE bi.board_id = b.id) AS n,"
                " (SELECT COUNT(*) FROM board_items bi JOIN items i ON i.seq = bi.seq"
                "  WHERE bi.board_id = b.id AND i.archived = 1) AS archived"
                " FROM boards b ORDER BY b.position, b.id"
            ).fetchall()
        return [{"id": r["id"], "name": r["name"], "count": r["n"], "archived": r["archived"]} for r in rows]

    def create_board(self, name: str) -> dict[str, Any]:
        name = self._board_name(name)
        with self._conn() as conn:
            pos = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM boards").fetchone()[0]
            cur = conn.execute("INSERT INTO boards (name, position, created_at) VALUES (?,?,?)", (name, pos, _now()))
            return {"id": cur.lastrowid, "name": name, "count": 0, "archived": 0}

    def rename_board(self, board_id: int, name: str) -> None:
        name = self._board_name(name)
        with self._conn() as conn:
            if not conn.execute("UPDATE boards SET name = ? WHERE id = ?", (name, board_id)).rowcount:
                raise ValueError("No such board.")

    def delete_board(self, board_id: int) -> None:
        """Removes the board only; the posts stay in the store."""
        with self._conn() as conn:
            conn.execute("DELETE FROM board_items WHERE board_id = ?", (board_id,))
            if not conn.execute("DELETE FROM boards WHERE id = ?", (board_id,)).rowcount:
                raise ValueError("No such board.")

    def reorder_boards(self, ids: list[int]) -> None:
        with self._conn() as conn:
            for pos, board_id in enumerate(ids):
                conn.execute("UPDATE boards SET position = ? WHERE id = ?", (pos, board_id))

    def add_to_board(self, board_id: int, seqs: list[int]) -> int:
        """Returns how many posts were newly added (posts already on the board are skipped)."""
        now = _now()
        with self._conn() as conn:
            if not conn.execute("SELECT 1 FROM boards WHERE id = ?", (board_id,)).fetchone():
                raise ValueError("No such board.")
            marks = ",".join("?" * len(seqs))
            valid = [r[0] for r in conn.execute(f"SELECT seq FROM items WHERE seq IN ({marks})", seqs)]
            added = 0
            for seq in valid:
                added += conn.execute(
                    "INSERT OR IGNORE INTO board_items (board_id, seq, added_at) VALUES (?,?,?)", (board_id, seq, now)
                ).rowcount
            return added

    def remove_from_board(self, board_id: int, seqs: list[int]) -> int:
        marks = ",".join("?" * len(seqs))
        with self._conn() as conn:
            return conn.execute(
                f"DELETE FROM board_items WHERE board_id = ? AND seq IN ({marks})", [board_id, *seqs]
            ).rowcount

    # -- ideas -----------------------------------------------------------------

    def save_idea(self, seq: int, note: str = "", project: str = "", status: str = "todo") -> dict[str, Any]:
        """Mark a post as an idea, or update it. One idea per post; created_at is kept on edits."""
        if not isinstance(note, str) or not isinstance(project, str):
            raise ValueError("The idea note and project must be text.")
        note = note.replace("\r\n", "\n").strip()
        project = " ".join(project.split())
        if len(note) > MAX_IDEA_NOTE:
            raise ValueError(f"Idea notes are at most {MAX_IDEA_NOTE} characters.")
        if len(project) > MAX_IDEA_PROJECT:
            raise ValueError(f"Project names are at most {MAX_IDEA_PROJECT} characters.")
        if status not in IDEA_STATUSES:
            raise ValueError("Unknown idea status.")
        now = _now()
        with self._conn() as conn:
            if not conn.execute("SELECT 1 FROM items WHERE seq = ?", (seq,)).fetchone():
                raise ValueError("No such post.")
            conn.execute(
                "INSERT INTO ideas (seq, note, project, status, created_at, updated_at) VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(seq) DO UPDATE SET note = excluded.note, project = excluded.project,"
                " status = excluded.status, updated_at = excluded.updated_at",
                (seq, note, project, status, now, now),
            )
            return self._idea_view(conn.execute("SELECT * FROM ideas WHERE seq = ?", (seq,)).fetchone())

    def add_ideas(self, seqs: list[int]) -> int:
        """Marks several posts at once, with an empty note. Existing ideas are left as they are."""
        if not seqs:
            return 0
        now = _now()
        marks = ",".join("?" * len(seqs))
        with self._conn() as conn:
            return conn.execute(
                "INSERT OR IGNORE INTO ideas (seq, note, project, status, created_at, updated_at)"
                f" SELECT seq, '', '', 'todo', ?, ? FROM items WHERE seq IN ({marks})",
                [now, now, *seqs],
            ).rowcount

    def remove_ideas(self, seqs: list[int]) -> int:
        """Forgets the idea (note, project, status); the post stays in the store."""
        if not seqs:
            return 0
        marks = ",".join("?" * len(seqs))
        with self._conn() as conn:
            return conn.execute(f"DELETE FROM ideas WHERE seq IN ({marks})", seqs).rowcount

    def idea_summary(self) -> dict[str, Any]:
        with self._conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM ideas").fetchone()[0]
            archived = conn.execute(
                "SELECT COUNT(*) FROM ideas d JOIN items i ON i.seq = d.seq WHERE i.archived = 1").fetchone()[0]
            projects = [r[0] for r in conn.execute(
                "SELECT DISTINCT project FROM ideas WHERE project != '' ORDER BY project COLLATE NOCASE")]
        return {"count": count, "archived": archived, "projects": projects}

    @staticmethod
    def _idea_view(row: sqlite3.Row) -> dict[str, Any]:
        return {key: row[key] for key in ("note", "project", "status", "created_at", "updated_at")}

    # -- reading ---------------------------------------------------------------

    def get_many(self, seqs: list[int]) -> list[sqlite3.Row]:
        if not seqs:
            return []
        marks = ",".join("?" * len(seqs))
        with self._conn() as conn:
            rows = conn.execute(f"SELECT * FROM items WHERE seq IN ({marks}) ORDER BY seq", seqs).fetchall()
        return rows

    @staticmethod
    def norm_tag(tag: str) -> str:
        return normalize_tag(tag)

    def _filters(
        self,
        signature: str,
        status: str,
        archived: str,
        source: str | None,
        days: int | None,
        query: str | None,
        board: int | None = None,
        hide_boarded: bool = False,
        ideas_only: bool = False,
        idea_status: str | None = None,
        idea_project: str | None = None,
    ) -> tuple[list[str], list[Any]]:
        where: list[str] = []
        args: list[Any] = []
        if ideas_only:
            clauses = ["1 = 1"]
            if idea_status:
                clauses.append("status = ?")
                args.append(idea_status)
            if idea_project:
                clauses.append("project = ?")
                args.append(idea_project)
            where.append("seq IN (SELECT seq FROM ideas WHERE " + " AND ".join(clauses) + ")")
        if board is not None:
            where.append("seq IN (SELECT seq FROM board_items WHERE board_id = ?)")
            args.append(board)
        elif hide_boarded and not ideas_only:  # Ideas counts as a board: its posts leave the Inbox too
            where.append("seq NOT IN (SELECT seq FROM board_items)")
            where.append("seq NOT IN (SELECT seq FROM ideas)")
        if status == "unscored":
            where.append("scored_json IS NULL")
        elif status == "scored":
            where.append("scored_json IS NOT NULL AND scored_sig = ?")
            args.append(signature)
        elif status == "stale":
            where.append("scored_json IS NOT NULL AND scored_sig IS NOT ?")
            args.append(signature)
        if archived == "no":
            where.append("archived = 0")
        elif archived == "yes":
            where.append("archived = 1")
        if source:
            where.append("source = ?")
            args.append(source)
        if days:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
            where.append("first_seen >= ?")
            args.append(cutoff)
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            match = "title LIKE ? ESCAPE '\\'"
            args.append(f"%{escaped}%")
            if ideas_only:  # in the ideas view, search what you wrote as well as the headline
                match = (f"({match} OR seq IN (SELECT seq FROM ideas"
                         " WHERE note LIKE ? ESCAPE '\\' OR project LIKE ? ESCAPE '\\'))")
                args += [f"%{escaped}%"] * 2
            where.append(match)
        return where, args

    def overview(self) -> dict[str, Any]:
        """Whole-store numbers, independent of any filter."""
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            sources = [r[0] for r in conn.execute("SELECT DISTINCT source FROM items ORDER BY source")]
        return {"total": total, "sources": sources}

    def list_items(
        self,
        *,
        signature: str,
        status: str = "all",
        archived: str = "no",
        source: str | None = None,
        days: int | None = None,
        query: str | None = None,
        tags: list[str] | None = None,
        sort: str = "newest",
        limit: int = 500,
        board: int | None = None,
        hide_boarded: bool = False,
        ideas_only: bool = False,
        idea_status: str | None = None,
        idea_project: str | None = None,
    ) -> list[dict[str, Any]]:
        where, args = self._filters(signature, status, archived, source, days, query, board, hide_boarded,
                                    ideas_only, idea_status, idea_project)
        for tag in tags or []:  # every chosen tag must be present (AND)
            where.append(
                "EXISTS (SELECT 1 FROM json_each(items.scored_json, '$.processing.analysis.tags') AS t"
                " WHERE norm_tag(t.value) = ?)"
            )
            args.append(self.norm_tag(tag))
        order = SORTS.get(sort, SORTS["newest"])
        if ideas_only and sort != "score":  # newest / oldest means when you marked it, not when it was fetched
            way = "ASC" if sort == "oldest" else "DESC"
            order = f"(SELECT created_at FROM ideas WHERE ideas.seq = items.seq) {way}, seq {way}"
        sql = "SELECT * FROM items" + (" WHERE " + " AND ".join(where) if where else "")
        sql += f" ORDER BY {order} LIMIT ?"  # `order` is built only from fixed strings
        with self._conn() as conn:
            rows = conn.execute(sql, [*args, int(limit)]).fetchall()
        out = [self.to_view(row, signature) for row in rows]
        if out:
            marks = ",".join("?" * len(out))
            with self._conn() as conn:
                member: dict[int, list[int]] = {}
                for seq, bid in conn.execute(
                    f"SELECT seq, board_id FROM board_items WHERE seq IN ({marks}) ORDER BY board_id",
                    [e["seq"] for e in out],
                ):
                    member.setdefault(seq, []).append(bid)
                ideas = {
                    r["seq"]: self._idea_view(r)
                    for r in conn.execute(f"SELECT * FROM ideas WHERE seq IN ({marks})", [e["seq"] for e in out])
                }
            for entry in out:
                entry["boards"] = member.get(entry["seq"], [])
                entry["idea"] = ideas.get(entry["seq"])
        return out

    def tag_facets(
        self,
        *,
        signature: str,
        status: str = "all",
        archived: str = "no",
        source: str | None = None,
        days: int | None = None,
        query: str | None = None,
        limit: int = 24,
        board: int | None = None,
        hide_boarded: bool = False,
        ideas_only: bool = False,
        idea_status: str | None = None,
        idea_project: str | None = None,
    ) -> list[dict[str, Any]]:
        """Most common tags among the articles matching the other filters (tag filters excluded)."""
        where, args = self._filters(signature, status, archived, source, days, query, board, hide_boarded,
                                    ideas_only, idea_status, idea_project)
        where.append("scored_json IS NOT NULL")
        sql = "SELECT scored_json FROM items WHERE " + " AND ".join(where)
        counts: dict[str, int] = {}
        labels: dict[str, dict[str, int]] = {}
        with self._conn() as conn:
            for (blob,) in conn.execute(sql, args):
                tags = ((json.loads(blob).get("processing") or {}).get("analysis") or {}).get("tags") or []
                for tag in {self.norm_tag(str(t)): self.norm_tag(str(t)) for t in tags}.items():
                    key, shown = tag
                    if not key:
                        continue
                    counts[key] = counts.get(key, 0) + 1
                    labels.setdefault(key, {})[shown] = labels.setdefault(key, {}).get(shown, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        return [{"tag": max(labels[k], key=labels[k].get), "key": k, "count": c} for k, c in top]

    @staticmethod
    def to_view(row: sqlite3.Row, signature: str) -> dict[str, Any]:
        scored = row["scored_json"] is not None
        state = "unscored" if not scored else ("scored" if row["scored_sig"] == signature else "stale")
        url = row["url"] if row["url"].startswith(("http://", "https://")) else ""

        item = json.loads(row["item_json"])
        meta = item.get("metadata") or {}
        analysis = ((json.loads(row["scored_json"]).get("processing") or {}).get("analysis") or {}) if scored else {}
        return {
            "seq": row["seq"],
            "source": row["source"],
            "feed": meta.get("feed_name") or meta.get("subreddit") or "",
            "title": row["title"],
            "url": url,
            "published_at": row["published_at"],
            "first_seen": row["first_seen"],
            "state": state,
            "archived": bool(row["archived"]),
            "score": row["score"],
            "reason": row["reason"],
            "summary": analysis.get("summary") or "",
            "tags": normalize_tags(analysis.get("tags") or []),
            "excerpt": _excerpt(item.get("content")),
        }


_TAG = re.compile(r"<[^>]+>")


def _excerpt(content: str | None, limit: int = 240) -> str:
    """Plain-text teaser of the fetched content (shown for articles not scored yet)."""
    if not content:
        return ""
    text = " ".join(_TAG.sub(" ", content).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"
