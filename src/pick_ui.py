"""Local web UI for the pick workflow: one list of articles across all runs.

    uv run --locked python -m src.pick_ui            # http://127.0.0.1:8765

Security notes: binds to 127.0.0.1 only; rejects requests whose Host header is not
a loopback name (DNS rebinding); state-changing POSTs require a custom header and
JSON body, so other websites cannot trigger them from a browser; all article text
is untrusted and is rendered with textContent, never as HTML.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from .mcp.errors import HorizonMcpError
from .mcp.horizon_adapter import VALID_SOURCES
from .pick import PickService
from .pick_store import IDEA_STATUSES, MAX_IDEA_PROJECT

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
_STATUSES = {"all", "unscored", "scored", "stale"}
_ARCHIVED = {"no", "yes", "any"}

_lock = asyncio.Lock()  # one fetch/AI job at a time: prevents double-click double spend
_service: PickService | None = None


def service() -> PickService:
    global _service
    if _service is None:
        _service = PickService()
    return _service


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _host_ok(request: Request) -> bool:
    host = request.headers.get("host", "")
    name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
    return name in _ALLOWED_HOSTS


async def _guard(request: Request) -> JSONResponse | None:
    if not _host_ok(request):
        return _error("Forbidden host", 403)
    if request.method == "POST":
        if request.headers.get("x-horizon-ui") != "1":
            return _error("Missing UI header", 403)
        if "application/json" not in request.headers.get("content-type", ""):
            return _error("JSON body required", 415)
    return None


def _seqs(value: Any) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or len(value) > 2000
        or not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in value)
    ):
        raise ValueError("Select at least one item")
    return sorted(set(value))


async def index(request: Request) -> HTMLResponse:
    if await _guard(request) is not None:
        return HTMLResponse("Forbidden", status_code=403)
    return HTMLResponse(PAGE)


async def items(request: Request) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    q = request.query_params
    status = q.get("status", "all")
    sort = q.get("sort", "newest")
    source = q.get("source") or None
    archived = q.get("archived", "no")
    if status not in _STATUSES or sort not in {"newest", "oldest", "score"} or archived not in _ARCHIVED:
        return _error("Bad filter")
    try:
        days = int(q["days"]) if q.get("days") else None
    except ValueError:
        return _error("Bad days")
    try:
        board = int(q["board"]) if q.get("board") else None
    except ValueError:
        return _error("Bad board")
    ideas_only = q.get("ideas") == "yes"
    idea_status = q.get("idea_status") or None
    idea_project = q.get("idea_project") or None
    if (idea_status and idea_status not in IDEA_STATUSES) or len(idea_project or "") > MAX_IDEA_PROJECT:
        return _error("Bad idea filter")
    tags = [t for t in q.getlist("tag") if t.strip()]
    if len(tags) > 5 or any(len(t) > 64 for t in tags):
        return _error("Too many or too long tag filters")
    signature = service().signature()
    base = dict(
        signature=signature, status=status, archived=archived, source=source, days=days,
        query=(q.get("q") or "")[:200] or None,
        board=board, hide_boarded=q.get("hide_boarded") == "yes",
        ideas_only=ideas_only, idea_status=idea_status, idea_project=idea_project,
    )
    rows = service().store.list_items(**base, tags=tags, sort=sort, limit=1000)
    facets = service().store.tag_facets(**base)
    counts = service().store.archive_counts(board, ideas_only, base["hide_boarded"])
    return JSONResponse({"items": rows, **service().store.overview(), "tag_facets": facets,
                         "counts": counts, "boards": service().store.list_boards(),
                         "ideas": service().store.idea_summary()})


async def sources(request: Request) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        return JSONResponse({"sources": service().source_options()})
    except Exception as exc:
        return _error(f"{type(exc).__name__}: {exc}", 500)


async def get_config(request: Request) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        return JSONResponse(service().read_config_text())
    except Exception as exc:
        return _error(f"{type(exc).__name__}: {exc}", 500)


async def get_ai(request: Request) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        return JSONResponse(service().ai_options())
    except Exception as exc:
        return _error(f"{type(exc).__name__}: {exc}", 500)


async def ai_apply(request: Request) -> JSONResponse:
    """Switch the ai section of the config text. Pure text edit, so it never waits for jobs."""
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            raise ValueError("Missing config text")
        text = service().apply_ai_choice(
            body["text"], body.get("provider"), body.get("model"), body.get("api_key_env")
        )
    except ValueError as exc:
        return _error(str(exc))
    return JSONResponse({"text": text})


async def _job(request: Request, work) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    if _lock.locked():
        return _error("Another job is still running. Wait for it to finish.", 409)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Bad request body")
    except ValueError as exc:
        return _error(str(exc))
    async with _lock:
        try:
            return JSONResponse(await work(body))
        except (ValueError, HorizonMcpError) as exc:
            return _error(str(getattr(exc, "message", exc)))
        except Exception as exc:  # surface provider/network errors in the UI
            return _error(f"{type(exc).__name__}: {exc}", 500)


async def archive(request: Request) -> JSONResponse:
    """Hide or restore articles. A quick local DB change, so it does not wait for fetch/AI jobs."""
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Bad request body")
        count = service().store.set_archived(_seqs(body.get("seqs")), bool(body.get("archived", True)))
    except ValueError as exc:
        return _error(str(exc))
    return JSONResponse({"changed": count})


def _board_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("Bad board")
    return value


async def _quick(request: Request, work) -> JSONResponse:
    """Small local DB change (no AI, no network), so it never waits for fetch/score jobs."""
    if (blocked := await _guard(request)) is not None:
        return blocked
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Bad request body")
        result = work(body)
    except ValueError as exc:
        return _error(str(exc))
    return JSONResponse({**result, "boards": service().store.list_boards()})


async def boards_list(request: Request) -> JSONResponse:
    if (blocked := await _guard(request)) is not None:
        return blocked
    return JSONResponse({"boards": service().store.list_boards()})


async def board_create(request: Request) -> JSONResponse:
    return await _quick(request, lambda b: {"board": service().store.create_board(b.get("name", ""))})


async def board_rename(request: Request) -> JSONResponse:
    def work(b: dict) -> dict:
        service().store.rename_board(_board_id(b.get("id")), b.get("name", ""))
        return {}

    return await _quick(request, work)


async def board_delete(request: Request) -> JSONResponse:
    def work(b: dict) -> dict:
        service().store.delete_board(_board_id(b.get("id")))
        return {}

    return await _quick(request, work)


async def board_reorder(request: Request) -> JSONResponse:
    def work(b: dict) -> dict:
        ids = b.get("ids")
        if not isinstance(ids, list) or len(ids) > 200:
            raise ValueError("Bad order")
        service().store.reorder_boards([_board_id(i) for i in ids])
        return {}

    return await _quick(request, work)


async def board_add(request: Request) -> JSONResponse:
    return await _quick(request, lambda b: {
        "changed": service().store.add_to_board(_board_id(b.get("id")), _seqs(b.get("seqs")))})


async def board_remove(request: Request) -> JSONResponse:
    return await _quick(request, lambda b: {
        "changed": service().store.remove_from_board(_board_id(b.get("id")), _seqs(b.get("seqs")))})


async def idea_save(request: Request) -> JSONResponse:
    def work(b: dict) -> dict:
        seq = _seqs([b.get("seq")])[0]
        return {"idea": service().store.save_idea(
            seq, b.get("note", ""), b.get("project", ""), b.get("status", "todo"))}

    return await _quick(request, work)


async def idea_add(request: Request) -> JSONResponse:
    return await _quick(request, lambda b: {"changed": service().store.add_ideas(_seqs(b.get("seqs")))})


async def idea_remove(request: Request) -> JSONResponse:
    return await _quick(request, lambda b: {"changed": service().store.remove_ideas(_seqs(b.get("seqs")))})


async def save_config(request: Request) -> JSONResponse:
    async def work(body: dict) -> dict:
        text = body.get("text")
        if not isinstance(text, str):
            raise ValueError("Missing config text")
        if body.get("dry_run"):
            service().check_config_text(text)
            return {"valid": True}
        return service().save_config_text(text)

    return await _job(request, work)


async def fetch(request: Request) -> JSONResponse:
    async def work(body: dict) -> dict:
        hours = body.get("hours", 24)
        if isinstance(hours, bool) or not isinstance(hours, int) or not 1 <= hours <= 168:
            raise ValueError("hours must be 1-168")
        sources = body.get("sources")
        # An empty list would mean "everything" downstream, so it is rejected rather than defaulted.
        if not isinstance(sources, list) or not sources or not all(isinstance(s, str) for s in sources) \
                or not set(sources) <= VALID_SOURCES:
            raise ValueError("Choose at least one valid source.")
        return await service().fetch_to_store(hours, sorted(set(sources)))

    return await _job(request, work)


async def ai_check(request: Request) -> JSONResponse:
    async def work(body: dict) -> dict:
        return await service().check_ai()

    return await _job(request, work)


async def score(request: Request) -> JSONResponse:
    async def work(body: dict) -> dict:
        return await service().score_selected(_seqs(body.get("seqs")), bool(body.get("force")))

    return await _job(request, work)



app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/items", items),
        Route("/api/sources", sources),
        Route("/api/config", get_config),
        Route("/api/config", save_config, methods=["POST"]),
        Route("/api/ai", get_ai),
        Route("/api/ai/apply", ai_apply, methods=["POST"]),
        Route("/api/ai/check", ai_check, methods=["POST"]),
        Route("/api/archive", archive, methods=["POST"]),
        Route("/api/boards", boards_list),
        Route("/api/boards/create", board_create, methods=["POST"]),
        Route("/api/boards/rename", board_rename, methods=["POST"]),
        Route("/api/boards/delete", board_delete, methods=["POST"]),
        Route("/api/boards/reorder", board_reorder, methods=["POST"]),
        Route("/api/boards/add", board_add, methods=["POST"]),
        Route("/api/boards/remove", board_remove, methods=["POST"]),
        Route("/api/ideas/save", idea_save, methods=["POST"]),
        Route("/api/ideas/add", idea_add, methods=["POST"]),
        Route("/api/ideas/remove", idea_remove, methods=["POST"]),
        Route("/api/fetch", fetch, methods=["POST"]),
        Route("/api/score", score, methods=["POST"]),
    ]
)

PAGE = (Path(__file__).with_name("pick_ui.html")).read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web UI for horizon-pick")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print(f"Personalised News bot: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
