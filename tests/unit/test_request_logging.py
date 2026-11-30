"""Per-request JSON log lines (recipe patch 0010, as ported; adapted from its test_0010_request_logging.py).

One JSON line per HTTP request reaches stdout after the response (including an SSE body) is sent, with the HTTP
method/path/status alongside the generation counters the handlers attach to scope["state"]["log"]. The healthcheck
and scraper paths stay out of the log.
"""
import asyncio
import contextlib
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from hibana.api.server import RequestLogMiddleware, create_app


async def _receive():
    return {"type": "http.request", "body": b"", "more_body": False}


async def _send(message):
    return None


def _make_app(stats=True, error=False):
    async def app(scope, receive, send):
        if error:
            raise RuntimeError("boom")
        if stats:
            scope.setdefault("state", {})["log"] = {
                "prompt_tokens": 12, "completion_tokens": 7,
                "cached_tokens": 3, "finish_reason": "stop",
            }
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


def _run(app, monkeypatch, path="/v1/chat/completions", **env):
    monkeypatch.delenv("HIBANA_LOG_REQUESTS", raising=False)
    monkeypatch.delenv("HIBANA_LOG_IGNORE", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    scope = {"type": "http", "method": "POST", "path": path, "query_string": b""}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            asyncio.run(RequestLogMiddleware(app, ignore=env.get("HIBANA_LOG_IGNORE", ""))(scope, _receive, _send))
        except RuntimeError as exc:
            assert str(exc) == "boom", exc
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_one_line_with_http_fields_and_handler_counters(monkeypatch):
    lines = _run(_make_app(), monkeypatch)
    assert len(lines) == 1, lines
    line = lines[0]
    assert line["method"] == "POST" and line["path"] == "/v1/chat/completions", line
    assert line["status"] == 200 and line["ts"].endswith("Z"), line
    assert line["rid"] and line["ms"] >= 0, line
    assert line["prompt_tokens"] == 12 and line["completion_tokens"] == 7, line
    assert line["cached_tokens"] == 3 and line["finish_reason"] == "stop", line


@pytest.mark.parametrize("path", ["/health", "/ready", "/metrics"])
def test_healthcheck_and_scrapers_stay_out(monkeypatch, path):
    assert _run(_make_app(), monkeypatch, path=path) == []


def test_both_knobs_work(monkeypatch):
    assert _run(_make_app(), monkeypatch, HIBANA_LOG_REQUESTS="0") == []
    assert _run(_make_app(), monkeypatch, HIBANA_LOG_IGNORE="/v1/chat/completions") == []


def test_a_failing_request_still_gets_one_line(monkeypatch):
    lines = _run(_make_app(stats=False, error=True), monkeypatch)
    assert len(lines) == 1 and lines[0]["status"] == 500 and "boom" in lines[0]["error"], lines


def test_non_http_scopes_pass_through_silently():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        asyncio.run(RequestLogMiddleware(_make_app())({"type": "lifespan"}, _receive, _send))
    assert out.getvalue() == ""


# Through the real app: the handlers' counters, read from our engine Request's field names, land in the line.

def _request(**kw):
    base = dict(prompt_ids=[10, 11, 12], output_ids=[5, 6, 7], prefix_len=2, finish_reason="length", media=(),
                t_first_token=1.0, ttft=0.25, prefill_seconds=0.2, t_finish=1.5, spec_rounds=2, spec_proposed=6,
                spec_accepted=3, spec_emitted=3, spec_relaxed=1, params=SimpleNamespace(relaxed=True))
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("stream", [False, True])
def test_completions_log_the_engine_counters(monkeypatch, capsys, stream):
    monkeypatch.delenv("HIBANA_LOG_REQUESTS", raising=False)

    async def scenario():
        queue = asyncio.Queue()
        queue.put_nowait(([5], False, None))
        queue.put_nowait(([6, 7], True, "length"))
        ticket = SimpleNamespace(queue=queue, req=_request())
        engine = SimpleNamespace(submit=AsyncMock(return_value=ticket), cancel=Mock(), healthy=True)
        tok = SimpleNamespace(encode=Mock(), decode=lambda ids, **kw: "".join(map(str, ids)))
        app = create_app(engine, tok, SimpleNamespace(), {})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            response = await client.post("/v1/completions", json={
                "prompt": [10, 11, 12], "stream": stream, "max_tokens": 3, "temperature": 0, "ignore_eos": True})
            assert response.status_code == 200
            await client.get("/health")
    asyncio.run(scenario())
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert len(lines) == 1, lines
    line = lines[0]
    assert line["path"] == "/v1/completions" and line["status"] == 200
    assert (line["prompt_tokens"], line["completion_tokens"], line["cached_tokens"]) == (3, 3, 2)
    assert line["finish_reason"] == "length"
    assert line["ttft_ms"] == 250.0 and line["prefill_ms"] == 200.0 and line["decode_tok_s"] == 6.0
    assert (line["spec_rounds"], line["spec_accept_rate"], line["spec_emitted"], line["spec_relaxed"]) == (2, 0.5, 3, 1)
