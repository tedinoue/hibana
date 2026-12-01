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
from hibana.engine import config
from hibana.engine.config import EngineConfig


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
            c = EngineConfig.from_env()  # as create_app passes them: the engine's config, read from this environment
            asyncio.run(RequestLogMiddleware(app, ignore=c.log_ignore, enabled=c.log_requests)(scope, _receive, _send))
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
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()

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


# How a stream ended: a client that went away, and a stop string, are not a normal end (outside review, 2026-12-01).

def _stream_lines(capsys, monkeypatch, body, updates, disconnect):
    """POST a streamed /v1/completions straight through the ASGI app. With `disconnect` the client goes away once the
    first body chunk is out; the engine request is then still unfinished (finish_reason "")."""
    monkeypatch.delenv("HIBANA_LOG_REQUESTS", raising=False)
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()

    async def scenario():
        queue = asyncio.Queue()
        for update in updates:
            queue.put_nowait(update)
        ticket = SimpleNamespace(queue=queue, req=_request(finish_reason="", finished=False, t_finish=0.0, spec_rounds=0))
        engine = SimpleNamespace(submit=AsyncMock(return_value=ticket), cancel=Mock(), healthy=True)
        tok = SimpleNamespace(encode=Mock(), decode=lambda ids, **kw: "".join(map(str, ids)))
        app = create_app(engine, tok, SimpleNamespace(), {})
        payload = json.dumps({"prompt": [10, 11, 12], "stream": True, "max_tokens": 9, "temperature": 0, "ignore_eos": True, **body}).encode()
        sent_body, first_chunk = False, asyncio.Event()

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await first_chunk.wait()
            if not disconnect:
                await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk.set()

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/v1/completions", "raw_path": b"/v1/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())],
                 "client": ("test", 1), "server": ("test", 80)}
        await asyncio.wait_for(app(scope, receive, send), timeout=20)
        assert engine.cancel.called
    asyncio.run(scenario())
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_a_client_that_leaves_a_stream_is_logged_as_cancelled(monkeypatch, capsys):
    lines = _stream_lines(capsys, monkeypatch, {}, [([5], False, None)], disconnect=True)
    assert len(lines) == 1, lines
    assert lines[0]["status"] == 200 and lines[0]["finish_reason"] == "cancelled", lines
    assert lines[0]["completion_tokens"] == 3 and "decode_tok_s" not in lines[0], lines


def test_a_stream_ended_by_a_stop_string_is_logged_as_stop(monkeypatch, capsys):
    # the server cancels the engine request itself here, so it is unfinished too: that must not read as a client leaving
    lines = _stream_lines(capsys, monkeypatch, {"stop": ["6"]}, [([5], False, None), ([6, 7], False, None)], disconnect=False)
    assert len(lines) == 1 and lines[0]["finish_reason"] == "stop", lines


def test_a_cancelled_request_is_logged_and_still_cancelled(monkeypatch):
    # uvicorn's StreamingResponse swallows the cancellation; other ASGI servers deliver it to the middleware
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise asyncio.CancelledError()
    monkeypatch.delenv("HIBANA_LOG_REQUESTS", raising=False)
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b""}
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(asyncio.CancelledError):
        asyncio.run(RequestLogMiddleware(app)(scope, _receive, _send))
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert len(lines) == 1 and lines[0]["status"] == 200 and lines[0]["error"] == "CancelledError", lines


def test_n_choices_log_the_whole_request_not_the_last_choice(monkeypatch, capsys):
    # every choice, and the one-token primer, wrote the same line: it showed whichever finished last
    from tests.unit.test_messages_api import decode, encode, render
    monkeypatch.delenv("HIBANA_LOG_REQUESTS", raising=False)
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()
    outputs = ["x", "one", "two two", "three three three"]
    reasons = ["length", "length", "stop", "stop"]

    async def scenario():
        submitted = []

        async def submit(ids, params, media=()):
            k = len(submitted)
            submitted.append(ids)
            out = encode(outputs[k])
            queue = asyncio.Queue()
            if k == 1:  # the first choice finishes after the others
                asyncio.get_running_loop().call_later(0.2, queue.put_nowait, (out, True, reasons[k]))
            else:
                queue.put_nowait((out, True, reasons[k]))
            return SimpleNamespace(queue=queue, req=_request(prompt_ids=list(ids), output_ids=out, prefix_len=7 if k == 0 else 1000,
                                                             finish_reason=reasons[k]))

        engine = SimpleNamespace(submit=AsyncMock(side_effect=submit), cancel=Mock(), healthy=True)
        app = create_app(engine, SimpleNamespace(encode=encode, decode=decode), SimpleNamespace(render=render), {})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            response = await client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "count"}], "max_tokens": 16, "temperature": 0.7, "n": 3,
                "chat_template_kwargs": {"enable_thinking": False}})
            assert response.status_code == 200, response.text
            return response.json()["usage"], [c["finish_reason"] for c in response.json()["choices"]]
    usage, finish = asyncio.run(scenario())
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert len(lines) == 1, lines
    line = lines[0]
    total = sum(len(encode(text)) for text in outputs[1:])
    assert usage["completion_tokens"] == total and len({len(encode(text)) for text in outputs}) == 4
    assert line["completion_tokens"] == total, line  # the sum over the choices, as the response's usage reports it
    assert line["prompt_tokens"] == usage["prompt_tokens"], line
    assert line["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"] == 7, line
    assert line["finish_reason"] == finish[0] == "length" and line["choices"] == 3, line


@pytest.mark.parametrize("changes,logged", [({}, 1), ({"log_requests": False}, 0), ({"log_ignore": "/x, /v1/models"}, 0),
                                            ({"log_ignore": "/x"}, 1)])
def test_the_app_takes_both_knobs_from_the_engines_config(capsys, changes, logged):
    async def scenario():
        engine = SimpleNamespace(submit=AsyncMock(), cancel=Mock(), healthy=True)
        with config.using(EngineConfig(**changes)):  # read when the app is created
            app = create_app(engine, SimpleNamespace(), SimpleNamespace(), {})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            assert (await client.get("/v1/models")).status_code == 200
    asyncio.run(scenario())
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert [line["path"] for line in lines] == ["/v1/models"] * logged
