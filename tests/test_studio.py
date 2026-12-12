import http.client
import json
import threading
from contextlib import closing
from http.server import ThreadingHTTPServer

import pytest

from cloudex import studio


def test_stream_matches_returned_ids(engine):
    emitted = []
    result = engine.generate_ids(
        [2, 3, 4] * 4, max_new_tokens=9, draft_tokens=3, on_token=emitted.append, ignore_eos=True
    )
    assert emitted == result.tokens


def test_chat_template_ids(engine):
    engine.tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    assert engine.encode("cloud sky", chat=True) == [2, 4]


def test_studio_jobs(checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "ROOT", tmp_path)
    monkeypatch.setattr(
        studio, "folders", lambda kind: {"local": checkpoint} if kind == "models" else {}
    )
    runtime = studio.Runtime()
    args = {
        "model": "local",
        "device": "cpu",
        "temperature": 0,
        "tokens": 4,
        "messages": [{"role": "user", "content": "cloud"}],
    }
    events = []

    def send(**data):
        events.append(data)

    runtime.run("chat", args, send)
    assert events[-1]["done"] and events[-1]["stats"]["count"] > 0
    assert runtime.info()["active"][-1] == "cpu"
    args.update(name="tiny", data='{"prompt":"sky","completion":"blue"}', rank=2, epochs=1)
    runtime.run("train", args, send)
    assert events[-1]["stats"]["steps"] == 1
    assert (tmp_path / "adapters/tiny/adapter_model.safetensors").is_file()
    assert not runtime.info()["active"]
    with pytest.raises(ValueError, match="Choose a model"):
        runtime.run("load", {"model": "../unknown"}, send)


def test_loopback_and_origin():
    with ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler) as server:
        server.runtime = studio.Runtime()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            client.request("GET", "/info")
            assert json.load(client.getresponse())["app"] == "Cloudex"
            client.request(
                "POST", "/unload", "{}", {"Origin": "https://example.com", "X-Cloudex": "1"}
            )
            assert client.getresponse().status == 403
            client.request("GET", "/", headers={"Host": "example.com"})
            assert client.getresponse().status == 403
            client.request("GET", "/")
            assert b"Ask Cloudex" in client.getresponse().read()
            client.close()
        finally:
            server.shutdown()
            thread.join()


def test_studio_exclusive_listener():
    with studio.StudioServer(("127.0.0.1", 0), studio.Handler) as first:
        address = first.server_address
        with pytest.raises(OSError):
            studio.StudioServer(address, studio.Handler).server_close()


def test_agent_assets_and_inventory():
    with studio.StudioServer(("127.0.0.1", 0), studio.Handler) as server:
        server.runtime = studio.Runtime()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with closing(http.client.HTTPConnection(*server.server_address, timeout=5)) as client:
                client.request("GET", "/")
                assert b'src="agents.js"' in client.getresponse().read()
                client.request("GET", "/agents.js")
                assert b"function agentPanel(" in client.getresponse().read()
                client.request("POST", "/agents", "{}", {"X-Cloudex": "1"})
                data = json.load(client.getresponse())
                assert any(item["id"] == "codex" for item in data["clients"])
        finally:
            server.shutdown()
            thread.join()
