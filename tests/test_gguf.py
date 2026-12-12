"""Exercise the real HTTP and Studio integration without model downloads or GPUs."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from cloudex import gguf, studio


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(studio, "ROOT", tmp_path)
    path = tmp_path / "models" / "local" / "tuned.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"GGUF...general.architecture\x08\0\0\0\x0d" + bytes(7) + b"inkling2_loop")
    return path


def test_catalog_only_complete_sets(tmp_path, local):
    folder = tmp_path / "hub/models--brand--moe/snapshots/abc/Q3"
    folder.mkdir(parents=True)
    first = folder / "model-00001-of-00002.gguf"
    second = folder / "model-00002-of-00002.gguf"
    first.write_bytes(b"GGUF1234")
    (folder / "mmproj-f16.gguf").write_bytes(b"GGUF")
    (folder / "empty.gguf").write_bytes(b"")
    assert list(gguf.catalog(tmp_path)) == ["GGUF · tuned.gguf"]
    second.write_bytes(b"GGUF12345")
    assets = gguf.catalog(tmp_path)
    assert assets["GGUF · tuned.gguf"].architecture == "inkling2_loop"
    assert assets["GGUF · " + first.name] == gguf.Checkpoint(first, 17, 2, "")
    assert len(assets) == 2
    with pytest.raises(ValueError, match="first shard"):
        gguf.GGUFEngine(second)


def test_discovery_ranks_local_matches(monkeypatch, local):
    def proc(port, cache, extra=(), host="127.0.0.1", model=local):
        return SimpleNamespace(
            info={"name": "llama-server.exe"},
            cmdline=lambda: [
                "llama-server",
                "--host",
                host,
                "--port",
                str(port),
                "-m",
                str(model),
                "--moe-cache-mib",
                str(cache),
                *extra,
            ],
        )

    processes = [
        proc(1, 300),
        proc(2, 900),
        proc(3, 600, host="0.0.0.0"),
        proc(4, 999, ["--lora", "tuned"]),
        proc(5, 220, ["--api-key-file", "private"]),
        proc(6, 222, model=local.parent / "missing.gguf"),
    ]
    monkeypatch.setattr(gguf.psutil, "process_iter", lambda _: processes)
    assert gguf._matching_servers(local) == [2, 1]


class LocalServer(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        result = {
            "/props": {"model_path": str(self.server.model)},
            "/slots": [{"is_processing": self.server.busy, "n_ctx": 16384}],
        }[self.path]
        self.wfile.write(json.dumps(result).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        self.send_response(200)
        self.end_headers()
        if self.path == "/apply-template":
            self.wfile.write(b'{"prompt":"rendered"}')
            return
        if self.path == "/tokenize":
            self.wfile.write(b'{"tokens":[6789]}')
            return
        events = [
            {"choices": [{"delta": {"reasoning_content": "hidden"}}]},
            {"choices": [{"delta": {"content": "Blue"}}]},
            {"choices": [{"delta": {"content": " skies"}}]},
            {
                "choices": [],
                "usage": {"completion_tokens": 3},
                "timings": {
                    "cache_n": 17,
                    "predicted_per_second": 8.4,
                    "draft_n": 4,
                    "draft_n_accepted": 2,
                },
            },
        ]
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        if not self.server.truncate:
            self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server(monkeypatch, local):
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalServer) as httpd:
        httpd.model = local
        httpd.requests = []
        httpd.busy = httpd.truncate = False
        monkeypatch.setattr(gguf, "_matching_servers", lambda _: [httpd.server_port])
        monkeypatch.setattr(gguf, "binary", lambda: pytest.fail("Started a duplicate server"))
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()


def test_studio_stream_bench_and_detach(server):
    runtime = studio.Runtime()
    args = {
        "model": "GGUF · tuned.gguf",
        "messages": [{"role": "user", "content": "sky"}],
        "temperature": 0.0,
        "tokens": 16,
    }
    events = []

    def emit(**data):
        events.append(data)

    runtime.run("load", args, emit)
    assert runtime.info()["active"][5] == f"Shared · {server.server_port}"
    runtime.run("chat", args, emit)
    assert [e["answer"] for e in events if "answer" in e] == ["Blue", "Blue skies", "Blue skies"]
    stats = events[-1]["stats"]
    assert stats["reused"] == 17 and stats["count"] == 3 and stats["decode"] == 8.4
    assert server.requests[3][1]["logit_bias"] == {"6789": -100}
    runtime.run("bench", {**args, "prompt": "sky"}, emit)
    assert len(events[-1]["stats"]["gguf"]) == 2
    assert [path for path, _ in server.requests] == ["/tokenize"] + [
        "/apply-template",
        "/tokenize",
        "/v1/chat/completions",
    ] * 3
    with pytest.raises(ValueError, match="Safetensors"):
        runtime.run("train", args, emit)
    runtime.run("unload", {}, emit)
    assert not runtime.info()["active"]
    runtime.run("load", args, emit)
    runtime.release()


def test_busy_or_wrong_model_no_duplicate(server, local):
    engine = gguf.GGUFEngine(local)
    server.busy = True
    with pytest.raises(RuntimeError, match="busy"):
        engine.start(print)
    server.busy = False
    server.model = local.parent / "other.gguf"
    server.model.write_bytes(b"GGUF")
    with pytest.raises(RuntimeError, match="unavailable"):
        engine.start(print)
    assert not server.requests


def test_disconnect_no_partial_success(server, local):
    engine = gguf.GGUFEngine(local)
    server.truncate = True
    engine.start(lambda **_: None)
    with pytest.raises(RuntimeError, match="ended"):
        engine.chat([{"role": "user", "content": "hello"}], 4, 0, lambda **_: None)


def test_launch_modes_and_unload(local, monkeypatch):
    help_text = "--moe-cache-mib --fit-target --fit on --cache-ram"
    server = gguf.GGUFEngine(local, "hybrid")
    args = server._command("llama-server", help_text)
    assert "--cpu-moe" in args and "--moe-cache-mib" in args
    assert "--moe-cache-mib" not in server._command("llama-server", "")
    server = gguf.GGUFEngine(local, "cpu")
    args = server._command("llama-server", help_text)
    assert args[args.index("-ngl") + 1] == "0"
    assert "--moe-cache-mib" not in args
    calls = []
    server.process = SimpleNamespace(
        poll=lambda: None,
        terminate=lambda: calls.append("stop"),
        wait=lambda timeout: calls.append("wait"),
    )
    server.close()
    server.close()
    assert calls == ["stop", "wait"]


@pytest.mark.parametrize(("free", "expected"), [(250, "CPU"), (5000, "AUTO"), (None, "AUTO")])
def test_auto_placement_and_child_cleanup(local, monkeypatch, free, expected):
    import io

    launched = []
    stopped = []

    def launch(command, **kwargs):
        launched.append((command, kwargs))
        return SimpleNamespace(
            poll=lambda: None,
            stdout=io.StringIO("started\n"),
            terminate=lambda: stopped.append("terminated"),
            wait=lambda timeout: None,
        )

    monkeypatch.setattr(gguf, "_matching_servers", lambda _: [])
    monkeypatch.setattr(gguf, "binary", lambda: "llama-server")
    monkeypatch.setattr(
        gguf, "gpu_info", lambda: (free * 1024**2 if free is not None else None, "12.0")
    )
    monkeypatch.setattr(
        gguf.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="--fit-target --moe-cache-mib"),
    )
    monkeypatch.setattr(gguf.subprocess, "Popen", launch)
    monkeypatch.setattr(gguf.GGUFEngine, "_json", lambda *a: {"status": "ok"})
    engine = gguf.GGUFEngine(local)
    engine.start(lambda **_: None)
    engine.start(lambda **_: None)
    assert engine.label == expected
    assert len(launched) == 1
    command, options = launched[0]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "--api-key" in command and "--offline" in command
    if expected == "CPU":
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "--moe-cache-mib" not in command
    else:
        assert "--moe-cache-mib" in command and "q8_0" in command
    engine.close()
    assert stopped == ["terminated"]


def test_qwen4_draft_head_fallback(local, monkeypatch):
    key = b"qwen4exp.nextn_predict_layers"
    header = b"GGUF...general.architecture\x08\0\0\0\x08" + bytes(7) + b"qwen4exp"
    local.write_bytes(header)
    help_text = "--spec-type draft-mtp,ngram-mod --spec-draft-n-max --spec-draft-n-ubatch"
    assert "--spec-type" not in gguf.GGUFEngine(local)._command("server", help_text)
    local.write_bytes(header + len(key).to_bytes(8, "little") + key + b"\x04\0\0\0\x01\0\0\0")
    engine = gguf.GGUFEngine(local)
    assert engine.model.mtp
    assert "--spec-type" not in engine._command("server", "")
    assert "--spec-type" not in gguf.GGUFEngine(local, "cpu")._command("server", help_text)
    attempts = []

    def launch(command, env):
        attempts.append(command)
        if "--spec-type" in command:
            engine.process = SimpleNamespace(poll=lambda: 1)
            raise RuntimeError("Unsupported draft head")

    monkeypatch.setattr(gguf, "_matching_servers", lambda _: [])
    monkeypatch.setattr(gguf, "binary", lambda: "server")
    monkeypatch.setattr(gguf, "gpu_info", lambda: (9 * 1024**3, "12.0"))
    monkeypatch.setattr(gguf.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=help_text))
    monkeypatch.setattr(engine, "_launch", launch)
    engine.start(lambda **_: None)
    assert len(attempts) == 2
    assert "draft-mtp,ngram-mod" in attempts[0] and "--spec-type" not in attempts[1]
    engine.close()


def test_stream_deltas_and_one_shared_probe_per_followup(server, monkeypatch):
    probes = []

    def find(path):
        probes.append(path)
        return [server.server_port]

    monkeypatch.setattr(gguf, "_matching_servers", find)
    runtime = studio.Runtime()
    args = {
        "model": "GGUF · tuned.gguf",
        "messages": [{"role": "user", "content": "Hi"}],
        "tokens": 128,
        "temperature": 0,
        "streamDeltas": True,
    }
    events = []

    def send(**event):
        events.append(event)

    runtime.run("load", args, send)
    probes.clear()
    runtime.run("chat", args, send)
    assert len(probes) == 1
    assert [r["delta"] for r in events if "delta" in r] == ["Blue", " skies"]
    assert [r["answer"] for r in events if "answer" in r] == ["Blue skies"]
    assert events[-1]["stats"]["accepted"] == 2
    assert events[-1]["stats"]["drafted"] == 4
    server.busy = True
    with pytest.raises(RuntimeError, match="busy"):
        runtime.run("chat", args, send)
    runtime.release()


@pytest.mark.parametrize(
    ("architecture", "capability", "vram", "enabled", "expect_sm120"),
    [
        ("qwen4exp", "12.0", 10, "1", True),
        ("qwen4exp", "12.0", 10, "0", False),
        ("qwen4exp", "12.0", 1, "1", False),
        ("qwen4exp", "8.9", 10, "1", False),
        ("inkling2_loop", "12.0", 10, "1", False),
    ],
)
def test_sm120_dispatch(local, monkeypatch, architecture, capability, vram, enabled, expect_sm120):
    import dataclasses

    monkeypatch.delenv("CLOUDEX_LLAMA_SERVER", raising=False)
    monkeypatch.setenv("CLOUDEX_SM120", enabled)
    monkeypatch.setattr(gguf, "_matching_servers", lambda _: [])
    monkeypatch.setattr(gguf, "binary", lambda: "stock")
    monkeypatch.setattr(gguf, "blackwell_binary", lambda: "custom")
    monkeypatch.setattr(gguf, "gpu_info", lambda: (vram * 1024**3, capability))
    monkeypatch.setattr(gguf.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=""))
    engine = gguf.GGUFEngine(local)
    engine.model = dataclasses.replace(engine.model, architecture=architecture)
    launches = []

    def launch(command, env):
        launches.append(command[0])
        if expect_sm120:
            assert env["CLOUDEX_SM120"] == "1"

    monkeypatch.setattr(engine, "_launch", launch)
    engine.start(lambda **_: None)
    assert launches == ["custom" if expect_sm120 else "stock"]
    engine.close()


def test_profile_only_for_matching_weights_and_budget(local, monkeypatch):
    model = gguf.checkpoint(local)
    runtime = local.with_name("llama-server.exe")
    data = {
        "file": local.name,
        "bytes": model.size,
        "host_layers": 20,
        "cache_mib": 2816,
        "ram_mib": 6850,
        "vram_mib": 10900,
        "custom": False,
    }
    local.with_name("qwen4-profile.json").write_text(json.dumps(data))
    monkeypatch.setattr(
        gguf.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * 1024**3)
    )
    free = 11 * 1024**3
    plan = gguf.tuned_split(runtime, model, 2048, free)
    assert plan == (20, 2816, False)
    assert gguf.tuned_split(runtime, model, 8192, free) is None
    assert gguf.tuned_split(runtime, model, 2048, free // 2) is None
    command = gguf.GGUFEngine(local)._command("server", "--moe-cache-mib", split=plan)
    assert command[command.index("-ncmoe") + 1] == "20"
    assert command[command.index("--moe-cache-mib") + 1] == "2816"
    assert command[command.index("-ctk") + 1] == "q8_0"
    local.write_bytes(b"GGUFchanged")
    assert gguf.tuned_split(runtime, gguf.checkpoint(local), 2048, free) is None
    monkeypatch.setattr(gguf.psutil, "virtual_memory", lambda: SimpleNamespace(available=1024**3))
    assert gguf.tuned_split(runtime, model, 2048, free) is None


def test_shared_budget_uses_real_window(server):
    engine = gguf.GGUFEngine(server.model, context=2048)
    engine.start(lambda **_: None)
    _, stats = engine.chat([{"role": "user", "content": "Hello"}], 131072, 0, lambda **_: None)
    assert stats["window"] == 16384 and stats["budget"] == 16382
    assert server.requests[-1][1]["max_tokens"] == 16382
    assert server.requests[-2][1]["content"] == "rendered"
    engine.prompt_size = lambda payload: 16384
    with pytest.raises(ValueError, match="Context full"):
        engine.chat([{"role": "user", "content": "Hello"}], 16384, 0, lambda **_: None)


def test_authenticated_local_gateway(server):
    from http.client import HTTPConnection

    with ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler) as api:
        api.runtime = studio.Runtime()
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()

        def request(path, body=None, **headers):
            client = HTTPConnection("127.0.0.1", api.server_port, timeout=5)
            client.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                headers,
            )
            reply = client.getresponse()
            data = reply.read()
            client.close()
            return reply.status, data

        ui = {"X-Cloudex": "1"}
        try:
            assert request("/v1/models")[0] == 401
            assert request("/connect", {"model": "GGUF · tuned.gguf"})[0] == 403
            server.busy = True  # Handshake only, no inference needed.
            status, data = request("/connect", {"model": "GGUF · tuned.gguf"}, **ui)
            assert not server.requests
            server.busy = False
            token = json.loads(data.splitlines()[-1])["token"]
            assert status == 200 and token.encode() not in request("/info")[1]
            auth = {"Authorization": "Bearer " + token}
            assert request("/v1/models", **auth, Origin="https://example.com")[0] == 403
            assert request("/v1/models", **auth, Host="example.org")[0] == 403
            status, data = request("/v1/models", **auth)
            assert status == 200 and json.loads(data)["data"][0]["id"] == "cloudex"
            for path in (
                "/v1/responses",
                "/v1/chat/completions",
                "/v1/messages?beta=true",
                "/v1/messages/count_tokens",
            ):
                header = {"x-api-key": token} if "messages" in path else auth
                payload = {"stream": True, "tools": [{"name": "echo"}], "model": "cloudex"}
                code, data = request(path, payload, **header)
                assert code == 200 and data.endswith(b"data: [DONE]\n\n")
                assert server.requests[-1] == (path.split("?")[0], payload)
            assert request("/unload", {}, **auth)[0] == 403
            assert request("/v1/other", {}, **auth)[0] == 403
            assert request("/disconnect", {}, **ui)[0] == 200
            assert request("/v1/responses", {}, **auth)[0] == 401
            assert api.runtime.engine.port == server.server_port
        finally:
            api.shutdown()
            thread.join()
            api.runtime.release()
