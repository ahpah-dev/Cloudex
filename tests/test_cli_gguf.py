import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cloudex import cli

MODEL = "moe-00001-of-00002.GGUF"


@pytest.fixture
def backend(monkeypatch):
    calls = []

    class FakeEngine:
        def __init__(self, model, mode, context):
            calls.append(("open", model, mode, context))

        def start(self, send):
            send(status="Loading")

        def chat(self, messages, tokens, temperature, send, *, deltas):
            calls.append(("chat", messages, tokens, temperature))
            assert deltas
            send(delta="Sun")
            send(delta="ny.")
            return "Sunny.", {}

        def bench(self, prompt, send):
            calls.append(("bench", prompt))
            send(status="Benchmarking")
            send(answer="Exclude me from JSON")
            return {"speed": 12.5}

        def close(self):
            calls.append(("close",))

    monkeypatch.setitem(sys.modules, "cloudex.gguf", SimpleNamespace(GGUFEngine=FakeEngine))
    return calls


def invoke(*args):
    cli.execute(cli.parser().parse_args(args))


def test_gguf_run_streams_once(backend, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("Forecast?"))
    invoke(
        "run",
        MODEL,
        "-",
        "--device",
        "hybrid",
        "--context",
        "8192",
        "--tokens",
        "128",
        "--temperature",
        "0.4",
    )
    assert backend == [
        ("open", Path(MODEL), "hybrid", 8192),
        ("chat", [{"role": "user", "content": "Forecast?"}], 128, 0.4),
        ("close",),
    ]
    output = capsys.readouterr()
    assert output.out == "Sunny.\n"
    assert output.err == "Loading\n"


def test_gguf_chat_clear(backend, monkeypatch):
    turns = iter(["Day one", "Tomorrow", "/clear", "Next week", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(turns))
    invoke("chat", MODEL)
    assert backend[0] == ("open", Path(MODEL), "auto", 4096)
    assert backend[2][1] == [
        {"role": "user", "content": "Day one"},
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "Tomorrow"},
    ]
    assert backend[3][1] == [{"role": "user", "content": "Next week"}]
    assert backend[-1] == ("close",)


def test_gguf_bench_clean_json(backend, capsys):
    invoke("bench", MODEL, "Hello", "--device", "cpu")
    output = capsys.readouterr()
    assert json.loads(output.out) == {"speed": 12.5}
    assert "Benchmarking" in output.err
    assert backend == [("open", Path(MODEL), "cpu", 4096), ("bench", "Hello"), ("close",)]


def test_gguf_cleanup_after_startup_failure(backend, monkeypatch):
    def fail(self, send):
        raise RuntimeError("Failed to start")

    monkeypatch.setattr(sys.modules["cloudex.gguf"].GGUFEngine, "start", fail)
    with pytest.raises(RuntimeError, match="Failed to start"):
        invoke("run", MODEL, "Hi")
    assert backend[-1] == ("close",)


@pytest.mark.parametrize(
    "args",
    [
        ("run", MODEL, "hi", "--device", "cuda"),
        ("run", MODEL, "hi", "--adapter", "./custom"),
        ("chat", MODEL, "--weights", "nf4"),
        ("chat", MODEL, "--kv", "int8"),
        ("chat", MODEL, "--context", "256"),
        ("chat", MODEL, "--temperature", "nan"),
        ("chat", MODEL, "--tokens", "131073"),
        ("bench", MODEL, "hi", "--repeats", "3"),
        ("bench", MODEL, "hi", "--tokens", "64"),
        ("tune", MODEL, "data", "output"),
        ("run", "./dense", "hi", "--device", "hybrid"),
        ("bench", "./dense", "hi", "--context", "4096"),
    ],
)
def test_incompatible_arguments_before_startup(backend, args):
    with pytest.raises(ValueError):
        invoke(*args)
    assert not backend


def test_gguf_long_reply(backend):
    invoke("run", MODEL, "Hello", "--context", "131072", "--tokens", "65536")
    assert backend[1][2] == 65536
