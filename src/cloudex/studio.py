"""Cloudex Studio. A single-machine HTTP interface bound only to IPv4 loopback."""

import argparse
import gc
import getpass
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import psutil

from cloudex.gguf import GGUFEngine, catalog, free_vram

ROOT = Path.cwd()
UI = Path(__file__).with_name("ui")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/hub.js": ("hub.js", "text/javascript; charset=utf-8"),
    "/hub.css": ("hub.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/sky.png": ("sky.png", "image/png"),
    "/cloud.svg": ("cloud.svg", "image/svg+xml"),
}
MAX_BODY = 8 * 1024**2


def folders(kind):
    root = ROOT / kind
    if not root.exists():
        return {}
    marker = "config.json" if kind == "models" else "adapter_config.json"
    return {
        p.name: p
        for p in sorted(root.iterdir())
        if (p / marker).is_file() and any(p.glob("*.safetensors"))
    }


def choose_device(choice, model):
    import torch

    if choice == "auto":
        size = sum(p.stat().st_size for p in model.glob("*.safetensors"))
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > size * 1.2 + 1024**3:
            return "cuda"
        return "cpu"
    if choice not in ("cpu", "cuda"):
        raise ValueError("Unknown device")
    return choice


class Runtime:
    def __init__(self):
        from cloudex.hub import Hub

        self.hub = Hub(ROOT)
        self.lock = threading.Lock()
        self.engine = None
        self.key = None
        self.last_seen = time.monotonic()

    def release(self):
        if isinstance(self.engine, GGUFEngine):
            self.engine.close()
        self.key = self.engine = None
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def info(self):
        ggufs = catalog(ROOT)
        return {
            "app": "Cloudex",
            "name": getpass.getuser(),
            "models": [*folders("models"), *ggufs],
            "gguf": {
                key: {"size": model.size, "parts": model.parts, "architecture": model.architecture}
                for key, model in ggufs.items()
            },
            "adapters": list(folders("adapters")),
            "active": self.key,
            "busy": self.lock.locked(),
        }

    def run(self, action, args, send):
        if action == "hub":
            result = self.hub.handle(args["action"], args)
            if args["action"] == "inspect" and args.get("format") == "gguf":
                result.update(ram=psutil.virtual_memory().available, vram=free_vram())
            send(**result)
            return
        if action == "folder":
            directory = ROOT / "models"
            directory.mkdir(exist_ok=True)
            if sys.platform == "win32":
                os.startfile(directory)
            send(folder=str(directory))
            return
        if not self.lock.acquire(blocking=False):
            raise ValueError("Another task is running. Wait for it to finish.")
        try:
            if action == "unload":
                self.release()
                send(done=True)
                return
            if gguf := catalog(ROOT).get(args.get("model")):
                self.run_gguf(action, args, gguf, send)
                return
            model = folders("models").get(args.get("model"))
            if not model:
                raise ValueError("Choose a model in the Models panel first.")
            adapter = args.get("adapter") or ""
            if adapter and adapter not in folders("adapters"):
                raise ValueError("Adapter not found")
            weights = args.get("weights", "auto")
            kv = args.get("kv", "native")
            device = args.get("device", "auto")
            key = [model.name, device, weights, kv, adapter]
            if action == "train" or not self.engine or self.key[:5] != key:
                self.release()
                send(status="Preparing engine")
                actual = choose_device(device, model)
                if action == "train":
                    self.train(args, model, actual, weights, send)
                    return
                from cloudex import Engine

                send(status=f"Loading on {actual.upper()}")
                self.engine = Engine.open(
                    model,
                    device=actual,
                    weights=weights,
                    kv=kv,
                    adapter=folders("adapters").get(adapter),
                )
                self.key = key + [actual]
            engine = self.engine
            if action == "load":
                send(done=True, active=self.key)
                return
            if action == "bench":
                from cloudex.bench import benchmark

                send(status="Running three benchmark paths")
                prompt = engine.encode(args["prompt"])
                send(done=True, stats=benchmark(engine, prompt, tokens=16, repeats=3))
                return
            messages = args["messages"]
            if not messages or any(
                m["role"] not in ("assistant", "user", "system")
                or not isinstance(m["content"], str)
                for m in messages
            ):
                raise ValueError("Invalid chat messages")
            if engine.tokenizer.chat_template:
                ids = engine.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                ids = engine.encode(
                    "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
                )
            budget = max(1, min(2048, int(args["tokens"])))
            if len(ids) + budget > engine.context:
                raise ValueError("Context full. Shorten your message or start a new chat.")
            send(status="Thinking", active=self.key)
            tokens = []

            def update(token):
                tokens.append(token)
                answer = engine.tokenizer.decode(tokens, skip_special_tokens=True)
                if not answer.endswith("\ufffd"):
                    send(answer=answer)

            result = engine.generate_ids(
                ids, max_new_tokens=budget, temperature=float(args["temperature"]), on_token=update
            )
            send(
                done=True,
                answer=engine.tokenizer.decode(tokens, skip_special_tokens=True),
                stats={
                    "count": len(tokens),
                    "rate": len(tokens) / result.seconds,
                    "reused": result.reused_tokens,
                    "cache": result.cache_bytes,
                },
            )
        finally:
            self.lock.release()

    def run_gguf(self, action, args, model, send):
        if action == "train" or args.get("adapter"):
            raise ValueError(
                "Choose a pre-tuned GGUF for inference. LoRA training and adapters require "
                "a supported Safetensors model."
            )
        mode = args.get("ggufMode", "auto")
        context = int(args.get("context", 2048))
        key = [args["model"], mode, context, "gguf", ""]
        if not (
            isinstance(self.engine, GGUFEngine)
            and self.key[:5] == key
            and self.engine.model == model
        ):
            self.release()
            self.engine = GGUFEngine(model.path, mode, context)
        try:
            self.engine.start(send, for_chat=action == "chat")
        except BaseException:
            self.release()
            raise
        self.key = [*key, self.engine.label]
        if action == "load":
            send(done=True, active=self.key)
        elif action == "bench":
            send(status="Preparing GGUF benchmark", active=self.key)
            send(done=True, stats=self.engine.bench(args["prompt"], send))
        else:
            send(status="Generating", active=self.key)
            answer, stats = self.engine.chat(
                args["messages"],
                min(2048, int(args["tokens"])),
                float(args["temperature"]),
                send,
                deltas=args.get("streamDeltas") is True,
            )
            self.key[-1] = self.engine.label
            send(done=True, active=self.key, answer=answer, stats=stats)

    def train(self, args, model, device, weights, send):
        from cloudex.tune import train

        name = args["name"].strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError("Use letters, numbers, underscores or dashes for the adapter name.")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.jsonl"
            data.write_text(args["data"], encoding="utf-8")
            send(status=f"Training on {device.upper()}")
            result = train(
                model,
                data,
                ROOT / "adapters" / name,
                device=device,
                weights=weights,
                epochs=min(20, int(args["epochs"])),
                rank=min(64, int(args["rank"])),
            )
        send(done=True, stats=result, adapter=name)


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        origin = self.headers.get("Origin")
        return self.headers.get("Host") == host and origin in (None, "http://" + host)

    def headers_for(self, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; "
            "object-src 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()

    def emit(self, **obj):
        self.wfile.write((json.dumps(obj, allow_nan=False) + "\n").encode())
        self.wfile.flush()

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/info":
            self.server.runtime.last_seen = time.monotonic()
            self.headers_for("application/json")
            self.emit(**self.server.runtime.info())
        elif self.path in ASSETS:
            filename, mime = ASSETS[self.path]
            self.headers_for(mime)
            self.wfile.write((UI / filename).read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Cloudex") != "1":
            return self.send_error(403)
        if self.path not in ("/chat", "/hub", "/train", "/bench", "/load", "/unload", "/folder"):
            return self.send_error(404)
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or len(size) > 9 or int(size) > MAX_BODY:
            return self.send_error(413)
        self.headers_for("application/x-ndjson")
        try:
            self.server.runtime.run(
                self.path[1:], json.loads(self.rfile.read(int(size))), self.emit
            )
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - report backend failures to the desktop client
            try:
                self.emit(error=str(exc)[:600] or type(exc).__name__)
            except ConnectionError:
                return
        finally:
            self.server.runtime.last_seen = time.monotonic()

    def log_message(self, *args):
        pass


def open_app(url):
    if sys.platform == "win32":
        for relative in [
            "Microsoft/Edge/Application/msedge.exe",
            "Google/Chrome/Application/chrome.exe",
        ]:
            for variable in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"]:
                browser = Path(os.getenv(variable, "")) / relative
                if browser.is_file():
                    profile = Path(os.environ["LOCALAPPDATA"]) / "Cloudex" / "Browser"
                    return subprocess.Popen(
                        [
                            str(browser),
                            "--user-data-dir=" + str(profile),
                            "--no-first-run",
                            "--disable-background-mode",
                            "--no-default-browser-check",
                            "--app=" + url,
                            "--window-size=1340,880",
                        ]
                    )
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=47831)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--background", action="store_true", help="Serve without opening a window until idle"
    )
    options = parser.parse_args()
    url = f"http://127.0.0.1:{options.port}"
    os.environ.setdefault("OMP_NUM_THREADS", str(min(6, os.cpu_count() or 1)))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", options.port), Handler)
    except OSError:
        with urlopen(url + "/info", timeout=3) as reply:
            if json.load(reply).get("app") != "Cloudex":
                raise RuntimeError("Cloudex port already in use")
        if not options.headless and not options.background:
            open_app(url)
        return
    with server:
        server.runtime = Runtime()
        server.timeout = 2
        window = None if options.headless or options.background else open_app(url)
        print(url, flush=True)
        try:
            while (
                options.headless
                or (window is not None and window.poll() is None)
                or server.runtime.lock.locked()
                or server.runtime.hub.status()["state"] == "running"
                or time.monotonic() - server.runtime.last_seen < 180
            ):
                server.handle_request()
        finally:
            server.runtime.release()


if __name__ == "__main__":
    main()
