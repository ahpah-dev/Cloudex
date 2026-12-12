"""GGUF text inference with a local llama.cpp server. No torch imports required."""

import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psutil

from .hub import GGUF_PART, gguf_keys, gguf_name

HOST = "127.0.0.1"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ARCH = re.compile(rb"general\.architecture\x08\0\0\0(.)\0{7}([a-zA-Z0-9_.-]{1,64})", re.DOTALL)


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    size: int
    parts: int
    architecture: str
    mtp: bool = False


def checkpoint(path):
    """Keep snapshot filenames intact so llama.cpp can locate adjacent shards."""
    path = Path(path).absolute()
    part = GGUF_PART.fullmatch(path.name)
    if not gguf_name(path.name) or (part and part[2] != "00001"):
        raise ValueError("Choose a full GGUF text model or its first shard.")
    count = int(part[3]) if part else 1
    if not count:
        raise ValueError("Invalid GGUF shard count.")
    size = 0
    architecture = ""
    mtp = False
    for i in range(1, count + 1):
        file = path if i == 1 else path.with_name(f"{part[1]}-{i:05}-of-{part[3]}{path.suffix}")
        with file.open("rb") as stream:
            header = stream.read(8192 if i == 1 else 4)
        if not header.startswith(b"GGUF"):
            raise ValueError(f"Invalid GGUF file {file.name}.")
        if i == 1 and (match := ARCH.search(header)):
            architecture = match[2][: match[1][0]].decode("ascii")
            # Qwen4 GGUFs can ship without the optional next-token prediction head.
            # Match the length-prefixed key and its GGUF uint32 value in metadata.
            name = architecture.encode("ascii") + b".nextn_predict_layers"
            marker = len(name).to_bytes(8, "little") + name + (4).to_bytes(4, "little")
            if architecture.startswith("qwen4") and marker in header:
                layers = header.partition(marker)[2][:4]
                mtp = len(layers) == 4 and int.from_bytes(layers, "little") > 0
        size += file.stat().st_size
    return Checkpoint(path, size, count, architecture, mtp)


def catalog(root):
    models = {}
    for path, key in gguf_keys(root).items():
        try:
            models[key] = checkpoint(path)
        except (OSError, ValueError):
            continue
    return models


def blackwell_binary():
    """Use only an explicitly installed side build, never executable files in a model."""
    path = os.environ.get("CLOUDEX_SM120_SERVER")
    if path:
        candidate = Path(path).expanduser().absolute()
        if not candidate.is_file():
            raise ValueError("CLOUDEX_SM120_SERVER must point to a custom llama-server executable.")
        return str(candidate)
    # Windows Studio installs the tested build next to its own interpreter.
    candidate = Path(sys.prefix) / "cloudex-sm120" / "llama-server.exe"
    if candidate.is_file() and candidate.with_name("verified").is_file():
        return str(candidate)
    return None


def tuned_split(executable, model, context, free):
    """Apply a locally measured profile only to its exact model and memory budget."""
    path = Path(executable).with_name("qwen4-profile.json")
    if not path.is_file() or free is None or context > 4096:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data["file"] == model.path.name
            and data["bytes"] == model.size
            and free >= data["vram_mib"] * 1024**2
            and psutil.virtual_memory().available >= data["ram_mib"] * 1024**2
            and 1 <= int(data["host_layers"]) <= 256
            and 64 <= int(data["cache_mib"]) < free // 1024**2
        ):
            return int(data["host_layers"]), int(data["cache_mib"]), data["custom"] is True
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def binary():
    custom = os.environ.get("CLOUDEX_LLAMA_SERVER")
    unsloth = Path.home() / ".unsloth/llama.cpp/build/bin/Release/llama-server.exe"
    if custom:
        candidate = Path(custom).expanduser()
        if not candidate.is_file():
            raise ValueError("CLOUDEX_LLAMA_SERVER must point to a llama-server executable.")
        return str(candidate.absolute())
    if unsloth.is_file():
        return str(unsloth)
    server = shutil.which("llama-server")
    if not server:
        raise ValueError(
            "Install a recent llama.cpp build with support for your architecture and set "
            "CLOUDEX_LLAMA_SERVER to its llama-server executable. Then restart Cloudex."
        )
    return server


def _option(args, *names, default=None):
    for name in names:
        if name in args:
            return args[args.index(name) + 1]
    return default


def _matching_servers(path):
    """Discover only explicit, local standalone servers with the very same weights."""
    matches = []
    for process in psutil.process_iter(["name"]):
        if (process.info["name"] or "").lower() not in ("llama-server.exe", "llama-server"):
            continue
        try:
            args = process.cmdline()
            if _option(args, "--host") != HOST:
                continue
            model = _option(args, "-m", "--model")
            if not model or not os.path.isabs(model) or not path.samefile(model):
                continue
            if any(s.startswith(("--lora", "--api-key", "--control-vector")) for s in args):
                continue
            port = int(_option(args, "--port", default="8080"))
            cache = _option(args, "--moe-cache-mib", default="0")
            if 0 < port <= 65535:
                matches.append((int(cache) if cache.isdigit() else 0, port))
        except (psutil.Error, OSError, IndexError, ValueError):
            continue
    return [port for _, port in sorted(matches, reverse=True)]


def gpu_info():
    """Return (free bytes, compute capability) for the NVIDIA GPU with most free VRAM."""
    query = shutil.which("nvidia-smi")
    if not query:
        return None, None
    try:
        free = subprocess.run(
            [query, "--query-gpu=memory.free,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=HIDDEN,
            check=True,
        ).stdout
        return max(
            (int(amount) * 1024**2, capability.strip())
            for amount, capability in (line.split(",") for line in free.splitlines())
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None


def free_vram():
    return gpu_info()[0]


class GGUFEngine:
    def __init__(self, model, mode="auto", context=4096):
        if mode not in ("auto", "hybrid", "cpu"):
            raise ValueError("Choose Auto, Hybrid or CPU for GGUF.")
        if not 512 <= int(context) <= 131072:
            raise ValueError("Choose a context between 512 and 131072 tokens.")
        self.model = checkpoint(model)
        self.mode = mode
        self.placement = mode
        self.inkling_bias = None
        self.context = self.window = int(context)
        self.process = None
        self.port = None
        self.token = None
        self.label = ""
        self.logs = deque(maxlen=16)

    def close(self):
        child, self.process = self.process, None
        self.window = self.context
        self.port = self.token = None
        self.inkling_bias = None
        self.label = ""
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    @contextmanager
    def _request(self, endpoint, payload=None, timeout=2, *, passthrough=False):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        try:
            if payload is None:
                conn.request("GET", endpoint, headers=headers)
            else:
                conn.request("POST", endpoint, json.dumps(payload), headers=headers)
            response = conn.getresponse()
            if response.status != 200 and not passthrough:
                error = response.read(4096).decode("utf-8", "replace")
                try:
                    error = json.loads(error)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    pass
                raise RuntimeError(f"llama.cpp HTTP {response.status} · {str(error)[:400]}")
            with response:
                yield response
        finally:
            conn.close()

    def _json(self, path):
        with self._request(path) as response:
            return json.load(response)

    def _reuse(self, *, connect=False):
        previous = self.port
        ports = _matching_servers(self.model.path)
        for port in ports:
            self.port = port
            try:
                props = self._json("/props")
                if not self.model.path.samefile(props["model_path"]):
                    continue
                slots = self._json("/slots")
                if slots and (connect or any(slot.get("is_processing") is False for slot in slots)):
                    self.window = min(
                        int(
                            slot.get("n_ctx")
                            or props.get("default_generation_settings", {}).get("n_ctx")
                            or self.context
                        )
                        for slot in slots
                    )
                    self.label = f"Shared · {port}"
                    return True
            except (
                OSError,
                http.client.HTTPException,
                RuntimeError,
                KeyError,
                ValueError,
                TypeError,
            ):
                continue
        self.port = previous if previous in ports else None
        if ports:
            raise RuntimeError(
                "The existing server for this model is busy or unavailable. Retry when idle."
            )
        return False

    def _command(self, executable, help_text, *, draft=True, split=None):
        cmd = [
            executable,
            "--host",
            HOST,
            "--port",
            str(self.port),
            "--api-key",
            self.token,
            "-m",
            str(self.model.path),
            "--parallel",
            "1",
            "--jinja",
            "--no-webui",
            "--offline",
            "--no-warmup",
            "-c",
            str(self.context),
            "-b",
            "256",
            "-ub",
            "128",
            "-t",
            str(psutil.cpu_count(logical=False) or 4),
        ]
        if "--cache-ram" in help_text:
            cmd.extend(["--cache-ram", "0"])
        if self.placement == "cpu":
            cmd.extend(["-ngl", "0", "--device", "none"])
            if "--fit " in help_text:
                cmd.extend(["--fit", "off"])
        else:
            cmd.extend(["--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0"])
            if split:
                cmd.extend(["--fit", "off", "-ngl", "all", "-ncmoe", str(split[0])])
            elif "--fit-target" in help_text:
                cmd.extend(["--fit", "on", "--fit-target", "768"])
            if self.mode == "hybrid":
                cmd.append("--cpu-moe")
            if "--moe-cache-mib" in help_text:
                cmd.extend(["--moe-cache-mib", str(split[1]) if split else "auto"])
            if (
                draft
                and self.model.mtp
                and all(
                    option in help_text
                    for option in (
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        "--spec-draft-n-ubatch",
                    )
                )
            ):
                # The target verifies the embedded draft head. Keep its scratch
                # allocation small so the expert cache retains room on the GPU.
                cmd.extend(
                    [
                        "--spec-type",
                        "draft-mtp,ngram-mod" if "ngram-mod" in help_text else "draft-mtp",
                        "--spec-draft-n-max",
                        "4",
                        "--spec-draft-n-ubatch",
                        "64",
                    ]
                )
        return cmd

    def _read_logs(self, stream):
        with stream:
            for line in stream:
                self.logs.append(line.strip()[:500])

    def start(self, send, *, for_chat=False, connect=False):
        if self.process is not None:
            if self.process.poll() is None:
                return
            self.close()
        if for_chat and self.port is not None:
            # chat() verifies the file and selects an idle server right before sending.
            return
        if self.mode == "auto" and self._reuse(connect=connect):
            send(status=f"Using local llama.cpp on port {self.port}")
            return
        free, capability = gpu_info() if self.mode != "cpu" else (None, None)
        self.placement = (
            "cpu"
            if self.mode == "auto" and free is not None and free < 1536 * 1024**2
            else self.mode
        )
        optimized = None
        if (
            self.placement != "cpu"
            and self.model.architecture.startswith("qwen4")
            and capability == "12.0"
            and not os.environ.get("CLOUDEX_LLAMA_SERVER")
            and os.environ.get("CLOUDEX_SM120") != "0"
        ):
            optimized = blackwell_binary()
        executable = optimized or binary()
        if self.placement != self.mode:
            send(status="Starting on CPU · low free VRAM")
        else:
            send(status="Starting llama.cpp · " + self.placement.upper())
        env = os.environ.copy()
        if optimized:
            env["CLOUDEX_SM120"] = "1"
        if self.placement == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        help_text = subprocess.run(
            [executable, "--help"],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=HIDDEN,
            check=True,
        ).stdout
        split = None
        if optimized and self.mode == "auto" and "--moe-cache-mib" in help_text:
            split = tuned_split(executable, self.model, self.context, free)
        if split:
            env.update(
                LLAMA_MOE_CACHE_DEVICE="1",
                LLAMA_MOE_CACHE_MATERIALIZE="1",
                LLAMA_MOE_LAYER_MAJOR="1",
                GGML_CUDA_GRAPH_OPT="1",
                GGML_CUDA_PDL="1",
            )
            if "CLOUDEX_SM120" not in os.environ:
                env["CLOUDEX_SM120"] = "1" if split[2] else "0"
        for draft, profile in ([(True, split)] if split else []) + [(True, None), (False, None)]:
            with socket.socket() as sock:
                sock.bind((HOST, 0))
                self.port = sock.getsockname()[1]
            self.token = secrets.token_urlsafe(32)
            command = self._command(executable, help_text, draft=draft, split=profile)
            try:
                self._launch(command, env)
                if optimized:
                    self.label += " · SM120" if env["CLOUDEX_SM120"] == "1" else " · Tuned"
                return
            except BaseException as exc:
                retry = (
                    isinstance(exc, RuntimeError)
                    and (profile or "--spec-type" in command)
                    and self.process is not None
                    and self.process.poll() is not None
                )
                self.close()
                if not retry:
                    raise
                send(
                    status="Retrying with automatic placement"
                    if profile
                    else "Retrying without the draft head"
                )

    def _launch(self, command, env):
        self.logs.clear()
        self.process = subprocess.Popen(
            command,
            env=env,
            creationflags=HIDDEN,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        reader = threading.Thread(target=self._read_logs, args=(self.process.stdout,), daemon=True)
        reader.start()
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                reader.join(timeout=1)
                lines = [s for s in self.logs if "error" in s.lower() or "fail" in s.lower()]
                detail = " ".join((lines or list(self.logs))[:3]).replace(self.token, "***")
                raise RuntimeError("llama.cpp could not load this GGUF. " + detail[:450])
            try:
                if self._json("/health").get("status") == "ok":
                    self.label = self.placement.upper() + (
                        " · MTP" if "--spec-type" in command else ""
                    )
                    return
            except (OSError, RuntimeError, http.client.HTTPException):
                pass
            time.sleep(0.25)
        raise RuntimeError("Timed out loading GGUF. Try a smaller quantization or context.")

    def prompt_size(self, payload):
        template = {
            k: payload[k]
            for k in ("messages", "chat_template_kwargs", "tools", "tool_choice")
            if k in payload
        }
        with self._request("/apply-template", template, timeout=30) as response:
            prompt = json.load(response)["prompt"]
        options = {"content": prompt, "add_special": True, "parse_special": True}
        with self._request("/tokenize", options, timeout=30) as response:
            return len(json.load(response)["tokens"])

    def chat(self, messages, tokens, temperature, send, *, deltas=False):
        if not messages or any(
            not isinstance(m, dict)
            or m.get("role") not in ("user", "system", "assistant")
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("Invalid chat messages.")
        if not 0 <= float(temperature) <= 5:
            raise ValueError("Invalid temperature.")
        # Recheck the exact file and slot on each turn, including long-lived CLI chats.
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError("Local llama.cpp stopped. Load the model again.")
        if self.process is None and not self._reuse():
            raise RuntimeError("Shared server stopped. Load the model again.")
        payload = {
            "messages": messages,
            "temperature": float(temperature),
            "stream": True,
            "max_tokens": max(1, min(131072, int(tokens))),
            "cache_prompt": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_budget": 0,
        }
        if self.model.architecture.startswith("inkling"):
            payload["chat_template_kwargs"]["reasoning_effort"] = 0.0
            # Some fine-tunes still open a thinking block at zero effort. Ask the
            # model's own tokenizer for the delimiter instead of assuming a fixed ID.
            if self.inkling_bias is None:
                special = {
                    "content": "<|content_thinking|>",
                    "add_special": False,
                    "parse_special": True,
                }
                try:
                    with self._request("/tokenize", special, timeout=15) as response:
                        ids = json.load(response)["tokens"]
                except (OSError, RuntimeError, KeyError, ValueError, http.client.HTTPException):
                    ids = []
                self.inkling_bias = {str(ids[0]): -100} if len(ids) == 1 else {}
            if self.inkling_bias:
                payload["logit_bias"] = self.inkling_bias
        prompt_size = self.prompt_size(payload)
        available = self.window - prompt_size - 1
        if available < 1:
            raise ValueError(
                f"Context full ({self.window:,} tokens). Start a new chat or use a larger window."
            )
        budget = payload["max_tokens"] = min(payload["max_tokens"], available)
        send(status=f"Generating · up to {budget:,} tokens", budget=budget, window=self.window)
        start = time.perf_counter()
        first = None
        chunks = []
        timings = {}
        count = 0
        complete = limited = False
        try:
            with self._request("/v1/chat/completions", payload, timeout=300) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    data = raw[5:].strip()
                    if data == b"[DONE]":
                        complete = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RuntimeError(str(event["error"])[:400])
                    timings.update(event.get("timings") or {})
                    usage = event.get("usage") or {}
                    count = usage.get("completion_tokens", count)
                    for choice in event.get("choices", []):
                        limited |= choice.get("finish_reason") == "length"
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            if first is None:
                                first = time.perf_counter()
                            chunks.append(text)
                            if deltas:
                                send(delta=text)
                            else:
                                send(answer="".join(chunks))
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Local llama.cpp stream interrupted. {exc}") from exc
        elapsed = time.perf_counter() - start
        if not complete:
            raise RuntimeError("llama.cpp ended the response early.")
        if first is None:
            raise RuntimeError("No visible text generated. Increase the response limit.")
        count = timings.get("predicted_n") or count
        return "".join(chunks), {
            "count": count,
            "budget": budget,
            "prompt": prompt_size,
            "window": self.window,
            "limited": limited or count >= budget,
            "rate": count / elapsed,
            "reused": timings.get("cache_n", 0),
            "first_ms": (first - start) * 1000,
            "decode": timings.get("predicted_per_second") or 0,
            "drafted": timings.get("draft_n", 0),
            "accepted": timings.get("draft_n_accepted", 0),
        }

    def bench(self, prompt, send):
        samples = []
        for name in ("First pass", "Repeated prompt"):
            send(status=name)
            _, stats = self.chat([{"role": "user", "content": prompt}], 16, 0, lambda **_: None)
            samples.append(stats)
        return {"gguf": samples}
