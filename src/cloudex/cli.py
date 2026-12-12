"""Cloudex command line."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(prog="cloudex", description="Cloudex | Local language models")
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in [
        ("run", "Generate text from a prompt"),
        ("chat", "Keep a chat session and its prefix cache in memory"),
        ("bench", "Benchmark native prefix reuse or GGUF throughput"),
        ("tune", "Fit a LoRA adapter to prompt/completion JSONL"),
    ]:
        cmd = commands.add_parser(name, help=description)
        tuning = name == "tune"
        cmd.add_argument(
            "model",
            help="Local Safetensors directory" + ("" if tuning else " or GGUF file (first shard)"),
        )
        devices = ["auto", "cpu", "cuda"] if tuning else ["auto", "cpu", "cuda", "hybrid"]
        cmd.add_argument(
            "--device",
            default="auto",
            choices=devices,
            help=None
            if tuning
            else "GGUF supports auto, cpu and hybrid. Safetensors supports auto, cpu and cuda.",
        )
        cmd.add_argument("--weights", default="auto", choices=["auto", "fp32", "int8", "nf4"])
        if tuning:
            cmd.add_argument("data")
            cmd.add_argument("output")
            cmd.add_argument("--epochs", type=int, default=1)
            cmd.add_argument("--rank", type=int, default=8)
            cmd.add_argument("--lr", type=float, default=2e-4)
            cmd.add_argument("--accumulate", type=int, default=4)
            cmd.add_argument("--max-length", type=int, default=512)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--no-checkpoint", dest="checkpoint", action="store_false")
            continue
        cmd.add_argument("--context", type=int, help="GGUF context size, 512–131072 (default 4096)")
        if name != "chat":
            cmd.add_argument("prompt", help="Text or - for standard input")
            cmd.add_argument(
                "--chat-template", action="store_true", help="Format as chat (automatic for GGUF)"
            )
        cmd.add_argument("--adapter", help="Local LoRA directory")
        cmd.add_argument("--kv", choices=["native", "int8"])
        cmd.add_argument("--chunk-size", type=int)
        cmd.add_argument(
            "--tokens",
            type=int,
            default=None if name == "bench" else (16384 if name == "chat" else 64),
            help="Safetensors only. GGUF benchmarks use 16 tokens per pass."
            if name == "bench"
            else "Maximum generated tokens (chat defaults to 16384, run to 64)",
        )
        cmd.add_argument("--draft", type=int, default=0, help="Greedy prompt lookup width")
        if name == "bench":
            cmd.add_argument("--repeats", type=int)
        else:
            cmd.add_argument("--temperature", type=float, default=0)
            cmd.add_argument("--top-k", type=int)
    return root


def chat(respond, reset=None):
    messages = []
    print("   .--.\n _(    )_   Cloudex\n(________)  /clear to reset   /quit to exit")
    while True:
        try:
            text = input("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/clear":
            messages.clear()
            if reset:
                reset()
            continue
        if not text:
            continue
        turn = messages + [{"role": "user", "content": text}]
        reply = respond(turn)
        if reply is not None:
            messages = turn + [{"role": "assistant", "content": reply}]


def prompt_text(args):
    return sys.stdin.read() if args.prompt == "-" else args.prompt


def execute_gguf(args):
    if args.command == "tune":
        raise ValueError("LoRA training requires a Safetensors checkpoint directory.")
    if args.device == "cuda":
        raise ValueError("For GGUF, use --device auto, hybrid or cpu.")
    if args.weights != "auto":
        raise ValueError("Select a GGUF file with the desired precision and omit --weights.")
    if args.draft:
        raise ValueError("--draft is unavailable for GGUF.")
    unsupported = ["adapter", "kv", "chunk_size", "top_k"]
    if args.command == "bench":
        unsupported.extend(["tokens", "repeats"])
    for option in unsupported:
        if getattr(args, option, None) is not None:
            raise ValueError(
                f"--{option.replace('_', '-')} is unavailable for GGUF {args.command}."
            )
    context = 4096 if args.context is None else args.context
    if not 512 <= context <= 131072:
        raise ValueError("GGUF --context must be between 512 and 131072.")
    if args.command != "bench":
        if not 1 <= args.tokens <= 131072:
            raise ValueError(
                "--tokens must be 1–131072. The available context determines the actual limit."
            )
        if not 0 <= args.temperature <= 5:
            raise ValueError("GGUF --temperature must be between 0 and 5.")

    from .gguf import GGUFEngine

    def status(**event):
        if event.get("status"):
            print(event["status"], file=sys.stderr, flush=True)

    def respond(messages):
        if args.command == "chat":
            print("cloud > ", end="", flush=True)
        written = 0

        def send(**event):
            nonlocal written
            status(**event)
            chunk = event.get("delta")
            if chunk:
                print(chunk, end="", flush=True)
                written += len(chunk)

        reply, _ = engine.chat(messages, args.tokens, args.temperature, send, deltas=True)
        if not written:
            print(reply, end="")
        print()
        return reply

    engine = GGUFEngine(Path(args.model), mode=args.device, context=context)
    try:
        engine.start(status)
        if args.command == "chat":
            chat(respond)
        elif args.command == "bench":
            print(json.dumps(engine.bench(prompt_text(args), status), indent=2))
        else:
            respond([{"role": "user", "content": prompt_text(args)}])
    finally:
        engine.close()


def execute(args):
    model = Path(args.model)
    if model.suffix.lower() == ".gguf" and not model.is_dir():
        return execute_gguf(args)
    if args.device == "hybrid" or getattr(args, "context", None) is not None:
        raise ValueError("--device hybrid and --context require a GGUF file.")
    if args.command == "tune":
        from .tune import train

        options = vars(args).copy()
        del options["command"]
        options["path"] = options.pop("model")
        print(json.dumps(train(**options), indent=2))
        return

    from .engine import Engine

    engine = Engine.open(
        args.model,
        device=args.device,
        weights=args.weights,
        adapter=args.adapter,
        kv=args.kv or "native",
        chunk_size=512 if args.chunk_size is None else args.chunk_size,
    )
    if args.command != "chat":
        text = prompt_text(args)
    if args.command == "bench":
        from .bench import benchmark

        stats = benchmark(
            engine,
            engine.encode(text, chat=args.chat_template),
            tokens=64 if args.tokens is None else args.tokens,
            repeats=3 if args.repeats is None else args.repeats,
            draft_tokens=args.draft,
        )
        stats["weights"] = args.weights
        print(json.dumps(stats, indent=2))
        return
    options = {
        "max_new_tokens": args.tokens,
        "temperature": args.temperature,
        "top_k": 40 if args.top_k is None else args.top_k,
        "draft_tokens": args.draft,
    }
    if args.command == "chat":

        def respond(turn):
            prompt = engine.tokenizer.apply_chat_template(
                turn, tokenize=True, return_dict=False, add_generation_prompt=True
            )
            if len(prompt) >= engine.context:
                print("Context full. Use /clear or shorten the message.")
                return None
            result = engine.generate_ids(
                prompt,
                **{**options, "max_new_tokens": min(args.tokens, engine.context - len(prompt))},
            )
            reply = engine.tokenizer.decode(result.tokens, skip_special_tokens=True)
            print(f"cloud > {reply}")
            return reply

        chat(respond, engine.reset)
    else:
        print(engine.generate(text, chat=args.chat_template, **options))


def main():
    cli = parser()
    try:
        execute(cli.parse_args())
    except (ValueError, OSError, ImportError, RuntimeError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
