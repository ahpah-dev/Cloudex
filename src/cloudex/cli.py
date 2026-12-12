"""Cloudex command line."""

import argparse
import json
import sys

from .engine import Engine


def parser():
    root = argparse.ArgumentParser(prog="cloudex", description="Cloudex | Local language models")
    commands = root.add_subparsers(dest="command", required=True)
    for name, description in [
        ("run", "Generate text from a prompt"),
        ("chat", "Keep a chat session and its prefix cache in memory"),
        ("bench", "Compare dynamic KV, cold Cloudex and prefix reuse"),
        ("tune", "Fit a LoRA adapter to prompt/completion JSONL"),
    ]:
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("model", help="Local model directory")
        cmd.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
        cmd.add_argument("--weights", default="auto", choices=["auto", "fp32", "int8", "nf4"])
        if name == "tune":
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
        if name != "chat":
            cmd.add_argument("prompt", help="Text or - for standard input")
            cmd.add_argument("--chat-template", action="store_true")
        cmd.add_argument("--adapter", help="Local LoRA directory")
        cmd.add_argument("--kv", choices=["native", "int8"], default="native")
        cmd.add_argument("--chunk-size", type=int, default=512)
        cmd.add_argument("--tokens", type=int, default=64)
        cmd.add_argument("--draft", type=int, default=0, help="Greedy prompt lookup width")
        if name == "bench":
            cmd.add_argument("--repeats", type=int, default=3)
        else:
            cmd.add_argument("--temperature", type=float, default=0)
            cmd.add_argument("--top-k", type=int, default=40)
    return root


def chat(engine, options):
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
            engine.reset()
            continue
        if not text:
            continue
        turn = messages + [{"role": "user", "content": text}]
        prompt = engine.tokenizer.apply_chat_template(
            turn, tokenize=True, return_dict=False, add_generation_prompt=True
        )
        if len(prompt) + options["max_new_tokens"] > engine.context:
            print("Context full. Use /clear or shorten the message.")
            continue
        result = engine.generate_ids(prompt, **options)
        reply = engine.tokenizer.decode(result.tokens, skip_special_tokens=True)
        messages = turn + [{"role": "assistant", "content": reply}]
        print(f"cloud > {reply}")


def execute(args):
    if args.command == "tune":
        from .tune import train

        options = vars(args).copy()
        del options["command"]
        options["path"] = options.pop("model")
        print(json.dumps(train(**options), indent=2))
        return
    engine = Engine.open(
        args.model,
        device=args.device,
        weights=args.weights,
        adapter=args.adapter,
        kv=args.kv,
        chunk_size=args.chunk_size,
    )
    if args.command != "chat":
        text = sys.stdin.read() if args.prompt == "-" else args.prompt
    if args.command == "bench":
        from .bench import benchmark

        stats = benchmark(
            engine,
            engine.encode(text, chat=args.chat_template),
            tokens=args.tokens,
            repeats=args.repeats,
            draft_tokens=args.draft,
        )
        stats["weights"] = args.weights
        print(json.dumps(stats, indent=2))
        return
    options = {
        "max_new_tokens": args.tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "draft_tokens": args.draft,
    }
    if args.command == "chat":
        chat(engine, options)
    else:
        print(engine.generate(text, chat=args.chat_template, **options))


def main():
    cli = parser()
    try:
        execute(cli.parse_args())
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        cli.error(str(exc))
