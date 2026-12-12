"""A/B test a local llama.cpp server. Model and generation settings stay fixed."""

import argparse
import hashlib
import json
import statistics
import time
from http.client import HTTPConnection
from pathlib import Path

PROMPTS = [
    "Explain how solar panels generate electricity, step by step, for a new homeowner.",
    "Describe how to organize a weekend trip by train, including planning, packing and tickets.",
    "Write a Python function that groups a list of words by their first letter. Include examples and tests.",
    "Explain how a refrigerator moves heat, including the role of the compressor and the refrigerant.",
]


def post(port, endpoint, data):
    conn = HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        conn.request("POST", endpoint, json.dumps(data), {"Content-Type": "application/json"})
        with conn.getresponse() as r:
            reply = json.load(r)
            if r.status != 200:
                raise RuntimeError(str(reply)[:300])
            return reply
    finally:
        conn.close()


def sample(port, question, tokens=64):
    conversation = [{"role": "user", "content": question}]
    prompt = post(
        port,
        "/apply-template",
        {
            "messages": conversation,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["prompt"]
    start = time.perf_counter()
    result = post(
        port,
        "/completion",
        {
            "prompt": prompt,
            "temperature": 0.4,
            "seed": 7351,
            "n_predict": tokens,
            "cache_prompt": True,
            "return_tokens": True,
            "stream": False,
        },
    )
    duration = time.perf_counter() - start
    ids = result["tokens"]
    t = result["timings"]
    if len(ids) != tokens or t["predicted_n"] != tokens or result.get("truncated"):
        raise RuntimeError(f"Invalid sample: got {len(ids)} tokens, needed {tokens}")
    return {
        "count": len(ids),
        "seconds": duration,
        "decode": t["predicted_per_second"],
        "decode_ms": t["predicted_ms"],
        "prefill_ms": t["prompt_ms"],
        "signature": hashlib.sha256(json.dumps([prompt, ids]).encode()).hexdigest(),
        "cache_n": t.get("cache_n"),
        "expert_misses": t.get("moe_cache_misses"),
        "drafted": t.get("draft_n"),
        "accepted": t.get("draft_n_accepted"),
    }


def measure(port, output, repeats=3):
    rows = []
    for i, prompt in enumerate(PROMPTS):
        for j in range(repeats if i else 1):
            row = sample(port, prompt)
            row.update(question=i, repeat=j)
            rows.append(row)
            print(
                i,
                j,
                round(row["decode"], 2),
                row["signature"][:10],
                row["expert_misses"],
                flush=True,
            )
            output.write_text(json.dumps(rows, indent=2), encoding="utf8")
    return rows


def compare(baseline, candidate):
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Sample counts differ or no data")
    for a, b in zip(baseline, candidate, strict=True):
        if any(a[k] != b[k] for k in ("signature", "count", "question", "repeat")):
            raise ValueError(f"Different prompt or token IDs at {a['question']}/{a['repeat']}")

    def median(rows, warm):
        values = [r["decode"] for r in rows if r["question"] and bool(r["repeat"]) == warm]
        return statistics.median(values)

    for warm in (False, True):
        a, b = median(baseline, warm), median(candidate, warm)
        print("repeat" if warm else "fresh", f"{a:.2f} -> {b:.2f} tok/s ({b / a - 1:+.1%})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--compare", nargs=2, type=Path)
    args = p.parse_args()
    if args.compare:
        compare(*(json.loads(f.read_text(encoding="utf8")) for f in args.compare))
    elif args.port and args.output:
        measure(args.port, args.output)
    else:
        p.error("Use --port with --output, or --compare OLD NEW")
