"""Compare DeepSeek V4.1 Flash EXL3 served by Flare with the same pack served by vLLM.

Both servers need both boards, so each endpoint is recorded separately and the
recordings are compared offline:

    python -m qualify.dsv41_exl3_compare record http://127.0.0.1:18002 flare.json --model MODEL
    python -m qualify.dsv41_exl3_compare record http://127.0.0.1:18001 vllm.json --model MODEL
    python -m qualify.dsv41_exl3_compare compare flare.json vllm.json

`record` sends a fixed prompt set at temperature 0 with logprobs, at concurrency 1,
and the same set at concurrency 4. It records generated tokens, their
logprobs, whether tool calls parsed, time to first token, and decode rate.
`compare` reports, per prompt, the first token position where the two
endpoints diverge, the largest logprob difference before it, and both
endpoints' throughput.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE = [
    "Write a Python function that merges overlapping intervals and returns them sorted.",
    "Write a Rust function that parses a semantic version string into a struct, with error handling.",
    "Explain what this shell pipeline does and fix its quoting bug: for f in $(ls *.txt); do wc -l $f; done",
    "Write a SQL query that returns the three most recent orders per customer.",
    "Implement an LRU cache in Python with O(1) get and put, without functools.",
]
REASONING = [
    "A train leaves at 9:40 and arrives at 13:05, with a 25-minute stop. How long was it moving?",
    "If 3 machines make 3 widgets in 3 minutes, how long do 100 machines take to make 100 widgets?",
    "Is 2^61 - 1 prime? Explain how you would check without a computer.",
    "Three boxes are labeled apples, oranges and mixed, and all labels are wrong. "
    "Drawing one fruit from one box, how do you relabel them?",
    "Estimate how many piano tuners work in a city of one million people, stating each assumption.",
]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                     "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]
TOOL_PROMPTS = [
    "What is the weather in Vienna right now?",
    "Compare the current weather in Oslo and Lisbon in Fahrenheit.",
    "Should I take an umbrella in Tokyo today?",
    "Get the temperature in Nairobi in Celsius.",
    "Is it warmer in Cairo or in Athens at the moment?",
]
LONG_QUESTIONS = [
    "Which recipe supports TP3 and how are its attention groups padded?",
    "What does --speculative-graph-budget control?",
    "How are Engram tables stored and read in disk mode?",
    "What is the default number of DSpark draft tokens and request capacity?",
    "Summarize the qualification statement for GLM-5.3 collective selection.",
]


def _long_document() -> str:
    """About 22K tokens of repository documentation, repeated content excluded."""
    text = (ROOT / "docs/model-preparation.md").read_text()
    return text[:88_000]


def prompts() -> list[dict]:
    document = _long_document()
    result = [{"kind": "code", "messages": [{"role": "user", "content": p}]} for p in CODE]
    result += [{"kind": "reasoning", "messages": [{"role": "user", "content": p}]} for p in REASONING]
    result += [{"kind": "tool", "messages": [{"role": "user", "content": p}], "tools": TOOLS} for p in TOOL_PROMPTS]
    result += [{"kind": "long", "messages": [{"role": "user", "content": f"{document}\n\nQuestion: {q}"}]}
               for q in LONG_QUESTIONS]
    return result


def _request(url: str, model: str, prompt: dict, max_tokens: int) -> dict:
    body = {"model": model, "messages": prompt["messages"], "temperature": 0, "max_tokens": max_tokens,
            "logprobs": True, "top_logprobs": 1, "stream": True, "stream_options": {"include_usage": True}}
    if "tools" in prompt:
        body["tools"] = prompt["tools"]
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, tokens, logprobs, text, tool_calls, usage = time.perf_counter(), None, [], [], [], [], None
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content")
                                      or delta.get("reasoning") or delta.get("tool_calls")):
                    first = time.perf_counter()
                text.append(delta.get("content") or "")
                tool_calls += delta.get("tool_calls") or []
                for entry in (choice.get("logprobs") or {}).get("content") or []:
                    tokens.append(entry["token"])
                    logprobs.append(entry["logprob"])
    end = time.perf_counter()
    completion = (usage or {}).get("completion_tokens", len(tokens))
    return {"kind": prompt["kind"], "tokens": tokens, "logprobs": logprobs, "text": "".join(text),
            "tool_calls": len(tool_calls), "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": completion, "ttft": None if first is None else first - start,
            "decode_tokens_per_second": None if first is None or end <= first else (completion - 1) / (end - first)}


def record(url: str, output: Path, model: str, max_tokens: int):
    cases = prompts()
    result = {"url": url, "serial": [_request(url, model, p, max_tokens) for p in cases]}
    with ThreadPoolExecutor(4) as pool:
        start = time.perf_counter()
        parallel = list(pool.map(lambda p: _request(url, model, p, max_tokens), cases[:4] * 2))
        elapsed = time.perf_counter() - start
    result["concurrent"] = {"requests": len(parallel), "seconds": elapsed,
                            "completion_tokens": sum(r["completion_tokens"] for r in parallel)}
    output.write_text(json.dumps(result, indent=1))


@dataclass(frozen=True)
class Comparison:
    prompt: int
    kind: str
    first_divergence: int | None
    max_logprob_delta_until_divergence: float


def compare(a: dict, b: dict) -> list[Comparison]:
    result = []
    for index, (x, y) in enumerate(zip(a["serial"], b["serial"], strict=True)):
        shared = min(len(x["tokens"]), len(y["tokens"]))
        divergence = next((i for i in range(shared) if x["tokens"][i] != y["tokens"][i]),
                          None if len(x["tokens"]) == len(y["tokens"]) else shared)
        stop = shared if divergence is None else divergence
        delta = max((abs(x["logprobs"][i] - y["logprobs"][i]) for i in range(stop)), default=0.0)
        result.append(Comparison(index, x["kind"], divergence, delta))
    return result


def _rates(run: dict) -> str:
    serial = run["serial"]
    decode = [r["decode_tokens_per_second"] for r in serial if r["decode_tokens_per_second"]]
    long = [r for r in serial if r["kind"] == "long" and r["ttft"]]
    prefill = sum(r["prompt_tokens"] or 0 for r in long) / sum(r["ttft"] for r in long) if long else 0
    concurrent = run["concurrent"]
    return (f"decode median {sorted(decode)[len(decode) // 2]:.1f} tok/s at concurrency 1, "
            f"{concurrent['completion_tokens'] / concurrent['seconds']:.1f} tok/s aggregate at concurrency 4, "
            f"long-prompt prefill {prefill:.0f} tok/s; tool calls parsed "
            f"{sum(r['tool_calls'] > 0 for r in serial if r['kind'] == 'tool')}/5")


FOLLOW_UPS = [
    "Which recipe supports TP3 and how are its attention groups padded?",
    "What does --speculative-graph-budget control? Answer briefly.",
    "How are Engram tables stored and read in disk mode? Answer briefly.",
    "What is the default number of DSpark draft tokens? Answer in one sentence.",
]


def conversation(nonce: str) -> tuple[list[dict], list[str]]:
    """An agent-shaped conversation: system prompt and tools, a long first user message, short follow-ups."""
    system = {"role": "system", "content": f"Session {nonce}. You are a concise assistant for the Flare repository."}
    first = {"role": "user", "content": f"{_long_document()}\n\nRead the document above; I will ask questions."}
    return [system, first], FOLLOW_UPS


def multiturn(url: str, output: Path, model: str, max_tokens: int):
    """Send each turn with the full history and record time to first token and cached prompt tokens."""
    import uuid

    messages, questions = conversation(uuid.uuid4().hex)
    turns = []
    for turn, question in enumerate([None, *questions]):
        if question is not None:
            messages.append({"role": "user", "content": question})
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "tools": TOOLS}
        request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start, first, text, usage = time.perf_counter(), None, [], None
        with urllib.request.urlopen(request, timeout=1800) as response:
            for line in response:
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                event = json.loads(line[5:])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                        first = time.perf_counter()
                    text.append(delta.get("content") or "")
        usage = usage or {}
        turns.append({"turn": turn, "prompt_tokens": usage.get("prompt_tokens"),
                      "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      "ttft": None if first is None else first - start})
        # Harnesses resend the visible reply, not the reasoning.
        messages.append({"role": "assistant", "content": "".join(text)})
    output.write_text(json.dumps(turns, indent=1))
    for t in turns:
        print(f"turn {t['turn']}: prompt {t['prompt_tokens']} cached {t['cached_tokens']} ttft {t['ttft']:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record")
    recording.add_argument("url")
    recording.add_argument("output", type=Path)
    recording.add_argument("--model", required=True)
    recording.add_argument("--max-tokens", type=int, default=512)
    turns = commands.add_parser("multiturn")
    turns.add_argument("url")
    turns.add_argument("output", type=Path)
    turns.add_argument("--model", required=True)
    turns.add_argument("--max-tokens", type=int, default=256)
    comparing = commands.add_parser("compare")
    comparing.add_argument("a", type=Path)
    comparing.add_argument("b", type=Path)
    args = parser.parse_args()
    if args.command == "record":
        record(args.url, args.output, args.model, args.max_tokens)
        return
    if args.command == "multiturn":
        multiturn(args.url, args.output, args.model, args.max_tokens)
        return
    a, b = (json.loads(path.read_text()) for path in (args.a, args.b))
    for item in compare(a, b):
        print(f"prompt {item.prompt:2d} {item.kind:9s} first divergence {item.first_divergence} "
              f"max |dlogprob| before it {item.max_logprob_delta_until_divergence:.3f}")
    print(f"{args.a.name}: {_rates(a)}")
    print(f"{args.b.name}: {_rates(b)}")


if __name__ == "__main__":
    main()
