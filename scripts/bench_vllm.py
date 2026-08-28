"""Benchmark an OpenAI-compatible vLLM completion endpoint.

The input adapter accepts simple records (``prompt``), ShareGPT
conversations, and LongBench records (``input``).  No third-party packages
are required.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List
from urllib import request


def _sharegpt_prompt(record: Dict[str, Any]) -> str:
    turns = record.get("conversations", [])
    parts = []
    for turn in turns:
        # Do not send reference assistant answers back to the model.
        if turn.get("from", turn.get("role", "")).lower() in ("gpt", "assistant"):
            continue
        value = turn.get("value", "")
        if value:
            parts.append(value.strip())
    return "\n".join(parts)


def record_prompt(record: Dict[str, Any], fmt: str) -> str:
    if fmt == "sharegpt":
        return _sharegpt_prompt(record)
    if fmt == "longbench":
        value = record.get("input", record.get("prompt", ""))
        return str(value)
    value = record.get("prompt", record.get("input", ""))
    return str(value)


def load_records(path: Path, fmt: str = "auto") -> List[Dict[str, Any]]:
    """Load JSON or JSONL and normalize format selection."""
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        records = value if isinstance(value, list) else [value]
    if fmt == "auto":
        if records and "conversations" in records[0]:
            fmt = "sharegpt"
        elif records and "input" in records[0]:
            fmt = "longbench"
        else:
            fmt = "simple"
    for record in records:
        record["_prompt"] = record_prompt(record, fmt)
    return records


def complete(endpoint: str, model: str, prompt: str, max_tokens: int,
             temperature: float, timeout: float) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/completions"
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": temperature}
    data = json.dumps(payload).encode("utf-8")
    start = time.perf_counter()
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    result["_latency_seconds"] = time.perf_counter() - start
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="JSON or JSONL dataset")
    parser.add_argument("--format", choices=("auto", "simple", "sharegpt", "longbench"),
                        default="auto")
    parser.add_argument("--endpoint", default="http://localhost:8001/v1",
                        help="OpenAI-compatible API base URL")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--limit", type=int, help="benchmark only the first N records")
    parser.add_argument("--output", type=Path, help="write results as JSON")
    args = parser.parse_args()
    records = load_records(args.dataset, args.format)
    if args.limit is not None:
        records = records[:args.limit]
    results = []
    for index, record in enumerate(records):
        result = complete(args.endpoint, args.model, record["_prompt"],
                          args.max_tokens, args.temperature, args.timeout)
        results.append({"id": record.get("id", index), "prompt": record["_prompt"],
                        "response": result})
        print("%s %.3fs" % (record.get("id", index), result["_latency_seconds"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=True),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
