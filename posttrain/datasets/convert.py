#!/usr/bin/env python3
"""Convert alpaca / MetaMath / GSM8K-train style Hub rows into Halo messages JSONL.

Output lands under gitignored datasets/out/. Do NOT flip catalog halo_ready until
validate.py PASSes on the converted file.

    
    uv sync --group local
    uv run --group local python datasets/convert.py --entry instruct_alpaca -n 200
    uv run --group local python datasets/convert.py --entry math_metamath -n 200
    uv run --group local python datasets/convert.py --entry math_gsm8k_train -n 200
    uv run --group local python datasets/validate.py --entry instruct_alpaca --fixtures-only

Agent traces (train.format: claude_code_events) — one Hub session file per row, -n = files:
    uv run --group local python datasets/convert.py --entry agent_mimo_cc_traces -n 0
    uv run --group local python datasets/convert.py --entry agent_security_audits -n 300 \
        --max-tool-result-chars 1500 --max-total-chars 24000
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required", file=sys.stderr)
    raise SystemExit(2) from None

DATASETS_DIR = Path(__file__).resolve().parent
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

import agent_traces  # noqa: E402
import contamination  # noqa: E402

CATALOG_PATH = DATASETS_DIR / "catalog.yaml"
OUT_DIR = DATASETS_DIR / "out"


def load_catalog() -> dict:
    return yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))


def entry_by_id(catalog: dict, entry_id: str) -> dict:
    hit = next((e for e in catalog.get("entries") or [] if e.get("id") == entry_id), None)
    if hit is None:
        raise KeyError(entry_id)
    return hit


def alpaca_to_messages(row: dict) -> dict[str, Any]:
    instruction = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if inp:
        user = f"{instruction}\n\n{inp}" if instruction else inp
    else:
        user = instruction
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": output},
        ]
    }


def metamath_to_messages(row: dict) -> dict[str, Any]:
    query = (row.get("query") or row.get("question") or "").strip()
    response = (row.get("response") or row.get("answer") or "").strip()
    return {
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": response},
        ]
    }


def gsm8k_to_messages(row: dict) -> dict[str, Any]:
    question = (row.get("question") or "").strip()
    answer = (row.get("answer") or "").strip()
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def _medicine_tasks():
    path = DATASETS_DIR.parent / "hub" / "tasks" / "medicine" / "utils.py"
    spec = importlib.util.spec_from_file_location("medicine_task_utils", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_MEDICINE = None


def medicine_tasks():
    global _MEDICINE
    if _MEDICINE is None:
        _MEDICINE = _medicine_tasks()
    return _MEDICINE


def _mcq_messages(builder, row: dict) -> dict[str, Any]:
    messages = builder(row)
    if not messages:
        return {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]}
    return {"messages": messages}


def med_medmcqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().medmcqa_messages, row)


def med_medqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().medqa_messages, row)


def med_frenchmedmcqa_to_messages(row: dict) -> dict[str, Any]:
    return _mcq_messages(medicine_tasks().french_messages, row)


CONVERTERS: dict[str, Callable[[dict], dict[str, Any]]] = {
    "instruct_alpaca": alpaca_to_messages,
    "code_python_alpaca": alpaca_to_messages,
    "math_metamath": metamath_to_messages,
    "math_gsm8k_train": gsm8k_to_messages,
    "med_medmcqa": med_medmcqa_to_messages,
    "med_medqa": med_medqa_to_messages,
    "med_frenchmedmcqa": med_frenchmedmcqa_to_messages,
}


ROLE_ALIASES = {"human": "user", "gpt": "assistant"}


def converter_from_spec(spec: dict) -> Callable[[dict], dict[str, Any]]:
    """Build a converter from a catalog ``train.convert`` block.

    ``kind: columns`` maps a ``user`` and an ``assistant`` column (``system`` optional).
    ``kind: messages`` reads a list of turns from ``column``; ``role_key`` / ``content_key``
    name the turn fields and ``system_column`` prepends a row-level system prompt.
    ``max_total_chars`` (either kind) drops a longer row whole instead of truncating it.
    Raises ValueError on an unknown kind; a row missing a mapped column raises KeyError.
    """
    kind = spec.get("kind")
    if kind == "columns":

        def turns(row: dict) -> list[tuple[str, str]]:
            system = [("system", row[spec["system"]])] if spec.get("system") else []
            return system + [("user", row[spec["user"]]), ("assistant", row[spec["assistant"]])]

    elif kind == "messages":

        def turns(row: dict) -> list[tuple[str, str]]:
            role_key = spec.get("role_key", "role")
            content_key = spec.get("content_key", "content")
            system = [("system", row[spec["system_column"]])] if spec.get("system_column") else []
            return system + [(t[role_key], t[content_key]) for t in row[spec.get("column", "messages")]]

    else:
        raise ValueError(f"unknown convert.kind {kind!r}; use 'columns' or 'messages'")

    limit = spec.get("max_total_chars")

    def convert(row: dict) -> dict[str, Any]:
        messages = []
        for role, content in turns(row):
            role = ROLE_ALIASES.get(role, role)
            content = (content or "").strip()
            if role == "system" and not content:
                continue
            if role not in ("system", "user", "assistant") or not content:
                return {"messages": []}
            messages.append({"role": role, "content": content})
        too_long = limit and sum(len(m["content"]) for m in messages) > limit
        if too_long or not messages or messages[-1]["role"] != "assistant":
            return {"messages": []}
        return {"messages": messages}

    return convert


def detect_converter(entry: dict) -> Callable[[dict], dict[str, Any]]:
    eid = entry.get("id")
    spec = (entry.get("train") or {}).get("convert")
    if spec:
        return converter_from_spec(spec)
    if eid in CONVERTERS:
        return CONVERTERS[eid]
    fmt = (entry.get("train") or {}).get("format")
    if fmt == "alpaca":
        return alpaca_to_messages
    if eid and "gsm8k" in eid:
        return gsm8k_to_messages
    if eid and "metamath" in eid:
        return metamath_to_messages
    raise ValueError(f"no converter for entry {eid!r} (format={fmt!r})")


def stream_rows(
    hf_path: str, *, split: str, subset: str | None, n: int | None, revision: str | None = None
) -> list[dict]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"path": hf_path, "split": split, "streaming": True}
    if revision:
        kwargs["revision"] = revision
    if subset:
        kwargs["name"] = subset
    ds = load_dataset(**kwargs)
    out: list[dict] = []
    for i, row in enumerate(ds):
        if n is not None and i >= n:
            break
        out.append(dict(row))
    return out


def benchmark_index(sources: list[dict]) -> contamination.BenchmarkIndex:
    """Index every item of each ``convert.exclude_overlap`` source; a load failure raises."""
    index = contamination.BenchmarkIndex()
    for src in sources:
        rows = stream_rows(src["hf_path"], split=src.get("split") or "test", subset=src.get("subset"), n=None)
        for i, row in enumerate(rows):
            index.add(src["hf_path"], i, contamination.item_text(row))
    return index


def convert_agent_traces(
    entry: dict,
    *,
    n: int | None,
    out_dir: Path,
    opts: "agent_traces.RenderOptions",
    heldout_frac: float,
) -> Path:
    """One Hub session file → one messages row; held-out files go to a separate JSONL."""
    train = entry["train"]
    entry_id = entry["id"]
    repo = train["hf_path"]
    patterns = list(train.get("files") or ["**/*.jsonl"])
    files, sha = agent_traces.resolve_hub_files(
        repo, patterns=patterns, n=n, revision=train.get("revision")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{entry_id}.messages.jsonl"
    heldout_path = out_dir / f"{entry_id}.heldout.messages.jsonl"
    index_path = out_dir / f"{entry_id}.index.jsonl"
    counts = {"train": 0, "heldout": 0, "skipped_empty": 0, "skipped_too_long": 0, "skipped_error": 0}
    totals = {"tool_calls": 0, "tool_errors": 0, "truncated_results": 0}
    teachers: set[str] = set()
    with (
        out_path.open("w", encoding="utf-8") as f_train,
        heldout_path.open("w", encoding="utf-8") as f_held,
        index_path.open("w", encoding="utf-8") as f_idx,
    ):
        for fname in files:
            try:
                events = agent_traces.read_events(agent_traces.download_file(repo, fname, revision=sha))
                messages, stats = agent_traces.events_to_messages(events, opts)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {fname}: {exc}", file=sys.stderr)
                counts["skipped_error"] += 1
                continue
            if not messages:
                too_long = opts.max_total_chars and stats.total_chars > opts.max_total_chars
                counts["skipped_too_long" if too_long else "skipped_empty"] += 1
                continue
            split = "heldout" if agent_traces.heldout_bucket(fname, heldout_frac) else "train"
            (f_held if split == "heldout" else f_train).write(
                json.dumps({"messages": messages}, ensure_ascii=False) + "\n"
            )
            # Line-aligned side index (kept out of the training JSONL so mixes keep one column).
            f_idx.write(
                json.dumps(
                    {
                        "split": split,
                        "source_file": fname,
                        "category": str(Path(fname).parent),
                        "teacher_models": sorted(stats.teacher_models),
                        "n_turns": len(messages),
                        "n_tool_calls": stats.n_tool_calls,
                        "n_tool_errors": stats.n_tool_errors,
                        "tools": stats.tool_names,
                        "chars": stats.total_chars,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            counts[split] += 1
            totals["tool_calls"] += stats.n_tool_calls
            totals["tool_errors"] += stats.n_tool_errors
            totals["truncated_results"] += stats.n_truncated_results
            teachers |= stats.teacher_models
    meta = {
        "entry_id": entry_id,
        "hf_path": repo,
        "revision": sha,
        "file_patterns": patterns,
        "n_files_requested": n,
        "n_files_listed": len(files),
        "counts": counts,
        "totals": totals,
        "teacher_models": sorted(teachers),
        "render": {
            "keep_thinking": opts.keep_thinking,
            "max_tool_result_chars": opts.max_tool_result_chars,
            "max_total_chars": opts.max_total_chars,
            "heldout_frac": heldout_frac,
        },
        "output": str(out_path),
        "heldout_output": str(heldout_path),
        "index_output": str(index_path),
        "halo_ready_note": (
            "Train JSONL only. Never mix the heldout JSONL into dataset:. Flip halo_ready "
            "only after validate.py --entry PASSes (token_length needs --config)."
        ),
    }
    meta_path = out_dir / f"{entry_id}.messages.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return out_path


def convert_entry(
    entry_id: str,
    *,
    n: int | None,
    out_dir: Path,
    opts: "agent_traces.RenderOptions | None" = None,
    heldout_frac: float = 0.05,
) -> Path:
    catalog = load_catalog()
    entry = entry_by_id(catalog, entry_id)
    train = entry.get("train") or {}
    if not train.get("hf_path"):
        raise ValueError(f"{entry_id} has no train.hf_path")
    if train.get("format") == agent_traces.FORMAT:
        return convert_agent_traces(
            entry,
            n=n,
            out_dir=out_dir,
            opts=opts or agent_traces.RenderOptions(),
            heldout_frac=heldout_frac,
        )
    if entry.get("halo_ready"):
        print(
            f"note: {entry_id} is already halo_ready; conversion is still useful for local mixes",
            file=sys.stderr,
        )
    converter = detect_converter(entry)
    rows = stream_rows(
        train["hf_path"],
        split=train.get("split") or "train",
        subset=train.get("subset"),
        n=n,
        revision=train.get("revision"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{entry_id}.messages.jsonl"
    exclude = (train.get("convert") or {}).get("exclude_overlap") or []
    index = benchmark_index(exclude)
    written = 0
    skipped = 0
    overlapping = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            try:
                msg = converter(row)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            messages = msg.get("messages") or []
            if (
                len(messages) < 2
                or not messages[0].get("content")
                or not messages[-1].get("content")
            ):
                skipped += 1
                continue
            if exclude and index.match(contamination.row_text(msg)):
                overlapping += 1
                continue
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")
            written += 1
    meta = {
        "entry_id": entry_id,
        "hf_path": train["hf_path"],
        "split": train.get("split") or "train",
        "subset": train.get("subset"),
        "revision": train.get("revision"),
        "n_requested": n,
        "n_written": written,
        "n_skipped": skipped,
        "n_dropped_overlap": overlapping,
        "output": str(out_path),
        "halo_ready_note": (
            "Set catalog halo_ready: true only after "
            f"`validate.py` PASSes on this file (absolute path or Hub push)."
        ),
    }
    meta_path = out_dir / f"{entry_id}.messages.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, sort_keys=True))
    print(
        "\nNext: point a Halo YAML dataset: at an absolute path or Hub push of this JSONL, "
        "then run validate.py. Only then flip halo_ready in catalog.yaml.",
        file=sys.stderr,
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True, help="catalog entry id to convert")
    p.add_argument("-n", type=int, default=200, help="max rows (default 200; 0 = all streamed)")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    agent = p.add_argument_group("agent traces (train.format: claude_code_events)")
    agent.add_argument("--drop-thinking", action="store_true", help="omit <think> blocks")
    agent.add_argument(
        "--max-tool-result-chars", type=int, default=2000,
        help="truncate each tool result to this many chars, head+tail (0 = keep all)",
    )
    agent.add_argument(
        "--max-total-chars", type=int, default=0,
        help="skip sessions longer than this after rendering (0 = no limit)",
    )
    agent.add_argument(
        "--heldout-frac", type=float, default=0.05,
        help="fraction of session files hashed into the held-out JSONL (default 0.05)",
    )
    args = p.parse_args(argv)
    n = None if args.n == 0 else args.n
    opts = agent_traces.RenderOptions(
        keep_thinking=not args.drop_thinking,
        max_tool_result_chars=args.max_tool_result_chars,
        max_total_chars=args.max_total_chars,
    )
    try:
        convert_entry(args.entry, n=n, out_dir=args.out_dir, opts=opts, heldout_frac=args.heldout_frac)
    except KeyError as exc:
        print(f"unknown entry: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"convert failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    import os

    code = main()
    # datasets/pyarrow can abort during interpreter finalization after a clean write.
    os._exit(code)
