"""Document-held-out split of Nemotron SEC-filing grounded QA for train + lm-eval.

Groups rows by ``metadata.file_path``. Eval keeps retrieval and numerical or ratio
rows with a short gold answer; prose types stay in train only. Every row from a
held-out document is removed from train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).resolve().parent
POSTTRAIN_DIR = DATASETS_DIR.parent
OUT_DIR = DATASETS_DIR / "out"
HUB_EVAL = POSTTRAIN_DIR / "hub" / "tasks" / "finance" / "data" / "finance_filings_eval.jsonl"
HOLDOUT_REPORT = OUT_DIR / "finance_filings.heldout.json"
TRAIN_JSONL = OUT_DIR / "finance_nemotron_document_grounded.messages.jsonl"

HF_PATH = "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1"
REVISION = "292812d664c918bcd2e9103a4b17ed6883ae8458"
MAX_TOTAL_CHARS = 4000
MAX_GOLD_CHARS = 120
MIN_EVAL_ROWS = 400
SPLIT_SEED = "finance-filings-v1"

EVAL_QUESTION_TYPES = frozenset({
    "Complex_Retrieval",
    "Simple_Retrieval_Quantitative",
    "Simple_Retrieval_Qualitative",
    "Numerical_Reasoning",
    "Ratio_Analysis",
})

_ANSWER_TAIL = re.compile(r"(?is)\bAnswer:\s*(.*)$")


def parse_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    if not isinstance(meta, dict):
        raise ValueError("row metadata must be a mapping")
    return meta


def parse_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    messages = row.get("messages") or []
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or not messages:
        raise ValueError("row messages must be a nonempty list")
    out: list[dict[str, str]] = []
    for turn in messages:
        if not isinstance(turn, Mapping):
            raise ValueError("message turn must be a mapping")
        role = str(turn.get("role") or "")
        content = (turn.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        out.append({"role": role, "content": content})
    if len(out) < 2 or out[-1]["role"] != "assistant":
        raise ValueError("messages need a user turn and a final assistant turn")
    return out


def document_id(meta: Mapping[str, Any], user_text: str) -> str:
    path = meta.get("file_path")
    if isinstance(path, str) and path.strip():
        return path.strip()
    excerpt = user_text.partition("\n\nQuestion")[0]
    return "excerpt:" + hashlib.sha256(excerpt.encode()).hexdigest()[:32]


def extract_gold(assistant: str) -> str:
    match = _ANSWER_TAIL.search(assistant)
    return (match.group(1) if match else assistant).strip()


def total_chars(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(len(turn["content"]) for turn in messages)


def is_eval_candidate(meta: Mapping[str, Any], messages: Sequence[Mapping[str, str]], gold: str) -> bool:
    if meta.get("question_type") not in EVAL_QUESTION_TYPES:
        return False
    if total_chars(messages) > MAX_TOTAL_CHARS:
        return False
    if not gold or len(gold) > MAX_GOLD_CHARS:
        return False
    return True


def iter_source_rows(
    *,
    path: Path | None = None,
    hf_path: str = HF_PATH,
    revision: str = REVISION,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield raw Hub or local JSONL rows. ``path`` skips the Hub download."""
    if path is not None:
        with path.open(encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                if limit is not None and i >= limit:
                    return
                yield json.loads(line)
        return
    from datasets import Features, Json, load_dataset  # noqa: PLC0415

    rows = load_dataset(
        hf_path,
        split="train",
        streaming=True,
        revision=revision,
        features=Features({"metadata": Json(), "messages": Json()}),
    )
    for i, row in enumerate(rows):
        if limit is not None and i >= limit:
            return
        yield dict(row)


def normalize_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return train/eval fields, or None when the row cannot be converted."""
    try:
        meta = parse_metadata(row)
        messages = parse_messages(row)
    except (TypeError, ValueError, json.JSONDecodeError, KeyError):
        return None
    user = next(turn["content"] for turn in messages if turn["role"] == "user")
    gold = extract_gold(messages[-1]["content"])
    doc_id = document_id(meta, user)
    return {
        "doc_id": doc_id,
        "question_type": meta.get("question_type"),
        "company_name": meta.get("company_name"),
        "year": meta.get("year"),
        "file_type": meta.get("file_type"),
        "uuid": meta.get("uuid"),
        "messages": messages,
        "gold": gold,
        "eval_candidate": is_eval_candidate(meta, messages, gold),
        "within_length": total_chars(messages) <= MAX_TOTAL_CHARS,
    }


def choose_heldout_documents(
    by_doc: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    min_eval_rows: int = MIN_EVAL_ROWS,
    seed: str = SPLIT_SEED,
) -> list[str]:
    """Pick documents whose eval-candidate rows reach ``min_eval_rows``, in a frozen order."""
    scored: list[tuple[str, int, str]] = []
    for doc_id, rows in by_doc.items():
        n_eval = sum(1 for row in rows if row["eval_candidate"])
        if n_eval:
            scored.append((doc_id, n_eval, hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()))
    scored.sort(key=lambda item: (item[2], item[0]))
    heldout: list[str] = []
    total = 0
    for doc_id, n_eval, _ in scored:
        heldout.append(doc_id)
        total += n_eval
        if total >= min_eval_rows:
            break
    if total < min_eval_rows:
        raise ValueError(
            f"only {total} length-qualified retrieval/numerical eval rows across "
            f"{len(scored)} documents; need at least {min_eval_rows}"
        )
    return heldout


def split_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    min_eval_rows: int = MIN_EVAL_ROWS,
    seed: str = SPLIT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (train_messages_rows, eval_task_rows, report)."""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = 0
    for raw in rows:
        normalized = normalize_row(raw)
        if normalized is None:
            skipped += 1
            continue
        by_doc[normalized["doc_id"]].append(normalized)

    heldout_ids = choose_heldout_documents(by_doc, min_eval_rows=min_eval_rows, seed=seed)
    heldout = set(heldout_ids)
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for doc_id, group in by_doc.items():
        if doc_id in heldout:
            for row in group:
                if not row["eval_candidate"]:
                    continue
                eval_rows.append({
                    "id": row.get("uuid") or hashlib.sha256(
                        f"{doc_id}:{row['gold']}:{row['messages'][0]['content'][:80]}".encode()
                    ).hexdigest()[:16],
                    "doc_id": doc_id,
                    "question_type": row["question_type"],
                    "company_name": row["company_name"],
                    "year": row["year"],
                    "file_type": row["file_type"],
                    "messages": [
                        turn for turn in row["messages"] if turn["role"] in ("system", "user")
                    ] + [{"role": "assistant", "content": row["gold"]}],
                    "answer": row["gold"],
                    "train_policy": "never",
                })
            continue
        for row in group:
            if not row["within_length"]:
                continue
            train_rows.append({"messages": row["messages"]})

    report = {
        "schema": "finance-filings-holdout/v1",
        "hf_path": HF_PATH,
        "revision": REVISION,
        "seed": seed,
        "max_total_chars": MAX_TOTAL_CHARS,
        "max_gold_chars": MAX_GOLD_CHARS,
        "eval_question_types": sorted(EVAL_QUESTION_TYPES),
        "heldout_documents": heldout_ids,
        "n_documents_total": len(by_doc),
        "n_heldout_documents": len(heldout_ids),
        "n_train_rows": len(train_rows),
        "n_eval_rows": len(eval_rows),
        "n_skipped": skipped,
    }
    return train_rows, eval_rows, report


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(
    *,
    source_path: Path | None = None,
    train_path: Path = TRAIN_JSONL,
    eval_path: Path = HUB_EVAL,
    report_path: Path = HOLDOUT_REPORT,
    min_eval_rows: int = MIN_EVAL_ROWS,
    limit: int | None = None,
) -> dict[str, Any]:
    rows = iter_source_rows(path=source_path, limit=limit)
    train_rows, eval_rows, report = split_rows(rows, min_eval_rows=min_eval_rows)
    write_jsonl(train_path, train_rows)
    write_jsonl(eval_path, eval_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report["train_path"] = str(train_path)
    report["eval_path"] = str(eval_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None, help="local JSONL instead of Hub")
    parser.add_argument("--limit", type=int, default=None, help="cap source rows (debug)")
    parser.add_argument("--min-eval-rows", type=int, default=MIN_EVAL_ROWS)
    parser.add_argument("--train-out", type=Path, default=TRAIN_JSONL)
    parser.add_argument("--eval-out", type=Path, default=HUB_EVAL)
    parser.add_argument("--report-out", type=Path, default=HOLDOUT_REPORT)
    args = parser.parse_args(argv)
    report = build(
        source_path=args.source,
        train_path=args.train_out,
        eval_path=args.eval_out,
        report_path=args.report_out,
        min_eval_rows=args.min_eval_rows,
        limit=args.limit,
    )
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
