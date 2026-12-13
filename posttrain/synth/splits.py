"""Train and eval splits of synth domains: classify each kept row, score it for training and for
evaluation, and publish both to one Hub repo (``<owner>/halo-synth-domains``) whose default config
holds training rows only, or append each domain's split to its own ``halo-synth-<family>`` subset.
Eval rows carry ``train_policy: never`` and a checksummed manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from posttrain.hub.cyber_suite import check_training
from posttrain.providers.client import ChatClient
from posttrain.providers.endpoints import resolve_endpoint
from posttrain.synth.config import load_config
from posttrain.synth.export import read_jsonl, write_jsonl
from posttrain.synth.isolation import Isolation, source_group
from posttrain.synth.meta import domain_spec
from posttrain.synth.publish import (
    build_license_notice,
    default_hub_downloader,
    publish_domain,
    pull_hub_jsonl,
    repo_exists,
    resolve_card_license,
    resolve_hub_layout,
    resolve_license_name,
    size_category,
)

LABELS = ("cyber", "code", "finance", "audit", "admin", "insurance", "other")
# Synth output domain → the label its rows were generated for.
DOMAIN_LABELS = {
    "cyber": "cyber", "cyber_advisory": "cyber", "cyber_cve": "cyber", "cyber_attack": "cyber",
    "cyber_controls": "cyber", "code": "code", "finance": "finance", "audit": "audit",
    "general_worker": "admin", "insurance": "insurance",
}
# Answer types a program can compare against the gold.
CHECKABLE = frozenset({"numeric", "short_text", "mcq", "python_literal", "span"})
MIN_CONFIDENCE = 0.6
CLASSIFY_ATTEMPTS = 3
RELABEL_CONFIDENCE = 0.8
TEMPLATE_SHARE = 0.8
MANIFEST = "manifest.json"
SCORES = "scores.jsonl"
CLASSIFY_PROMPT = """Classify one training prompt. Domains:
- cyber: vulnerabilities, CVEs, CVSS, attacks, security controls, incident response
- code: reading, writing or tracing program code
- finance: corporate finance, investments, valuation, time value of money, markets
- audit: accounting entries, financial statements, auditing, internal controls, assurance
- admin: office or back-office work done with tools (mail, calendar, chat, scheduling, approvals)
- insurance: insurance contracts, policies, claims, coverage, deductibles
- other: none of the above
Reply with JSON only: {"domain": <one label>, "confidence": <0..1>, "self_contained": <true if the prompt
holds everything needed to answer it>, "reason": <one short sentence>}

PROMPT:
"""


class Completer(Protocol):
    def complete(self, prompt: str | list[dict], **kwargs: Any) -> str: ...


def _prompt_messages(train_row: Mapping[str, Any]) -> list[dict]:
    """The turns before the final assistant answer: what a model is shown at eval time."""
    messages = list(train_row["messages"])
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError(f"row {train_row.get('id')!r} does not end with an assistant turn")
    return messages[:-1]


def _prompt_text(train_row: Mapping[str, Any]) -> str:
    return "\n\n".join(m["content"] for m in _prompt_messages(train_row))


def _parse_verdict(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    try:
        verdict = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    return verdict if isinstance(verdict, dict) and verdict.get("domain") in LABELS else None


def classify_row(client: Completer, prompt: str) -> dict[str, Any]:
    """The classifier's verdict on one prompt. A reply that is not a JSON verdict over ``LABELS`` is
    asked again; raises ValueError after ``CLASSIFY_ATTEMPTS`` such replies."""
    for _ in range(CLASSIFY_ATTEMPTS):
        text = client.complete(CLASSIFY_PROMPT + prompt[:6000], temperature=0.0, max_tokens=1024,
                               response_format={"type": "json_object"}, reasoning_effort="low")
        verdict = _parse_verdict(text)
        if verdict is not None:
            return verdict
    raise ValueError(f"classifier gave no JSON verdict with a known domain in {CLASSIFY_ATTEMPTS} tries; last reply: {text[:200]!r}")


def _judge_ok(side: Mapping[str, Any]) -> bool | None:
    """The row's last judge decision, or None when no judge ran on it."""
    for step in reversed((side.get("controller") or {}).get("steps") or []):
        if str(step.get("step", "")).startswith("judge"):
            return bool(step.get("ok"))
    return None


def _gold(side: Mapping[str, Any]) -> str:
    return str(side.get("gold") or side.get("support_span") or "").strip()


def score_row(side: Mapping[str, Any], verdict: Mapping[str, Any]) -> dict[str, Any]:
    """Domain label and train and eval eligibility of one kept row. The classifier's domain replaces
    the generated-for one when it is confident (``RELABEL_CONFIDENCE``) and not ``other``. Training
    needs a passed generation check, a confident known domain and no judge rejection; eval also needs
    a program-comparable gold and a prompt that stands alone."""
    generated_for = DOMAIN_LABELS.get(side["domain"])
    if generated_for is None:
        raise ValueError(f"synth domain {side['domain']!r} has no label in DOMAIN_LABELS")
    confidence = float(verdict.get("confidence") or 0)
    known = verdict["domain"] != "other"
    relabel = known and verdict["domain"] != generated_for and confidence >= RELABEL_CONFIDENCE
    label = verdict["domain"] if relabel else generated_for
    on_domain = known and verdict["domain"] == label and confidence >= MIN_CONFIDENCE
    verified = bool(side.get("kept")) and bool((side.get("check") or {}).get("ok"))
    checkable = side.get("answer_type") in CHECKABLE and bool(_gold(side))
    judge_ok = _judge_ok(side)
    train_ok = verified and on_domain and judge_ok is not False
    return {
        "label": label, "generated_for": generated_for, "relabeled": relabel, "verified": verified,
        "on_domain": on_domain, "checkable": checkable, "judge_ok": judge_ok, "train_ok": train_ok,
        "eval_ok": train_ok and checkable and bool(verdict.get("self_contained")),
    }


def _row_group(side: Mapping[str, Any]) -> str:
    keys = {k: side[k] for k in ("scenario_id", "source_group_id", "cve_id", "doc_id") if side.get(k)}
    url = (side.get("source") or {}).get("url")
    return source_group({"question": side["question"], **keys, **({"url": url} if url else {})})


def _bucket(group: str) -> float:
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _strip_template_lines(texts: Sequence[str]) -> list[str]:
    """Each text without its domain's template lines (present in at least ``TEMPLATE_SHARE`` of three
    or more texts), so fixed instructions do not read as near-duplicates while copied content does."""
    if len(texts) < 3:
        return list(texts)
    counts = Counter(line.strip() for text in texts for line in {ln.strip() for ln in text.splitlines()} if line)
    floor = TEMPLATE_SHARE * len(texts)
    return ["\n".join(line for line in text.splitlines() if counts[line.strip()] < floor) for text in texts]


def load_kept_rows(out_root: Path, domains: Sequence[str]) -> list[tuple[dict, dict]]:
    """``(train_row, sidecar_row)`` pairs of every kept row of ``domains``. Raises when a domain has
    no export or a training row has no kept sidecar record."""
    pairs = []
    for domain in domains:
        train_path, side_path = out_root / domain / "train.jsonl", out_root / domain / "sidecar.jsonl"
        if not train_path.is_file() or not side_path.is_file():
            raise FileNotFoundError(f"{domain}: run synth generate first; no train.jsonl and sidecar.jsonl under {out_root}")
        kept = {row["id"]: row for row in read_jsonl(side_path) if row.get("kept")}
        for train_row in read_jsonl(train_path):
            if train_row["id"] not in kept:
                raise ValueError(f"{domain}: training row {train_row['id']} has no kept sidecar record")
            pairs.append((train_row, kept[train_row["id"]]))
    return pairs


def assign_roles(
    pairs: Sequence[tuple[dict, dict]], verdicts: Sequence[Mapping[str, Any]], eval_fraction: float
) -> list[dict[str, Any]]:
    """One score record per row with ``role`` train, eval or drop. Eval is drawn per source group, so
    a group never sits on both sides, and a training row that overlaps an eval prompt is dropped."""
    records = []
    for (train_row, side), verdict in zip(pairs, verdicts, strict=True):
        scores = score_row(side, verdict)
        group = _row_group(side)
        if scores["eval_ok"] and _bucket(group) < eval_fraction:
            role = "eval"
        else:
            role = "train" if scores["train_ok"] else "drop"
        records.append({"id": train_row["id"], "domain": side["domain"], "topic": str(side.get("topic") or ""),
                        "source_group": group, "classifier": dict(verdict), **scores, "role": role,
                        "drop_reason": "" if role != "drop" else "not_train_ok"})
    by_domain = defaultdict(list)
    for i, (_, side) in enumerate(pairs):
        by_domain[side["domain"]].append(i)
    core = [""] * len(pairs)
    for indexes in by_domain.values():
        for i, text in zip(indexes, _strip_template_lines([_prompt_text(pairs[i][0]) for i in indexes]), strict=True):
            core[i] = text
    held = [i for i, r in enumerate(records) if r["role"] == "eval"]
    if held:
        isolation = Isolation([{"question": core[i]} for i in held])
        eval_groups = {records[i]["source_group"] for i in held}
        for i, record in enumerate(records):
            if record["role"] != "train":
                continue
            hit = isolation.check({"question": core[i]})
            if not hit["ok"] or record["source_group"] in eval_groups:
                record["role"], record["drop_reason"] = "drop", hit["detail"] or "source_group_overlap"
    return records


def build_split_files(
    pairs: Sequence[tuple[dict, dict]], records: Sequence[Mapping[str, Any]], *, classifier: str, eval_fraction: float
) -> dict[str, bytes]:
    """Repo files: ``train/<label>.jsonl``, ``eval/<label>.jsonl``, the score report and a manifest."""
    train, held = defaultdict(list), defaultdict(list)
    for (train_row, side), record in zip(pairs, records, strict=True):
        common = {"id": train_row["id"], "domain": record["label"], "synth_domain": side["domain"], "relabeled": record["relabeled"],
                  "topic": record["topic"], "language": str(side.get("language") or "en")}
        if record["role"] == "train":
            train[record["label"]].append({**common, "messages": train_row["messages"]})
        elif record["role"] == "eval":
            source = side.get("source") or {}
            held[record["label"]].append({
                **common, "messages": _prompt_messages(train_row), "gold": _gold(side),
                "answer_type": str(side["answer_type"]), "check_method": str((side.get("check") or {}).get("method") or ""),
                "source_group": record["source_group"], "source_url": str(source.get("url") or ""),
                "source_license": str(source.get("license") or ""), "train_policy": "never", "split": "test",
            })
    check_training(row for rows in train.values() for row in rows)

    def encode(rows: list[dict]) -> bytes:
        return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sorted(rows, key=lambda r: r["id"])).encode()

    files = {f"train/{label}.jsonl": encode(rows) for label, rows in sorted(train.items())}
    files.update({f"eval/{label}.jsonl": encode(rows) for label, rows in sorted(held.items())})
    files[SCORES] = encode([dict(r) for r in records])
    licenses = sorted({str((side.get("source") or {}).get("license")) for (_, side), r in zip(pairs, records, strict=True)
                       if r["role"] != "drop" and (side.get("source") or {}).get("license")})
    manifest = {
        "version": 1, "eval_train_policy": "never", "classifier": classifier, "eval_fraction": eval_fraction,
        "created_at": datetime.now(UTC).isoformat(), "licenses": licenses,
        "rows": {path: data.count(b"\n") for path, data in files.items()},
        "roles": {f"{label}:{role}": n for (label, role), n in sorted(Counter((r["label"], r["role"]) for r in records).items())},
        "sha256": {path: hashlib.sha256(data).hexdigest() for path, data in files.items()},
    }
    files[MANIFEST] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def splits_card(manifest: Mapping[str, Any], *, card_license: str, license_name: str | None) -> str:
    """Card whose ``default`` config is training rows only; ``eval`` and ``eval_<label>`` are test splits."""
    train = sorted(p for p in manifest["rows"] if p.startswith("train/"))
    held = sorted(p for p in manifest["rows"] if p.startswith("eval/"))
    if not train:
        raise ValueError("no training rows to publish")
    lines = ["configs:", "- config_name: default", "  data_files:", "  - split: train", "    path:"]
    lines += [f"    - {p}" for p in train]
    for path in train:
        lines += [f"- config_name: train_{Path(path).stem}", "  data_files:", "  - split: train", f"    path: {path}"]
    if held:
        lines += ["- config_name: eval", "  data_files:", "  - split: test", "    path:", *(f"    - {p}" for p in held)]
        for path in held:
            lines += [f"- config_name: eval_{Path(path).stem}", "  data_files:", "  - split: test", f"    path: {path}"]
    lines += ["- config_name: scores", "  data_files:", "  - split: train", f"    path: {SCORES}"]
    rows = manifest["rows"]
    labels = sorted({Path(p).stem for p in train + held})
    table = [f"| `{label}` | {rows.get(f'train/{label}.jsonl', 0)} | {rows.get(f'eval/{label}.jsonl', 0)} |" for label in labels]
    name_line = f'license_name: "{license_name}"\n' if license_name else ""
    return (
        "---\n"
        "pretty_name: Halo Synth Domains\n"
        f"license: {card_license}\n{name_line}"
        "task_categories:\n- text-generation\n"
        "language:\n- en\n- fr\n"
        "tags:\n- halo-competition\n- synthetic\n- sft\n- evaluation\n"
        f"size_categories:\n- {size_category(sum(rows[p] for p in train + held))}\n"
        + "\n".join(lines) + "\n---\n\n"
        "# Halo Synth Domains\n\n"
        "Synthetic data for the [White Circle Halo Competition](https://whitecircle.com/halo/competition) in six "
        "domains: cyber, code, finance, audit, admin and insurance. Each row passed its generator's own check "
        f"(program-computed gold, label match or tool-trace check) and a domain classifier (`{manifest['classifier']}`).\n\n"
        "- **`default`** (`train/*.jsonl`): SFT chat rows (`messages`). Config `train_<domain>` holds one domain.\n"
        "- **`eval`** (`eval/*.jsonl`, split `test`): prompt turns with a `gold` answer a program can compare "
        "(`answer_type`, `check_method`). **Never train on these rows** (`train_policy: never`). Each eval source "
        "group is absent from training, and training rows that exactly or nearly match an eval prompt were dropped.\n"
        "- **`scores`**: every kept row with its classifier verdict, train and eval eligibility and assigned role.\n\n"
        "## Rows\n\n| Domain | Train | Eval |\n| --- | ---: | ---: |\n" + "\n".join(table) + "\n\n"
        f"Source licences: {', '.join(f'`{x}`' for x in manifest['licenses']) or '(none)'}; each eval row records its own. "
        f"`{MANIFEST}` lists every file with its row count and SHA-256.\n\n"
        "## Load\n\n```python\nfrom datasets import load_dataset\n\n"
        'train = load_dataset("<org>/halo-synth-domains", split="train")\n'
        'held = load_dataset("<org>/halo-synth-domains", "eval", split="test")\n```\n'
    )


def write_local(files: Mapping[str, bytes], dest: Path) -> None:
    for path, data in files.items():
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def _read_local(src: Path) -> dict[str, bytes]:
    manifest = json.loads((src / MANIFEST).read_text(encoding="utf-8"))
    files = {MANIFEST: (src / MANIFEST).read_bytes()}
    for path, digest in manifest["sha256"].items():
        data = (src / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{path} changed after scoring; rerun `splits score`")
        files[path] = data
    return files


def publish_splits(api: Any, repo_id: str, files: Mapping[str, bytes], *, private: bool) -> str:
    """Create or update ``repo_id`` in one commit, deleting split files a previous publish left."""
    manifest = json.loads(files[MANIFEST])
    card_license = resolve_card_license(manifest["licenses"])
    upload = dict(files)
    upload["README.md"] = splits_card(
        manifest, card_license=card_license, license_name=resolve_license_name(manifest["licenses"], card_license)
    ).encode()
    if card_license == "other":
        upload["LICENSE"] = build_license_notice(manifest["licenses"]).encode()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    stale = [p for p in api.list_repo_files(repo_id, repo_type="dataset")
             if p.startswith(("train/", "eval/")) and p not in upload]
    operations = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=data) for p, data in sorted(upload.items())]
    operations += [CommitOperationDelete(path_in_repo=p) for p in stale]
    api.create_commit(repo_id=repo_id, repo_type="dataset", operations=operations,
                      commit_message=f"halo-synth-domains: {manifest['roles']}")
    return f"https://huggingface.co/datasets/{repo_id}"


def _held_identity(row: Mapping[str, Any], text: str) -> dict[str, Any]:
    url = row.get("source_url")
    return {"question": text, "source_group_id": row["source_group"], **({"url": url} if url else {})}


def _side_identity(side: Mapping[str, Any], text: str) -> dict[str, Any]:
    url = (side.get("source") or {}).get("url")
    return {"question": text, "source_group_id": _row_group(side), **({"url": url} if url else {})}


def _user_text(messages: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(str(m["content"]) for m in messages if m.get("role") == "user")


def isolate_from_published(
    train: Sequence[tuple[dict, dict]], held: Sequence[dict], *,
    published_sidecar: Sequence[Mapping[str, Any]], published_eval: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[dict, dict]], list[dict], Counter]:
    """The new training pairs and eval rows that keep eval apart from training across the published
    subset too: a new training row matching a published eval row is dropped, and so is a new eval row
    sharing a source or a near-duplicate prompt with a published or new training row. Also returns
    the drop counts by reason."""
    published_train = [side for side in published_sidecar if side.get("kept")]
    texts = [str(side.get("question") or "") for side in published_train]
    texts += [str(side.get("question") or "") for _, side in train]
    texts += [_user_text(row["messages"]) for row in published_eval]
    texts += [_user_text(row["messages"]) for row in held]
    core = iter(_strip_template_lines(texts))
    published_train_ids = [_side_identity(side, next(core)) for side in published_train]
    train_ids = [_side_identity(side, next(core)) for _, side in train]
    published_eval_ids = [_held_identity(row, next(core)) for row in published_eval]
    held_ids = [_held_identity(row, next(core)) for row in held]
    reasons: Counter = Counter()

    def keep(items: Sequence[Any], identities: Sequence[dict], holdouts: Sequence[dict], prefix: str) -> list[tuple]:
        """``(item, identity)`` pairs clear of ``holdouts``."""
        pairs = list(zip(items, identities, strict=True))
        if not holdouts:
            return pairs
        isolation, kept = Isolation(list(holdouts)), []
        for item, identity in pairs:
            hit = isolation.check(identity)
            if hit["ok"]:
                kept.append((item, identity))
            else:
                reasons[f"{prefix}_{hit['detail']}"] += 1
        return kept

    kept_train = keep(train, train_ids, published_eval_ids, "train")
    kept_held = keep(held, held_ids, published_train_ids + [identity for _, identity in kept_train], "eval")
    return [pair for pair, _ in kept_train], [row for row, _ in kept_held], reasons


def stage_domain(
    domain: str, out_root: Path, roles: Mapping[str, str], held: Sequence[dict], dest: Path, *,
    published_sidecar: Sequence[Mapping[str, Any]], published_eval: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Write ``dest/<domain>/`` train, sidecar and eval files for ``publish_domain``. The sidecar keeps
    the attempts of training rows and of seeds never kept, so no eval prompt or answer reaches an
    export. Raises when ``roles`` does not cover exactly the domain's kept rows under ``out_root``."""
    pairs = load_kept_rows(out_root, [domain])
    if {train_row["id"] for train_row, _ in pairs} != set(roles):
        raise ValueError(f"{domain}: scored ids differ from the kept rows under {out_root}; pass the --out-root that was scored")
    train = [(train_row, side) for train_row, side in pairs if roles[train_row["id"]] == "train"]
    train, held, reasons = isolate_from_published(
        train, held, published_sidecar=published_sidecar, published_eval=published_eval)
    train_ids = {train_row["id"] for train_row, _ in train}
    sidecar = [row for row in read_jsonl(out_root / domain / "sidecar.jsonl")
               if row["id"] in train_ids or (row["id"] not in roles and not row.get("kept"))]
    out = dest / domain
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", [train_row for train_row, _ in train])
    write_jsonl(out / "sidecar.jsonl", sidecar)
    write_jsonl(out / "eval.jsonl", held)
    return {"train": len(train), "eval": len(held), "dropped": dict(reasons), "dir": str(out)}


def publish_domain_splits(src: Path, out_root: Path, dest: Path, *, push: bool, api: Any) -> dict[str, Any]:
    """Stage every scored synth domain and, with ``push``, append its train and eval rows to the
    domain's own Hub repo or family subset. Raises when a scored file changed since ``splits score``."""
    files = _read_local(src)
    records = [json.loads(line) for line in files[SCORES].decode().splitlines()]
    held = defaultdict(list)
    for path, data in files.items():
        if path.startswith("eval/"):
            for line in data.decode().splitlines():
                row = json.loads(line)
                held[row["synth_domain"]].append(row)
    cfg = load_config()
    download = default_hub_downloader(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    report = {}
    for domain in sorted({r["domain"] for r in records}):
        roles = {r["id"]: r["role"] for r in records if r["domain"] == domain}
        layout = resolve_hub_layout(domain, repo=cfg.publish.repo, api=api)
        published = repo_exists(api, layout.repo_id)
        staged = stage_domain(
            domain, out_root, roles, held[domain], dest,
            published_sidecar=pull_hub_jsonl(layout.repo_id, layout.sidecar, download=download) if published else [],
            published_eval=pull_hub_jsonl(layout.repo_id, layout.eval, download=download) if published else [],
        )
        staged["target"] = f"{layout.repo_id}/{layout.subset or 'data'}"
        if push and staged["train"]:
            out = Path(staged["dir"])
            sidecar = read_jsonl(out / "sidecar.jsonl")
            teachers = sorted({str(t["name"]) for row in sidecar for t in (row.get("teachers") or {}).values()
                               if isinstance(t, Mapping) and t.get("name")})
            sources = sorted({str((row.get("source") or {}).get("hub") or "") for row in sidecar} - {""})
            staged["publish"] = publish_domain(
                domain=domain, mode=str(domain_spec(domain)["mode"]), train_path=out / "train.jsonl",
                sidecar_path=out / "sidecar.jsonl", settings=cfg.publish, teachers=teachers,
                source_note=", ".join(sources), n_kept=staged["train"], api=api, download=download,
                eval_path=out / "eval.jsonl" if staged["eval"] else None,
            )
        report[domain] = staged
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scorer = commands.add_parser("score", help="classify kept rows and write the split files locally")
    scorer.add_argument("--out-root", type=Path, required=True, help="synth generate --out-root")
    scorer.add_argument("--domains", default=",".join(sorted(DOMAIN_LABELS)),
                        help="comma list of synth domains under --out-root (missing ones are skipped)")
    scorer.add_argument("--eval-fraction", type=float, default=0.25)
    scorer.add_argument("--provider", default="openrouter")
    scorer.add_argument("--model", default="z-ai/glm-5.4", help="classifier; pick a family other than the writer's")
    scorer.add_argument("--dest", type=Path, required=True)
    pusher = commands.add_parser("publish", help="upload a scored split folder to the Hub")
    pusher.add_argument("--src", type=Path, required=True)
    pusher.add_argument("--repo", default="", help="defaults to <owner>/halo-synth-domains")
    pusher.add_argument("--public", action="store_true", help="make the dataset public (default private)")
    per_domain = commands.add_parser(
        "publish-domains", help="append each domain's train and eval rows to its own halo-synth-<family> subset")
    per_domain.add_argument("--src", type=Path, required=True, help="splits score --dest")
    per_domain.add_argument("--out-root", type=Path, required=True, help="the --out-root that was scored")
    per_domain.add_argument("--dest", type=Path, required=True, help="staging folder for the files pushed")
    per_domain.add_argument("--dry-run", action="store_true", help="stage and report without pushing")
    args = parser.parse_args(argv)

    if args.command == "score":
        if not 0.0 < args.eval_fraction < 1.0:
            parser.error("--eval-fraction must lie in (0, 1)")
        domains = [d for d in args.domains.split(",") if (args.out_root / d / "train.jsonl").is_file()]
        pairs = load_kept_rows(args.out_root, domains)
        client = ChatClient(resolve_endpoint(args.provider, model=args.model))
        with ThreadPoolExecutor(8) as pool:
            verdicts = list(pool.map(lambda pair: classify_row(client, _prompt_text(pair[0])), pairs))
        records = assign_roles(pairs, verdicts, args.eval_fraction)
        files = build_split_files(pairs, records, classifier=f"{args.provider}:{args.model}",
                                  eval_fraction=args.eval_fraction)
        write_local(files, args.dest)
        manifest = json.loads(files[MANIFEST])
        sys.stdout.write(json.dumps({"roles": manifest["roles"], "rows": manifest["rows"], "usage": client.usage}, indent=2) + "\n")
        return 0
    api = HfApi()
    if args.command == "publish-domains":
        report = publish_domain_splits(args.src, args.out_root, args.dest, push=not args.dry_run, api=api)
        sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
        return 0
    repo_id = args.repo or f"{api.whoami()['name']}/halo-synth-domains"
    sys.stdout.write(publish_splits(api, repo_id, _read_local(args.src), private=not args.public) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
