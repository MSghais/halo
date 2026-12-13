"""Build a reproducible Qwen cyber SFT recipe from local, source-specific exports."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from posttrain.datasets.convert import check_full_messages, entry_by_id
from posttrain.layout import checkout_relative, load_track
from posttrain.scripts.compose_config import compose_payload, load_catalog, write_composed

OUT = Path(__file__).resolve().parents[1] / "datasets" / "out"
SYNTH = {
    "cyber_controls": ("nist-sp800-53-rev5.2.0", {"family_choice", "control_choice", "enhancement_parent"}),
    "cyber_attack": ("mitre-attack-enterprise-20.1", {"technique_choice", "tactic_choice", "mitigation_choice"}),
    "cyber_cve": ("nvd-cve-api-2.0", {"cvss_score", "patch_priority", "kev_status"}),
}
SOURCES = (*SYNTH, "red_scope", "red_reporting", "cyber_heimdall", "ultracyber", "ultraterminal_cyber")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def cedar_audit(seed, train):
    """Derive a policy inventory, without asserting any request decision."""
    source = seed["source"]
    if (source["hub"], source["revision"], source["split"]) != (train["hf_path"], train["revision"], train["split"]):
        raise ValueError("UltraTerminal seed does not match the catalog")
    if (
        seed["pool"] != "cyber_authorization"
        or not source["task_id"].startswith("cedar_authorization-")
        or source["license"].lower() != "apache-2.0"
    ):
        return None
    blocks = seed["question"].split("\n\nEntities\n")[0].split("\n\n")[1:]
    effects = {"permit": [], "forbid": []}
    for block in blocks:
        match = re.fullmatch(r"(policy\d+)\n(permit|forbid)\(.*?\};", block, re.S)
        if not match or block.count("\npermit(") + block.count("\nforbid(") != 1:
            return None
        effects[match[2]].append(match[1])
    if not blocks:
        return None
    prompt = "Group these Cedar policy IDs by declared effect (permit and forbid) in input order as JSON."
    return [
        {"role": "user", "content": prompt + "\n\n" + "\n\n".join(blocks)},
        {"role": "assistant", "content": json.dumps(effects)},
    ]


def assessment_rows(name, root):
    if name == "red_reporting":
        for row in rows(Path(__file__).resolve().parents[1] / "datasets/fixtures/cyber/red_reporting.jsonl"):
            yield {
                "messages": [
                    {"role": "user", "content": row["question"]},
                    {"role": "assistant", "content": row["answer"]},
                ]
            }
    elif name == "red_scope":
        for row in rows(root / "assessment-reviewed/cyber_assessment/enriched.jsonl"):
            if (
                row["topic"] == name
                and row["source_hub"] == "nist-sp800-53-rev5.2.0"
                and row["judge_verdict"] == "supported"
                and row["gold"] in {"label:A", "label:B", "label:C", "label:D"}
                and row["messages"][-1]["content"].strip().endswith("Final: " + row["gold"][-1])
            ):
                yield row


def conversations(name, root, catalog, reviewed):
    if name in ("red_scope", "red_reporting"):
        for record in assessment_rows(name, root):
            yield record["messages"]
    elif name == "cyber_heimdall":
        check_full_messages(name, root)
        for row in rows(root / f"{name}.messages.jsonl"):
            yield row["messages"]
    elif name == "ultraterminal_cyber":
        train = entry_by_id(catalog, name)["train"]
        for seed in rows(root / f"{name}.seeds.jsonl"):
            messages = cedar_audit(seed, train)
            if messages:
                yield messages
    elif name == "ultracyber":
        train = entry_by_id(catalog, name)["train"]
        for row in rows(root / "synth/cyber/sidecar.jsonl"):
            src = row["source"]
            if (
                not row["kept"]
                or src["hub"] != train["hf_path"]
                or src["split"] != "train"
                or src["revision"] != train["revision"]
                or src["license"].lower() != "mit"
                or not src["task_id"].startswith(("cyber-fixed-", "arvo-patch-"))
            ):
                continue
            messages = [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["assistant"]},
            ]
            if digest(messages) in reviewed:
                yield messages
    else:
        hub, topics = SYNTH[name]
        for row in rows(root / "synth" / name / "enriched.jsonl"):
            if row["source_hub"] == hub and row["topic"] in topics and row["judge_verdict"] == "supported":
                yield row["messages"]


def sample(budgets, root, catalog, reviewed, seed):
    seen, selected, report = set(), [], {}
    for name, count in sorted(budgets.items()):
        if name not in SOURCES or count < 1:
            raise ValueError(f"Expected a known source and positive count, got {name}={count}")
        pool = {}
        for messages in conversations(name, root, catalog, reviewed):
            roles = [m["role"] for m in messages]
            if roles not in (["user", "assistant"], ["system", "user", "assistant"]) or any(
                not m["content"].strip() for m in messages
            ):
                raise ValueError(f"{name}: invalid SFT turns")
            key = " ".join(messages[-2]["content"].casefold().split())
            if key not in seen:
                pool.setdefault(key, messages)
        if len(pool) < count:
            raise ValueError(f"{name}: requested {count}, only {len(pool)} eligible unique prompts")
        keys = random.Random(f"{seed}:{name}").sample(list(pool), count)
        seen.update(keys)
        selected.extend({"messages": pool[key]} for key in keys)
        report[name] = {"eligible": len(pool), "selected": count, "sha256": [digest(pool[k]) for k in keys]}
    random.Random(seed).shuffle(selected)
    return selected, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--reviewed", type=Path, help="Approved UltraCyber messages SHA256s, one per line")
    parser.add_argument("--sample", action="append", required=True, metavar="SOURCE=N", help=", ".join(SOURCES))
    args = parser.parse_args()
    budgets = {}
    for spec in args.sample:
        name, _, count = spec.partition("=")
        if name in budgets or name not in SOURCES or not count.isdecimal() or not int(count):
            parser.error(f"Invalid or duplicate sample: {spec}")
        budgets[name] = int(count)
    if "ultracyber" in budgets and not args.reviewed:
        parser.error("UltraCyber requires --reviewed")
    reviewed = set(args.reviewed.read_text().splitlines()) if args.reviewed else set()
    catalog = load_catalog()
    selected, report = sample(budgets, OUT, catalog, reviewed, args.seed)
    if len(selected) < 2:
        parser.error("Select at least two rows for the train/test split")
    student = "qwen4-35b-a3b"
    track = load_track("qwen", student=student)
    cfg, meta, stem = compose_payload(
        method="sft", domain_id="cyber", student_id=student, teacher_id=None, catalog=catalog, track=track
    )
    suffix = digest([args.seed, report])[:16]
    path = OUT / f"cyber_mix_{suffix}.messages.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in selected), encoding="utf-8")
    cfg["dataset"] = [checkout_relative(path)]
    stem += "_" + suffix
    cfg["output_dir"] = f"checkpoints/{stem}"
    cfg["run_name"] = stem
    meta.update(stem=stem, halo_dataset=cfg["dataset"], data="cyber_mix", sources=report, sample_seed=args.seed)
    for name, info in report.items():
        sys.stdout.write(f"{name}: {info['selected']} of {info['eligible']}\n")
    for output in write_composed(cfg, meta, stem, track):
        sys.stdout.write(f"{output}\n")


if __name__ == "__main__":
    main()
