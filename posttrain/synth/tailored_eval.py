"""Build deterministic, evaluation-only cases from reserved fictional scenario families."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import yaml

from posttrain.datasets.catalog_lib import load_catalog

SEEDS = Path(__file__).with_name("tailored_eval_cases.yaml")
TASK_DIR = SEEDS.parents[1] / "hub" / "tasks" / "tailored"
FORMAT = {
    "fr": "Répondre uniquement avec un objet JSON à trois clés : decision, evidence, result. "
    "Pour evidence, donner la liste minimale des identifiants nécessaires. Le dossier et les règles sont fictifs.",
    "en": "Return only a JSON object with three keys: decision, evidence, result. "
    "For evidence, list the minimum necessary identifiers. The packet and rules are fictional.",
}


def build_cases(seed_path: Path = SEEDS) -> list[dict]:
    """Expand paired knowledge and workflow cases without a teacher or training export."""
    seeds = yaml.safe_load(seed_path.read_text(encoding="utf-8"))
    catalog = load_catalog()
    rows = []
    identities = set()
    prompts = set()
    for family in seeds["families"]:
        domain = family["domain"]
        if domain not in catalog["domains"]:
            raise ValueError(f"Unknown domain {domain}")
        group = f"tailored-v1-{domain}-{family['id']}"
        if group in identities:
            raise ValueError(f"Duplicate family {group}")
        identities.add(group)
        source = seeds["sources"][family["source"]]
        for url in source:
            if urlparse(url).scheme != "https" or not urlparse(url).hostname:
                raise ValueError(f"{group}: invalid reference URL")
        for index, variant in enumerate(family["variants"], 1):
            evidence = dict(family["policy"]) | variant["records"]
            kinds = ("knowledge", "workflow") if index == 1 else ("workflow",)
            for kind in kinds:
                visible = family["policy"] if kind == "knowledge" else evidence
                packet = "\n".join(f"[{key}] {value}" for key, value in visible.items())
                answer = variant[kind]
                if (
                    len(answer) != 3
                    or not isinstance(answer[0], str)
                    or not answer[1]
                    or len(answer[1]) != len(set(answer[1]))
                    or set(answer[1]) - visible.keys()
                ):
                    raise ValueError(f"{group}/{index}/{kind}: invalid scoring reference")
                prompt = f"{packet}\n\n{family[kind]}\n\n{FORMAT[family['language']]}"
                if prompt in prompts:
                    raise ValueError(f"{group}/{index}/{kind}: duplicate prompt")
                prompts.add(prompt)
                rows.append({
                    "id": f"{group}-{index:02d}-{kind}",
                    "domain": domain,
                    "sector": catalog["domains"][domain]["sector"],
                    "use_case": family["id"],
                    "source_group_id": group,
                    "variant": index,
                    "kind": kind,
                    "split": "test",
                    "train_policy": "never",
                    "prompt": prompt,
                    "target": dict(zip(("decision", "evidence", "result"), answer, strict=True)),
                    "source_urls": source,
                })
    return rows


def encode_cases(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the frozen JSONL without writing")
    parser.add_argument("--output", type=Path, default=TASK_DIR / "cases.jsonl")
    args = parser.parse_args()
    rows = build_cases()
    data = encode_cases(rows)
    if args.check:
        if args.output.read_bytes() != data:
            raise SystemExit(f"Frozen data differs from generated cases: {args.output}")
    else:
        args.output.write_bytes(data)
    for domain, count in sorted(Counter(row["domain"] for row in rows).items()):
        print(f"{domain}\t{count}")
    print(f"{len(rows)} rows; sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
