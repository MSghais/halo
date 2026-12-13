#!/usr/bin/env python3
"""List Halo competition catalog domains / sources / mixes (stdlib + PyYAML).

Usage (repo root):

    python datasets/list_catalog.py
    python datasets/list_catalog.py --domains
    python datasets/list_catalog.py --halo-ready
    python datasets/list_catalog.py --domain math
    python datasets/list_catalog.py --show-domain math
    python datasets/list_catalog.py --show-halo-dataset general
    python datasets/list_catalog.py --traces [--domain code]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from catalog_lib import (  # noqa: E402
    CATALOG_PATH,
    TRACE_FORMATS,
    as_list,
    halo_snippet,
    load_catalog,
    resolve_domain_halo_dataset,
    trace_dataset_status,
)

# Re-export for callers that imported helpers from this module before the split.
CATALOG = CATALOG_PATH


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalog", type=Path, default=CATALOG_PATH,
        help="catalog YAML path (e.g. datasets/candidates/language.yaml)",
    )
    p.add_argument("--domains", action="store_true", help="list domain mixes only")
    p.add_argument("--domain", help="filter entries by domain tag")
    p.add_argument("--sector", help="filter entries by sector tag")
    p.add_argument("--knowledge", help="filter entries by knowledge tag")
    p.add_argument("--halo-ready", action="store_true", help="only halo_ready: true")
    p.add_argument("--wired", action="store_true", help="only status: wired_halo")
    p.add_argument(
        "--show-domain",
        metavar="NAME",
        help="print one domain mix (train_sources + eval_benchmarks + halo_dataset)",
    )
    p.add_argument(
        "--show-halo-dataset",
        metavar="ID",
        help="print halo_dataset for an entry id or domain name (JSON)",
    )
    p.add_argument(
        "--traces",
        action="store_true",
        help="list agent-trace entries: format, which domain trace_sources use them, converted rows",
    )
    p.add_argument("--json", action="store_true", help="machine-readable list")
    args = p.parse_args(argv)

    catalog = load_catalog(args.catalog)
    entries: list[dict] = list(catalog.get("entries") or [])
    domains: dict = dict(catalog.get("domains") or {})

    if args.show_domain:
        if args.show_domain not in domains:
            print(f"unknown domain: {args.show_domain}", file=sys.stderr)
            print("known:", ", ".join(sorted(domains)), file=sys.stderr)
            return 2
        dom = dict(domains[args.show_domain])
        dom["id"] = args.show_domain
        dom["resolved_halo_dataset"] = resolve_domain_halo_dataset(catalog, args.show_domain)
        dom["ratio_semantics"] = (
            "mix_weight_intent is documentation only; never paste as Halo dataset_ratio "
            "(dataset_ratio = fraction of each source to keep, not a mixing weight)."
        )
        print(json.dumps(dom, indent=2, sort_keys=True))
        return 0

    if args.show_halo_dataset:
        key = args.show_halo_dataset
        if key in domains:
            print(
                json.dumps(
                    {
                        "kind": "domain",
                        "id": key,
                        "halo_dataset": resolve_domain_halo_dataset(catalog, key),
                        "halo_ready": domains[key].get("halo_ready"),
                        "note": (
                            "halo_dataset is Hub refs only. "
                            "Do not invent dataset_ratio from mix_weight_intent."
                        ),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        hit = next((e for e in entries if e.get("id") == key), None)
        if hit is None:
            print(f"unknown id/domain: {key}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "kind": "entry",
                    "id": key,
                    "halo_dataset": halo_snippet(hit.get("train")),
                    "halo_ready": hit.get("halo_ready"),
                    "train": hit.get("train"),
                    "note": (
                        "halo_dataset is Hub refs only. "
                        "Do not invent dataset_ratio from mix_weight_intent."
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.traces:
        used_by: dict[str, list[str]] = {}
        for name, dom in domains.items():
            for src in dom.get("trace_sources") or []:
                used_by.setdefault(src.get("ref"), []).append(name)
        rows = []
        for e in entries:
            train = e.get("train") or {}
            if train.get("format") not in TRACE_FORMATS:
                continue
            if args.domain and e.get("domain") != args.domain:
                continue
            rows.append(
                {
                    "id": e.get("id"),
                    "domain": e.get("domain"),
                    "format": train.get("format"),
                    "hf_path": train.get("hf_path"),
                    "license": e.get("license"),
                    "train_policy": train.get("train_policy"),
                    "trace_sources_of": sorted(used_by.get(e.get("id"), [])),
                    "converted_rows": sum(rows for _, rows in trace_dataset_status(e)),
                }
            )
        if args.json:
            print(json.dumps(rows, indent=2))
            return 0
        print(f"# agent-trace entries ({len(rows)}); compose --traces-mix domain adds a domain's trace_sources\n")
        print(f"{'id':34} {'domain':9} {'format':18} {'license':12} {'rows':>7} trace_sources_of")
        print("-" * 100)
        for r in rows:
            print(
                f"{r['id']:34} {str(r['domain'] or ''):9} {r['format']:18} "
                f"{str(r['license'] or ''):12} {r['converted_rows']:>7} "
                f"{','.join(r['trace_sources_of']) or '—'}"
            )
        return 0

    if args.domains or (args.json and args.domains):
        rows = []
        for name, dom in sorted(domains.items()):
            trains = dom.get("train_sources") or []
            evals = dom.get("eval_benchmarks") or []
            rows.append(
                {
                    "id": name,
                    "sector": dom.get("sector"),
                    "n_train": len(trains),
                    "n_eval": len(evals),
                    "halo_ready": dom.get("halo_ready"),
                    "train_refs": [t.get("ref") for t in trains],
                    "eval_refs": [e.get("ref") for e in evals],
                    "halo_dataset": resolve_domain_halo_dataset(catalog, name),
                }
            )
        if args.halo_ready:
            rows = [r for r in rows if r.get("halo_ready")]
        if args.json:
            print(json.dumps(rows, indent=2))
            return 0
        print(f"# domains in {args.catalog}  ({len(rows)})\n")
        print(f"{'domain':12} {'sector':10} {'#train':6} {'#eval':5} {'ready':5} train_refs")
        print("-" * 88)
        for r in rows:
            refs = ",".join(r["train_refs"] or []) or "—"
            print(
                f"{r['id']:12} {str(r.get('sector') or ''):10} "
                f"{r['n_train']:<6} {r['n_eval']:<5} "
                f"{str(bool(r.get('halo_ready'))):5} {refs}"
            )
        return 0

    def ok(e: dict) -> bool:
        if args.domain and e.get("domain") != args.domain:
            return False
        if args.sector and e.get("sector") != args.sector:
            return False
        if args.knowledge and e.get("knowledge") != args.knowledge:
            return False
        if args.halo_ready and not e.get("halo_ready"):
            return False
        if args.wired and e.get("status") != "wired_halo":
            return False
        return True

    rows = [e for e in entries if ok(e)]

    if args.json:
        out = [
            {
                "id": e.get("id"),
                "domain": e.get("domain"),
                "sector": e.get("sector"),
                "task": e.get("task"),
                "knowledge": e.get("knowledge"),
                "status": e.get("status"),
                "halo_ready": e.get("halo_ready"),
                "export": e.get("export"),
                "has_train": e.get("train") is not None,
                "n_eval": len(as_list(e.get("eval"))),
            }
            for e in rows
        ]
        print(json.dumps(out, indent=2))
        return 0

    print(f"# entries in {args.catalog}  ({len(rows)}/{len(entries)})\n")
    print(f"{'id':26} {'domain':10} {'sector':10} {'tr':2} {'ev':2} {'ready':5} {'status'}")
    print("-" * 90)
    for e in rows:
        n_eval = len(as_list(e.get("eval")))
        has_tr = "Y" if e.get("train") else "-"
        print(
            f"{e.get('id', ''):26} "
            f"{e.get('domain', ''):10} "
            f"{e.get('sector', ''):10} "
            f"{has_tr:2} {n_eval:<2} "
            f"{str(bool(e.get('halo_ready'))):5} "
            f"{e.get('status', '')}"
        )

    print("\n# domain mixes:", ", ".join(sorted(domains)) if domains else "(none)")
    print("# tip: python .../list_catalog.py --domains")
    print("# tip: python .../list_catalog.py --show-domain math")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
