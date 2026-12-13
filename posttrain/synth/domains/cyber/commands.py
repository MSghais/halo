"""Cyber seed commands: ``synth cve`` (NVD records) and ``synth catalog`` (ATT&CK, SP 800-53)."""

from __future__ import annotations

import argparse
from datetime import date
from typing import Any

from posttrain.synth.config import SynthConfig
from posttrain.synth.domains import SeedCommand
from posttrain.synth.domains.cyber.assessment import build_assessments
from posttrain.synth.domains.cyber.cve import CVE_TASKS, build_cve_seeds
from posttrain.synth.domains.cyber.nvd import open_nvd_client
from posttrain.synth.domains.cyber.sources import CATALOG_SOURCES
from posttrain.synth.log import log
from posttrain.synth.meta import domain_spec
from posttrain.websearch.catalogs import load_catalog
from posttrain.websearch.client import open_client


def _cve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="first publication date, YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="last publication date (default: today)")
    parser.add_argument("--tasks", default=",".join(CVE_TASKS), help=f"comma list from {','.join(CVE_TASKS)}")
    parser.add_argument("--max-records", type=int, default=2000, help="cap on non-KEV records fetched")
    parser.add_argument("--offline", action="store_true", help="read NVD pages from the cache only")


def fetch_cve_seeds(args: argparse.Namespace, cfg: SynthConfig) -> tuple[list[dict[str, Any]], str]:
    """Seeds from NVD records published in ``[args.start, args.end]``, and a provenance note."""
    client = open_nvd_client(offline=args.offline)
    end = args.end or date.today()
    kev = client.records(start=args.start, end=end, kev_only=True)
    others = client.records(start=args.start, end=end, limit=args.max_records)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = build_cve_seeds([*kev, *others], n=cfg.limits.n, seed=cfg.limits.seed, tasks=tasks)
    log(f"cve: {len(kev)} KEV + {len(others)} records → {len(seeds)} seeds; nvd usage={client.usage}")
    note = f"NVD CVE API 2.0, published {args.start.isoformat()}..{end.isoformat()} ({client.license})"
    return seeds, note


def _catalog_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tasks", default=None, help="comma list of the catalog's task kinds (default: all)")
    parser.add_argument("--offline", action="store_true", help="read the catalog from the cache only")


def fetch_catalog_seeds(args: argparse.Namespace, cfg: SynthConfig) -> tuple[list[dict[str, Any]], str]:
    """Seeds from the pinned catalog the domain's taxonomy names, and a provenance note."""
    name = domain_spec(args.domain).get("catalog")
    if name not in CATALOG_SOURCES:
        raise ValueError(f"domain {args.domain!r} names no catalog; taxonomy catalog must be one of {sorted(CATALOG_SOURCES)}")
    pinned, build, known = CATALOG_SOURCES[name]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else list(known)
    fetched = load_catalog(pinned, offline=args.offline)
    seeds = build(fetched.data, n=cfg.limits.n, seed=cfg.limits.seed, tasks=tasks, source=fetched.source())
    log(f"catalog {pinned.name}: {len(seeds)} seeds (sha256 {fetched.sha256[:12]})")
    return seeds, f"{pinned.name} ({pinned.page_url}, {fetched.license})"


def _assessment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(n=20)
    parser.add_argument("--offline", action="store_true", help="use cached NIST sources only (teachers still online)")


def fetch_assessments(args: argparse.Namespace, cfg: SynthConfig) -> tuple[list[dict], str]:
    if args.domain != "cyber_assessment":
        raise ValueError("assessment requires --domain cyber_assessment")
    client = open_client(offline=args.offline)
    seeds = build_assessments(client, n=cfg.limits.n, seed=cfg.limits.seed, offline=args.offline)
    log(f"assessment: {len(seeds)} seeds, Tavily usage={client.usage}")
    return seeds, "Fictional control reviews using NIST SP 800-53 and the NIST glossary via Tavily"


SEED_COMMANDS = (
    SeedCommand(
        name="assessment",
        help="paired red-team scope and blue-team evidence reviews using Tavily and NIST",
        default_domain="cyber_assessment",
        add_arguments=_assessment_arguments,
        fetch_seeds=fetch_assessments,
    ),
    SeedCommand(
        name="cve",
        help="CVE triage from NVD records: program-computed CVSS, KEV, CWE and patch-priority gold",
        default_domain="cyber_cve",
        add_arguments=_cve_arguments,
        fetch_seeds=fetch_cve_seeds,
    ),
    SeedCommand(
        name="catalog",
        help="seeds from a pinned security catalog (MITRE ATT&CK, NIST SP 800-53); the catalog gives each gold",
        default_domain=None,
        add_arguments=_catalog_arguments,
        fetch_seeds=fetch_catalog_seeds,
    ),
)
