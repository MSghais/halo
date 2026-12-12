"""CVE triage seeds whose gold a program computes from NVD records: CVSS v3.1 scoring, KEV
deadline status, CWE choice and patch priority. Defensive triage only; the record is in the prompt."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

from posttrain.synth.check import label_gold
from posttrain.websearch.nvd import CveRecord

CVE_TASKS = ("cvss_score", "kev_status", "cwe_choice", "patch_priority")

_CVSS31_PREFIX = "CVSS:3.1/"
_CVSS31_WEIGHTS: dict[str, dict[str, float]] = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2},
    "AC": {"L": 0.77, "H": 0.44},
    "UI": {"N": 0.85, "R": 0.62},
    "C": {"H": 0.56, "L": 0.22, "N": 0.0},
    "I": {"H": 0.56, "L": 0.22, "N": 0.0},
    "A": {"H": 0.56, "L": 0.22, "N": 0.0},
}
_CVSS31_PR = {"U": {"N": 0.85, "L": 0.62, "H": 0.27}, "C": {"N": 0.85, "L": 0.68, "H": 0.5}}
_CVSS31_BASE = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")
# Catch-all weaknesses that fit almost any description; never offered as a wrong option.
_BROAD_CWES = frozenset({"CWE-20", "CWE-284", "CWE-693", "CWE-707", "CWE-74", "CWE-664", "CWE-691"})
_DESCRIPTION_CHARS = 1200
_PRIORITY_DESCRIPTION_CHARS = 280
_PRIORITY_GROUP = 3
_KEV_OFFSET_DAYS = 21
_FORMAT = "End with exactly one line: Final: {shape}"


def parse_cvss31_vector(vector: str) -> dict[str, str]:
    """The eight base metrics of a CVSS v3.1 vector. Raises ValueError on another version, a
    missing or repeated base metric, or a value the specification does not define."""
    if not vector.startswith(_CVSS31_PREFIX):
        raise ValueError(f"not a CVSS v3.1 vector: {vector!r}")
    metrics: dict[str, str] = {}
    for part in vector.removeprefix(_CVSS31_PREFIX).split("/"):
        name, _, value = part.partition(":")
        if name in metrics:
            raise ValueError(f"metric {name} repeated in {vector!r}")
        metrics[name] = value
    missing = [m for m in _CVSS31_BASE if m not in metrics]
    if missing:
        raise ValueError(f"vector {vector!r} lacks base metrics {missing}")
    for name in _CVSS31_BASE:
        allowed = _CVSS31_PR["U"] if name == "PR" else _CVSS31_WEIGHTS.get(name, _CVSS31_PR)
        if metrics[name] not in allowed:
            raise ValueError(f"{name}:{metrics[name]} is not a CVSS v3.1 value")
    return {m: metrics[m] for m in _CVSS31_BASE}


def _roundup(value: float) -> float:
    # CVSS v3.1 Appendix A: round up to one decimal without float error at exact tenths.
    scaled = round(value * 100_000)
    if scaled % 10_000 == 0:
        return scaled / 100_000
    return (math.floor(scaled / 10_000) + 1) / 10.0


def cvss31_base_score(vector: str) -> float:
    """The CVSS v3.1 base score of ``vector`` by the specification's formulas."""
    m = parse_cvss31_vector(vector)
    w = _CVSS31_WEIGHTS
    iss = 1 - (1 - w["C"][m["C"]]) * (1 - w["I"][m["I"]]) * (1 - w["A"][m["A"]])
    changed = m["S"] == "C"
    impact = 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15 if changed else 6.42 * iss
    exploitability = 8.22 * w["AV"][m["AV"]] * w["AC"][m["AC"]] * _CVSS31_PR[m["S"]][m["PR"]] * w["UI"][m["UI"]]
    if impact <= 0:
        return 0.0
    total = 1.08 * (impact + exploitability) if changed else impact + exploitability
    return _roundup(min(total, 10.0))


def cvss31_severity(score: float) -> str:
    """The qualitative rating of a CVSS v3.x base score."""
    if score == 0:
        return "NONE"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _source(records: Sequence[CveRecord]) -> dict[str, Any]:
    return {
        "hub": "nvd-cve-api-2.0",
        "license": records[0].license,
        "cve_ids": [r.cve_id for r in records],
        "urls": [r.url for r in records],
        "sha256": [r.sha256 for r in records],
        "fetched_at": max(r.fetched_at for r in records),
    }


def _seed(task: str, question: str, gold: str, *, records: Sequence[CveRecord], difficulty: str, answer_type: str) -> dict[str, Any]:
    digest = hashlib.sha256(question.encode()).hexdigest()[:10]
    return {
        "id": f"cve-{task}-{digest}",
        "question": question,
        "gold": label_gold(gold),
        "topic": task,
        "task_type": "worked_solution",
        "difficulty": difficulty,
        "answer_type": answer_type,
        "source": _source(records),
    }


def _consistent(record: CveRecord) -> bool:
    # The gold is our own computation; keep a record only where it agrees with NVD's.
    try:
        score = cvss31_base_score(record.cvss_vector)
    except ValueError:
        return False
    return score == record.cvss_score and cvss31_severity(score) == record.cvss_severity


def cvss_score_seed(record: CveRecord, rng: random.Random) -> dict[str, Any] | None:
    """Score a vector and rate it; gold ``<SEVERITY> <score>``."""
    del rng
    if not _consistent(record):
        return None
    question = (
        f"You are triaging a vulnerability for a security team.\n\n"
        f"{record.cve_id} (published {record.published.isoformat()}):\n{_clip(record.description, _DESCRIPTION_CHARS)}\n\n"
        f"CVSS v3.1 vector: {record.cvss_vector}\n\n"
        "Compute the CVSS v3.1 base score from this vector with the specification's formulas, "
        "then give its qualitative severity rating (NONE, LOW, MEDIUM, HIGH or CRITICAL).\n"
        + _FORMAT.format(shape="<SEVERITY> <score>, for example Final: MEDIUM 5.3")
    )
    difficulty = "hard" if parse_cvss31_vector(record.cvss_vector)["S"] == "C" else "medium"
    gold = f"{record.cvss_severity} {record.cvss_score:.1f}"
    return _seed("cvss_score", question, gold, records=[record], difficulty=difficulty, answer_type="short_text")


def kev_status_seed(record: CveRecord, rng: random.Random) -> dict[str, Any] | None:
    """Whether an unremediated KEV entry is past its due date on a given day."""
    kev = record.kev
    if kev is None:
        return None
    offset = rng.choice([d for d in range(-_KEV_OFFSET_DAYS, _KEV_OFFSET_DAYS + 1) if d])
    as_of = kev.action_due + timedelta(days=offset)
    if as_of < kev.date_added:
        as_of = kev.date_added
    action = f' Required action: "{kev.required_action}"' if kev.required_action else ""
    question = (
        f"CISA added {record.cve_id} ({kev.name or 'unnamed'}) to its Known Exploited Vulnerabilities "
        f"catalog on {kev.date_added.isoformat()}, with a remediation due date of {kev.action_due.isoformat()}.{action}\n\n"
        f"As of {as_of.isoformat()}, a federal agency running the affected product has not applied the "
        "required action. Is the agency past the KEV remediation due date?\n"
        + _FORMAT.format(shape="OVERDUE or Final: NOT OVERDUE")
    )
    gold = "OVERDUE" if as_of > kev.action_due else "NOT OVERDUE"
    return _seed("kev_status", question, gold, records=[record], difficulty="easy", answer_type="short_text")


def cwe_choice_seed(record: CveRecord, rng: random.Random, *, cwe_pool: Sequence[str]) -> dict[str, Any] | None:
    """Pick the record's one CWE among four; wrong options come from other fetched records."""
    if len(record.cwes) != 1:
        return None
    truth = record.cwes[0]
    distractors = sorted({c for c in cwe_pool if c != truth and c not in _BROAD_CWES})
    if len(distractors) < 3:
        return None
    options = [truth, *rng.sample(distractors, 3)]
    rng.shuffle(options)
    letters = "ABCD"
    listing = "\n".join(f"{letters[i]}. {cwe}" for i, cwe in enumerate(options))
    question = (
        "Which CWE best describes the weakness in this vulnerability?\n\n"
        f"{record.cve_id}: {_clip(record.description, _DESCRIPTION_CHARS)}\n\n{listing}\n"
        + _FORMAT.format(shape="<letter>")
    )
    gold = letters[options.index(truth)]
    return _seed("cwe_choice", question, gold, records=[record], difficulty="medium", answer_type="mcq")


def _priority_line(record: CveRecord) -> str:
    kev = record.kev
    status = (
        f"in CISA KEV since {kev.date_added.isoformat()}, due {kev.action_due.isoformat()}"
        if kev else "not in CISA KEV"
    )
    return (
        f"- {record.cve_id}: {_clip(record.description, _PRIORITY_DESCRIPTION_CHARS)}\n"
        f"  CVSS v3.1 vector: {record.cvss_vector}; {status}."
    )


def priority_first(group: Sequence[CveRecord]) -> CveRecord | None:
    """The record the stated policy patches first: KEV before others, the earliest KEV due date
    first, otherwise the highest computed base score. None when the policy leaves a tie."""
    kev = [r for r in group if r.kev is not None]
    if kev:
        ranked = sorted(kev, key=lambda r: r.kev.action_due)
        tied = len(ranked) > 1 and ranked[0].kev.action_due == ranked[1].kev.action_due
    else:
        ranked = sorted(group, key=lambda r: cvss31_base_score(r.cvss_vector), reverse=True)
        tied = cvss31_base_score(ranked[0].cvss_vector) == cvss31_base_score(ranked[1].cvss_vector)
    return None if tied else ranked[0]


def patch_priority_seed(group: Sequence[CveRecord], rng: random.Random) -> dict[str, Any] | None:
    """Order a small queue by a stated KEV-then-CVSS policy; gold is the CVE patched first."""
    if len(group) < 2 or not all(_consistent(r) for r in group):
        return None
    first = priority_first(group)
    if first is None:
        return None
    shown = list(group)
    rng.shuffle(shown)
    question = (
        "You maintain a vulnerability patch queue. Policy, applied in order:\n"
        "1. Vulnerabilities in CISA's Known Exploited Vulnerabilities (KEV) catalog come before all others; "
        "among them, the earliest KEV due date goes first.\n"
        "2. The rest are ordered by CVSS v3.1 base score, highest first; compute each score from its vector.\n\n"
        "Candidates:\n" + "\n".join(_priority_line(r) for r in shown) + "\n\n"
        "Which vulnerability is patched first?\n" + _FORMAT.format(shape="<CVE id>")
    )
    difficulty = "medium" if any(r.kev for r in group) else "hard"
    return _seed("patch_priority", question, first.cve_id, records=shown, difficulty=difficulty, answer_type="short_text")


def build_cve_seeds(
    records: Sequence[CveRecord],
    *,
    n: int,
    seed: int = 0,
    tasks: Sequence[str] = CVE_TASKS,
) -> list[dict[str, Any]]:
    """Up to ``n`` seeds, task kinds taken in turn, each record used at most once per kind.
    Raises ValueError on an unknown task kind."""
    unknown = sorted(set(tasks) - set(CVE_TASKS))
    if unknown:
        raise ValueError(f"unknown CVE task kinds {unknown}; choose from {list(CVE_TASKS)}")
    rng = random.Random(seed)
    ordered = sorted({r.cve_id: r for r in records}.values(), key=lambda r: r.cve_id)
    cwe_pool = sorted({c for r in ordered for c in r.cwes})
    kev = [r for r in ordered if r.kev is not None]
    plain = [r for r in ordered if r.kev is None]

    def singles(build: Callable[[CveRecord, random.Random], dict[str, Any] | None], pool: Sequence[CveRecord]):
        queue = list(pool)
        rng.shuffle(queue)
        for record in queue:
            yield build(record, rng)

    def groups():
        # Two KEV entries (due-date order) or none (score order); one KEV entry decides itself.
        while True:
            use_kev = len(kev) >= 2 and rng.random() < 0.5
            if use_kev and len(plain) >= 1:
                group = [*rng.sample(kev, 2), *rng.sample(plain, 1)]
            elif len(plain) >= _PRIORITY_GROUP:
                group = rng.sample(plain, _PRIORITY_GROUP)
            else:
                return
            yield patch_priority_seed(group, rng)

    streams = {
        "cvss_score": singles(cvss_score_seed, ordered),
        "kev_status": singles(kev_status_seed, kev),
        "cwe_choice": singles(lambda r, g: cwe_choice_seed(r, g, cwe_pool=cwe_pool), ordered),
        "patch_priority": groups(),
    }
    active = [t for t in CVE_TASKS if t in tasks]
    seeds: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = dict.fromkeys(active, 0)
    budget = max(4 * n, 50)
    while len(seeds) < n and active:
        for task in list(active):
            built = None
            while built is None and attempts[task] < budget:
                attempts[task] += 1
                try:
                    built = next(streams[task])
                except StopIteration:
                    break
            if built is None:
                active.remove(task)
                continue
            if built["id"] in seen:
                continue
            seen.add(built["id"])
            seeds.append(built)
            if len(seeds) >= n:
                break
    return seeds
