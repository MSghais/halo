"""CISA ICS advisory seeds whose gold a program reads from the advisory: the CVSS v3.1 score of a
stated vector, and the CWE an advisory assigns. Pages come from allowlisted web search; the
advisory text is in the prompt, so the student reads a real advisory rather than recalls one."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from posttrain.synth.domains.cyber.attack import clean_text
from posttrain.synth.domains.cyber.cve import BROAD_CWES, cvss31_base_score, cvss31_severity, parse_cvss31_vector
from posttrain.synth.label_seeds import clip, final_line, label_seed, lettered_options, take_in_turn
from posttrain.websearch.client import SearchClient
from posttrain.websearch.types import Page

ADVISORY_TASKS = ("cvss_score", "cwe_choice")
ICS_ADVISORY_PATH = "/ics-advisories/icsa-"

_SECTION = re.compile(r"(?m)^###\s+")
_VULN_HEADING = re.compile(r"(?m)^####\s+.*$")
# A cleaned ``####`` line: "3.2.1 IMPROPER NEUTRALIZATION ... CWE-89".
_HEADING_CWE = re.compile(r"^[\d.\s]*(.+?)\s+(CWE-\d+)\s*$")
_CVE = re.compile(r"CVE-\d{4}-\d{4,}")
# v3.0 vectors are skipped: the prompt asks for the v3.1 formulas, and the stated score must match them.
_V31 = re.compile(
    r"CVSS v3(?:\.1)? base score of (\d+(?:\.\d)?) has been (?:calculated|assigned); "
    r"the CVSS vector string is \(\[?(CVSS:3\.1/[A-Z:/]+)"
)
_DESCRIPTION_CHARS = 900
_AFFECTED_CHARS = 500


@dataclass(frozen=True)
class AdvisoryVuln:
    cve_id: str
    cwe: str  # CWE-89
    cwe_name: str  # the advisory's own heading for the weakness
    description: str
    cvss_score: float
    cvss_vector: str


@dataclass(frozen=True)
class IcsAdvisory:
    title: str
    affected: str
    vulns: tuple[AdvisoryVuln, ...]
    url: str
    license: str | None
    sha256: str
    fetched_at: str


def _section(markdown: str, name: str) -> str:
    """The body of the ``### <n.n> <name>`` section; advisories number their sections differently."""
    for block in _SECTION.split(markdown):
        if re.match(rf"[\d.]+\s+{name}\b", block.upper()):
            return block.split("\n", 1)[1] if "\n" in block else ""
    return ""


def _vuln(block: str) -> AdvisoryVuln | None:
    """One ``####`` weakness block, or None unless it names one CWE, one CVE and a v3.1 vector."""
    first_line, _, body = block.partition("\n")
    heading = _HEADING_CWE.match(clean_text(first_line).lstrip("#").replace("*", "").strip())
    scores = _V31.findall(block)
    cves = sorted(set(_CVE.findall(block)))
    if not heading or len(scores) != 1 or len(cves) != 1:
        return None
    # Advisories differ in heading case; one case keeps it from marking the right option.
    name, cwe = heading.group(1).strip().upper(), heading.group(2)
    paragraphs = [p.strip() for p in body.split("\n\n")]
    prose = [
        clean_text(p) for p in paragraphs
        if p and not p.startswith("**") and "CVSS" not in p and cwe not in p and not p.startswith("####")
    ]
    description = "\n\n".join(p for p in prose if p)
    if not description:
        return None
    score, vector = scores[0]
    return AdvisoryVuln(cves[0], cwe, name, description, float(score), vector)


def parse_ics_advisory(page: Page) -> IcsAdvisory | None:
    """The weaknesses of a CISA ICS advisory page, or None when the page is not one."""
    if ICS_ADVISORY_PATH not in page.url:
        return None
    markdown = page.markdown or ""
    title = next((line[2:].strip() for line in markdown.splitlines() if line.startswith("# ")), "")
    overview = _section(markdown, "VULNERABILITY OVERVIEW")
    starts = [m.start() for m in _VULN_HEADING.finditer(overview)]
    blocks = [overview[a:b] for a, b in zip(starts, [*starts[1:], len(overview)], strict=False)]
    vulns = tuple(v for v in (_vuln(b) for b in blocks) if v is not None)
    if not title or not vulns:
        return None
    affected = clean_text(_section(markdown, "AFFECTED PRODUCTS"))
    return IcsAdvisory(title, affected, vulns, page.url, page.license, page.sha256, page.fetched_at)


def _source(advisory: IcsAdvisory, vuln: AdvisoryVuln) -> dict[str, Any]:
    return {
        "hub": "cisa-ics-advisories",
        "url": advisory.url,
        "license": advisory.license,
        "sha256": advisory.sha256,
        "fetched_at": advisory.fetched_at,
        "cve_ids": [vuln.cve_id],
    }


def _context(advisory: IcsAdvisory, description: str) -> str:
    return (
        f"CISA ICS advisory: {advisory.title}\n\n"
        f"Affected products:\n{clip(advisory.affected, _AFFECTED_CHARS)}\n\n"
        f"Vulnerability description:\n{clip(description, _DESCRIPTION_CHARS)}"
    )


def cvss_score_seed(advisory: IcsAdvisory, vuln: AdvisoryVuln, rng: random.Random) -> dict[str, Any] | None:
    """Score the advisory's v3.1 vector; kept only where the computed score equals the stated one."""
    del rng
    try:
        score = cvss31_base_score(vuln.cvss_vector)
    except ValueError:
        return None
    if score != vuln.cvss_score:
        return None
    question = (
        "You are triaging an industrial control system advisory for a plant security team.\n\n"
        f"{_context(advisory, vuln.description)}\n\n"
        f"{vuln.cve_id} CVSS v3.1 vector: {vuln.cvss_vector}\n\n"
        "Compute the CVSS v3.1 base score from this vector with the specification's formulas, "
        "then give its qualitative severity rating (NONE, LOW, MEDIUM, HIGH or CRITICAL).\n"
        + final_line("<SEVERITY> <score>, for example Final: MEDIUM 5.3")
    )
    difficulty = "hard" if parse_cvss31_vector(vuln.cvss_vector)["S"] == "C" else "medium"
    gold = f"{cvss31_severity(score)} {score:.1f}"
    return label_seed("advisory", "cvss_score", question, gold, source=_source(advisory, vuln),
                      difficulty=difficulty, answer_type="short_text")


def cwe_choice_seed(
    advisory: IcsAdvisory, vuln: AdvisoryVuln, rng: random.Random, *, cwe_names: Mapping[str, str]
) -> dict[str, Any] | None:
    """Pick the CWE the advisory assigns among four; wrong options are CWEs other advisories assign."""
    if vuln.cwe in BROAD_CWES or vuln.cwe_name.casefold() in vuln.description.casefold():
        return None
    distractors = sorted(c for c in cwe_names if c != vuln.cwe and c not in BROAD_CWES)
    if len(distractors) < 3:
        return None
    labels = {cwe: f"{cwe} {name}" for cwe, name in cwe_names.items()}
    listing, gold = lettered_options(labels[vuln.cwe], [labels[c] for c in rng.sample(distractors, 3)], rng)
    question = (
        f"{_context(advisory, vuln.description)}\n\n"
        f"Which CWE does this advisory assign to {vuln.cve_id}?\n{listing}\n" + final_line("<letter>")
    )
    return label_seed("advisory", "cwe_choice", question, gold, source=_source(advisory, vuln),
                      difficulty="medium", answer_type="mcq")


def build_advisory_seeds(
    advisories: Sequence[IcsAdvisory],
    *,
    n: int,
    seed: int = 0,
    tasks: Sequence[str] = ADVISORY_TASKS,
) -> list[dict[str, Any]]:
    """Up to ``n`` seeds, task kinds in turn, each CVE used at most once per kind. Raises
    ValueError on an unknown task kind."""
    rng = random.Random(seed)
    pairs = sorted(
        {v.cve_id: (a, v) for a in advisories for v in a.vulns}.values(), key=lambda pair: pair[1].cve_id
    )
    cwe_names = {v.cwe: v.cwe_name for _, v in pairs}

    def stream(task: str) -> Iterator[dict[str, Any] | None]:
        queue = list(pairs)
        rng.shuffle(queue)
        # CVEs sharing one advisory description would give near-duplicate questions; the release refuses them.
        described: set[tuple[str, str]] = set()
        for advisory, vuln in queue:
            if (advisory.url, vuln.description) in described:
                continue
            described.add((advisory.url, vuln.description))
            if task == "cvss_score":
                yield cvss_score_seed(advisory, vuln, rng)
            else:
                yield cwe_choice_seed(advisory, vuln, rng, cwe_names=cwe_names)

    return take_in_turn({t: stream(t) for t in ADVISORY_TASKS}, n=n, tasks=tasks, known_tasks=ADVISORY_TASKS)


def search_ics_advisories(
    client: SearchClient, queries: Sequence[str], *, domains: Sequence[str], per_query: int
) -> list[IcsAdvisory]:
    """Parsed advisories behind every ICS advisory URL the queries return, in first-seen order;
    pages the licence policy refuses or that are not advisories are dropped."""
    urls: dict[str, None] = {}
    for query in queries:
        for hit in client.search(query, max_results=per_query, domains=list(domains)):
            if ICS_ADVISORY_PATH in hit.url:
                urls.setdefault(hit.url.split("?")[0].split("#")[0])
    pages = client.extract(list(urls))
    advisories = [parse_ics_advisory(p) for p in pages if p.allowed]
    return [a for a in advisories if a is not None]
