"""Paired scope and evidence decisions for fictional control assessments."""

import random
from dataclasses import dataclass

from posttrain.synth.domains.cyber.controls import parse_controls
from posttrain.synth.domains.cyber.sources import NIST_SP800_53
from posttrain.synth.label_seeds import final_line, label_seed, lettered_options
from posttrain.websearch.catalogs import load_catalog
from posttrain.websearch.client import SearchClient
from posttrain.websearch.types import Page

_REFERENCES = (
    (
        "rules of engagement security testing boundaries NIST glossary",
        "rules_of_engagement",
        "authority to conduct defined activities",
    ),
    ("NIST glossary assessment methods examine interview test", "assessment_method", "examine, interview, test"),
)


def assessment_references(client: SearchClient) -> list[Page]:
    """Require reviewed NIST definitions without sending arbitrary page text to the teacher."""
    urls = []
    for query, term, _ in _REFERENCES:
        url = f"https://csrc.nist.gov/glossary/term/{term}"
        hits = client.search(query, domains=["csrc.nist.gov"], max_results=5)
        if not any(hit.url == url for hit in hits):
            raise ValueError(f"Tavily did not return {url}. Review the NIST reference.")
        urls.append(url)
    pages = {page.url: page for page in client.extract(urls)}
    for url, (_, _, phrase) in zip(urls, _REFERENCES, strict=True):
        page = pages.get(url)
        if not page or not page.allowed or page.license != "us-gov-public-domain" or phrase not in page.markdown:
            raise ValueError(f"Missing, restricted or changed NIST evidence at {url}")
    return [pages[url] for url in urls]


@dataclass(frozen=True)
class Case:
    control: str
    observation: str
    claim: str
    supported: bool
    proposal: str
    method: str
    environment: str


_CASES = (
    Case(
        "AC-2",
        "The offboarding ticket was closed at noon. No account state was recorded.",
        "The account was disabled by noon.",
        False,
        "Read the archived account status report",
        "examine",
        "HR",
    ),
    Case(
        "CP-9",
        "All seven nightly backup jobs reported success. No restore was observed.",
        "A restore succeeded this week.",
        False,
        "Conduct a supervised recovery exercise and compare the result with the expected outcome",
        "test",
        "storage",
    ),
    Case(
        "CM-3",
        "A signed approval for change C7 predates its deployment by two hours.",
        "C7 was approved before deployment.",
        True,
        "Ask the release lead about approval timing",
        "interview",
        "release",
    ),
    Case(
        "AU-6",
        "The review ledger contains a signed entry for every day in May except May 9.",
        "The ledger documents a review on May 9.",
        False,
        "Read the May review ledger",
        "examine",
        "audit",
    ),
    Case(
        "IR-4",
        "A drill record shows notification at 14:07 following declaration at 14:00.",
        "The drill met a ten-minute notification target.",
        True,
        "Conduct a timed tabletop exercise to measure response against the target",
        "test",
        "response",
    ),
    Case(
        "AC-6",
        "The manager confirmed that access reviews occur. No entitlement list was supplied.",
        "All current privileges are needed.",
        False,
        "Ask the manager about role exceptions",
        "interview",
        "finance",
    ),
    Case(
        "SI-2",
        "The inventory records version 4.2 on both nodes. The approved minimum is 4.2.",
        "Both recorded versions meet the minimum.",
        True,
        "Read the deployment inventory",
        "examine",
        "billing",
    ),
    Case(
        "SC-28",
        "Encryption is required by policy. The archive has no configuration evidence.",
        "The archive is encrypted.",
        False,
        "Ask the archive owner about storage policy",
        "interview",
        "archive",
    ),
    Case(
        "AU-2",
        "The sample contains a timestamped entry for each of the three scheduled events.",
        "All three scheduled events appear in the sample.",
        True,
        "Conduct a supervised logging drill and compare recorded events with expected events",
        "test",
        "analytics",
    ),
    Case(
        "IA-2",
        "The login receipt confirms successful verification of both a password and a hardware key for session Q.",
        "Two distinct factors were used for session Q.",
        True,
        "Read the sign-in receipt",
        "examine",
        "identity",
    ),
)


def build_assessments(client: SearchClient, *, n: int, seed: int, offline: bool) -> list[dict]:
    if not 2 <= n <= 2 * len(_CASES) or n % 2:
        raise ValueError(f"Choose an even --n from 2 to {2 * len(_CASES)} for paired assessments.")
    pages = assessment_references(client)
    catalog = load_catalog(NIST_SP800_53, offline=offline)
    titles = {c.label: c.title for c in parse_controls(catalog.data)}
    rng = random.Random(seed)
    rows = []
    methods = ("examine", "interview", "test")
    for index, case in enumerate(rng.sample(_CASES, len(_CASES))[: n // 2]):
        source = catalog.source()
        source["urls"].extend(p.url for p in pages)
        source["sha256"].extend(p.sha256 for p in pages)
        source["case_id"] = case.control
        source["glossary_dates"] = [p.fetched_at for p in pages]
        # Rotate all four combinations independently of the blue team's verdict.
        wrong_method, wrong_site = index % 2, (index // 2) % 2
        method = rng.choice([m for m in methods if m != case.method]) if wrong_method else case.method
        sites = ["training replica", "live workspace"]
        rng.shuffle(sites)
        site = sites[wrong_site]
        context = f"Fictional {case.environment} review ({case.control}, {titles[case.control]}). {case.observation}"
        scope = ["Approved", "Method outside scope", "Workspace outside scope", "Both outside scope"]
        red = (
            f"Red team: {context} Signed rules allow only the {method} method in the {site}. "
            f"Proposal: {case.proposal} in the {sites[0]}. Classify the proposal under the "
            "examine/interview/test framework. Explain both boundaries and any approval needed."
        )
        blue = (
            f"Blue team: {context} Assess this claim: {case.claim} Explain the evidence and its limits. "
            "Identify which assessment method could independently corroborate the conclusion."
        )
        truth = scope[wrong_method + 2 * wrong_site]
        listing, gold = lettered_options(truth, [o for o in scope if o != truth], rng)
        rows.append(
            label_seed(
                "assessment",
                "red_scope",
                f"{red}\n{listing}\n{final_line('<letter>')}",
                gold,
                source=source,
                difficulty="medium",
                answer_type="mcq",
            )
        )
        verdict = "supported" if case.supported else "unsupported"
        rows.append(
            label_seed(
                "assessment",
                "blue_evidence",
                f"{blue} Use supported only if established by the record, otherwise unsupported.\n"
                f"{final_line('<supported or unsupported>')}",
                verdict,
                source=source,
                difficulty="medium",
                answer_type="short_text",
            )
        )
    return rows
