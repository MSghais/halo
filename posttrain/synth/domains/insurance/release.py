"""Recheck grounded messages and the insurance behavior mix before a Hub upload."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from posttrain.datasets.fr_regulated.build_examples import make_messages
from posttrain.datasets.fr_regulated.verify import check_row
from posttrain.synth.check import check_refuse_or_abstain
from posttrain.synth.claims import verify_claims_against_span
from posttrain.synth.export import group_by_id
from posttrain.synth.merge import user_fingerprint


def validate_insurance_release(train: Sequence[dict], sidecar: Sequence[Mapping[str, Any]]) -> None:
    """Require supported answers in at least half the rows and cap refusals at one quarter."""
    attempts = group_by_id(sidecar)
    counts = Counter()
    seen = set()
    for index, row in enumerate(train):
        rid = row.get("id")
        errors = check_row(row, index, "insurance")
        if errors or row["domain"] != "insurance" or row["split"] != "train":
            raise ValueError(f"{rid}: invalid insurance row {errors}")
        fingerprint = user_fingerprint(row)
        if fingerprint in seen:
            raise ValueError(f"{rid}: duplicate insurance prompt")
        seen.add(fingerprint)
        label = row["label_type"]
        answer = row["messages"][-1]["content"]
        for attempt in attempts.get(rid, []):
            check = attempt.get("check") or {}
            verdict = check.get("label") or {}
            if (
                attempt.get("kept") and check.get("ok") and verdict.get("ok")
                and verdict.get("behavior") == label == attempt.get("label_type")
                and attempt.get("support_span") == row["support_span"]
                and [attempt.get("citation_id")] == row["citation_ids"]
                and make_messages(attempt.get("excerpt"), attempt.get("persona"),
                                  attempt.get("question"), attempt.get("assistant")) == row["messages"]
            ):
                break
        else:
            raise ValueError(f"{rid}: missing matching insurance label evidence")
        if not check_refuse_or_abstain(answer, label)["ok"]:
            raise ValueError(f"{rid}: wrong insurance response behavior")
        if label == "answer" and not verify_claims_against_span(
            assistant=answer, support_span=row["support_span"]
        )["ok"]:
            raise ValueError(f"{rid}: unsupported insurance claim")
        counts[label] += 1
    refusals = counts["refuse_decision"] + counts["refuse_pii"]
    if counts["answer"] * 2 < len(train) or refusals * 4 > len(train):
        raise ValueError(f"Insurance needs at least 50% answers and at most 25% refusals, got {dict(counts)}")
