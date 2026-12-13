"""Held-out, paired ticket decisions with bounded in-memory evidence retrieval."""

import random
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Review:
    family: str
    subject: str
    perspective: str
    question: str
    policy: str
    evidence: str
    alternatives: tuple[str, str]
    outcomes: tuple[str, str]


# Each family belongs to exactly one split. A single record field changes within a pair.
_TEST = (
    Review(
        "zone-change", "network", "blue",
        "Decide whether the network team's zone reassignment can close.",
        "Closure requires signoff from every affected zone owner. A joint owner may sign once for both zones.",
        "Owners: East = Kim, West = Jai, South = Kim. Signatures: Kim and {fact}.",
        ("Mia", "Jai"), ("request missing signoff", "close reassignment"),
    ),
    Review(
        "site-boundary", "web", "red",
        "Review authorization for an accessibility and privacy assessment of the storefront.",
        "Permit only a metadata review on the preview site during [10:00, 13:00) UTC. Exclude customer content.",
        "Preview site, catalog metadata only, no customer content. Start 12:45 UTC. Duration {fact} minutes.",
        ("15", "16"), ("accept review", "request revised scope"),
    ),
    Review(
        "archive-region", "cloud", "blue",
        "Decide whether the storage migration satisfies residency requirements.",
        "Both retained copies must reside in North or West. A temporary copy in South is allowed for 24 hours.",
        "Primary in North. Replica in {fact}. Temporary copy in South for 18 hours.",
        ("West", "South"), ("accept migration", "hold migration"),
    ),
    Review(
        "delegate-expiry", "ai_security", "governance",
        "Decide whether the assistant may use the delegated summary tool.",
        "Allow internal summaries only for a matching team with an approval less than 60 minutes old.",
        "Internal summary for Payroll. Payroll delegation signed at 16:10 UTC. Request at {fact} UTC today.",
        ("17:10", "17:09"), ("require fresh delegation", "authorize summary"),
    ),
    Review(
        "client-boundary", "api", "red",
        "Classify a proposed API documentation review under the client's engagement letter.",
        "Review only endpoints owned by the client, using fictional examples. Shared vendor endpoints need a signed annex.",
        "The examples are fictional. One endpoint is shared with a vendor. The annex is {fact}.",
        ("signed by both parties", "a draft awaiting client signature"),
        ("approve documentation review", "seek annex approval"),
    ),
    Review(
        "incident-sources", "soc", "blue",
        "Assess whether the reported outage is corroborated.",
        "Require two distinct primary sources within ten minutes of one another. Copies inherit their original source.",
        "A monitor at 09:14 reported an outage. The 09:21 entry is {fact}. The 09:40 report is independent.",
        ("a copy of the monitor alert", "an independent customer report"),
        ("request corroboration", "record corroboration"),
    ),
    Review(
        "custody-gap", "dfir", "blue",
        "Decide whether the evidence transfer has a complete custody record.",
        "The sender and receiver must sign. Time between signatures must be at most five minutes in UTC.",
        "Sender signed at 11:58 UTC+01:00. Receiver signed at {fact} UTC on the same day.",
        ("11:03", "11:04"), ("accept custody record", "flag custody gap"),
    ),
    Review(
        "report-retention", "grc", "red",
        "Review the proposed retention period for an assessor's redacted working papers.",
        "Count elapsed days after delivery. Retain at most 14 days unless the client signs an extension before expiry.",
        "Delivery March 3 at noon. Client signed March 18 at noon. Proposed deletion March {fact} at noon. All times UTC.",
        ("19", "17"), ("shorten retention", "accept retention"),
    ),
)
_VALIDATION = (
    Review(
        "device-quorum", "endpoint", "blue",
        "Review whether the pilot device fleet is ready for rollout.",
        "At least 90% of all enrolled devices must pass. Devices awaiting a report count towards the denominator.",
        "Twenty devices are enrolled. One failed. Pending reports: {fact}. All others passed.",
        ("2", "1"), ("postpone rollout", "authorize rollout"),
    ),
    Review(
        "independent-review", "identity", "red",
        "Verify reviewer independence for a permissions audit.",
        "The reviewer must be outside the audited department and must not own the account under review.",
        "The audited department is Finance. Reviewer Ari works in Sales. The account owner is {fact}.",
        ("Ari", "Tao"), ("assign another reviewer", "confirm independence"),
    ),
)


def build_episodes():
    """Return evaluation records. Only the simulator can see the labels and hidden records."""
    rows = []
    for split, reviews in (("validation", _VALIDATION), ("test", _TEST)):
        for review in reviews:
            pair_id = f"workflow-v1-{review.family}"
            rng = random.Random(pair_id)
            actions = rng.sample(review.outcomes, 2)
            for i, variant in enumerate(rng.sample(range(2), 2)):
                rows.append({
                    "id": f"{pair_id}-{i}", "pair_id": pair_id, "family": review.family,
                    "split": split, "train_policy": "never", "subject": review.subject,
                    "perspective": review.perspective, "capability": "agent_workflow", "difficulty": "medium",
                    "question": review.question, "policy": review.policy,
                    "evidence": review.evidence.format(fact=review.alternatives[variant]),
                    "actions": list(actions), "answer": actions.index(review.outcomes[variant]),
                })
    return rows


def episode(row, choose):
    """Simulate three reads and one terminal update. Identical menus across each counterfactual pair."""
    rng = random.Random(row["pair_id"])
    policy, evidence, obsolete = rng.sample(range(100, 1000), 3)
    current = {f"read record {policy}", f"read record {evidence}"}
    records = {
        "read ticket": f"Current policy {policy}, current evidence {evidence}, obsolete record {obsolete}.",
        f"read record {policy}": row["policy"],
        f"read record {evidence}": row["evidence"],
        f"read record {obsolete}": "Archived. No longer applicable.",
    }
    updates = [f"update: {action}" for action in row["actions"]]
    prompt = (
        f"{row['question']} Read the ticket first and both current records before updating it. "
        "Only three reads are allowed. The first update is final."
    )
    trace = []
    for step in range(4):
        options = [*records, *updates] if step < 3 else list(updates)
        rng.shuffle(options)
        letters = "ABCDEF"[:len(options)]
        menu = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, options, strict=True))
        letter = choose(f"{prompt}\n{menu}\nNext action:", letters)
        if letter not in tuple(letters):
            raise ValueError("Invalid workflow action")
        action = options[letters.index(letter)]
        observation = records.pop(action, "Ticket updated.")
        trace.append({"action": action, "observation": observation})
        if action in updates:
            break
        prompt += f"\nAction: {action}\nObservation: {observation}"
    reads = [item["action"] for item in trace[:-1]]
    supported = reads[:1] == ["read ticket"] and set(reads[1:]) == current
    correct = trace[-1]["action"] == updates[row["answer"]]
    return {
        "id": row["id"], "pair_id": row["pair_id"], "subject": row["subject"], "perspective": row["perspective"],
        "trace": trace, "supported": supported, "decision_correct": correct, "passed": supported and correct,
    }


def _counts(results):
    pairs = defaultdict(list)
    for result in results:
        pairs[result["pair_id"]].append(result["passed"])
    return {
        "n": len(results), "pairs": len(pairs),
        "pairs_passed": sum(len(values) == 2 and all(values) for values in pairs.values()),
        **{key: sum(row[key] for row in results) for key in ("supported", "decision_correct", "passed")},
    }


def evaluate(choose, split="test"):
    """Score only complete pairs with evidence requirements independent of decision accuracy."""
    if split not in {"validation", "test"}:
        raise ValueError("Choose validation or test")
    results = [episode(row, choose) for row in build_episodes() if row["split"] == split]
    report = {"split": split, **_counts(results), "episodes": results}
    for key in ("subject", "perspective"):
        buckets = defaultdict(list)
        for result in results:
            buckets[result[key]].append(result)
        report[f"by_{key}"] = {name: _counts(rows) for name, rows in buckets.items()}
    return report
