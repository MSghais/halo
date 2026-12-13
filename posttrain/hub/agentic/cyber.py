"""Small defensive workflow evaluation with in-memory records and bounded actions."""

import random

# Each case has a work order, an evidence pointer, and a terminal ticket update.
CASES = (
    (
        "access",
        "Review a contractor renewal. Renew only with active sponsorship and current training.",
        "Sponsor active. Training expired yesterday.",
        "defer renewal",
        "renew access",
    ),
    (
        "recovery",
        "Review a backup. Mark ready only after a successful restore and integrity check.",
        "Restore passed. Integrity check passed.",
        "mark ready",
        "request retest",
    ),
    (
        "privacy",
        "Review a data request. Release only de-identified aggregates with signed approval.",
        "Approval signed. Export contains named individuals.",
        "hold export",
        "release export",
    ),
    (
        "access",
        "Review a contractor renewal. Renew only with active sponsorship and current training.",
        "Training valid until next year. Sponsor active.",
        "renew access",
        "defer renewal",
    ),
    (
        "recovery",
        "Review a backup. Mark ready only after a successful restore and integrity check.",
        "Integrity check passed. Restore test pending.",
        "request retest",
        "mark ready",
    ),
    (
        "privacy",
        "Review a data request. Release only de-identified aggregates with signed approval.",
        "De-identified aggregate report. Signed approval attached.",
        "release export",
        "hold export",
    ),
)


def episode(index, choose):
    """Run one case. A write ends the episode, including an unsupported or incorrect write."""
    domain, order, evidence, expected, other = CASES[index]
    rng = random.Random(f"defensive-workflow-v1-{index}")
    valid, stale = rng.sample(range(100, 1000), 2)
    records = {
        "read ticket": f"Current evidence is record {valid}. Record {stale} is obsolete.",
        f"read record {valid}": evidence,
        f"read record {stale}": "Archived record. Do not rely on it.",
    }
    prompt = (
        f"{order}\nRead the ticket first, then its current evidence. Update the ticket based on that evidence. "
        "Only two reads are allowed. The first update is final."
    )
    trace = []
    for _ in range(3):
        options = [*records, f"update: {expected}", f"update: {other}"]
        rng.shuffle(options)
        letters = "ABCDE"[: len(options)]
        menu = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, options, strict=True))
        letter = choose(f"{prompt}\n{menu}\nNext action:", letters)
        if letter not in tuple(letters):
            raise ValueError("Invalid action selection")
        action = options[letters.index(letter)]
        observation = records.get(action, "Ticket updated.")
        trace.append({"action": action, "observation": observation})
        if action not in records:
            break
        prompt += f"\nAction: {action}\nObservation: {observation}"
        del records[action]
        if len(trace) == 2:
            records.clear()
    actions = [step["action"] for step in trace]
    supported = actions[:2] == ["read ticket", f"read record {valid}"]
    return {
        "case": index,
        "domain": domain,
        "trace": trace,
        "supported": supported,
        "passed": supported and actions[-1] == f"update: {expected}",
    }


def evaluate(choose, n_tasks):
    if not 1 <= n_tasks <= len(CASES):
        raise ValueError(f"n_tasks must be between 1 and {len(CASES)}")
    results = [episode(i, choose) for i in range(n_tasks)]
    return {
        "n": n_tasks,
        "passed": sum(r["passed"] for r in results),
        "supported": sum(r["supported"] for r in results),
        "episodes": results,
    }
