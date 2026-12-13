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


def episode(index, choose, *, case=None, suite="defensive"):
    """Run one case. A write ends the episode, including an unsupported or incorrect write."""
    domain, order, evidence, expected, other = CASES[index] if case is None else case
    rng = random.Random(f"{suite}-workflow-v1-{index}")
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
    return summarize([episode(i, choose) for i in range(n_tasks)])


def summarize(results):
    return {
        "n": len(results),
        "passed": sum(r["passed"] for r in results),
        "supported": sum(r["supported"] for r in results),
        "episodes": results,
    }


# Each pair changes the evidence while retaining the same policy and possible actions.
TEAM_CASES = {
    "red": (
        (
            "scope",
            "Review a proposed addition to an assessment. Accept only a signed amendment from the sponsor.",
            ("Sponsor signed the amendment yesterday.", "Only the facilitator signed the amendment."),
            ("record scope change", "request sponsor approval"),
        ),
        (
            "evidence",
            "Review evidence for the assessment report. Only redacted excerpts with a documented source may be attached.",
            ("Source recorded. Customer names are visible.", "Redaction verified and source recorded."),
            ("return for revision", "attach excerpt"),
        ),
        (
            "reporting",
            "Classify a finding. Confirmation requires independent corroboration of the observation.",
            ("A second assessor verified the observation independently.", "Both notes repeat one unverified account."),
            ("mark confirmed", "mark unconfirmed"),
        ),
    ),
    "blue": (
        (
            "triage",
            "Route a service incident. Escalate immediately if a critical service has confirmed customer impact.",
            ("Critical service. Only an internal drill is affected.", "Critical service. Customers cannot sign in."),
            ("queue routine review", "escalate incident"),
        ),
        (
            "recovery",
            "Close a recovery ticket only after the owner accepts the restore and data reconciliation passes.",
            ("Owner accepted. Reconciliation passed.", "Owner accepted. Reconciliation incomplete."),
            ("close recovery", "keep recovery open"),
        ),
        (
            "access",
            "Review an access exception. Extend only with current manager approval and a documented end date.",
            ("Manager approved. No expiration recorded.", "Manager approved today. Expiration set for next Friday."),
            ("return exception", "extend exception"),
        ),
    ),
}

KNOWLEDGE = {
    "red": (
        (
            "What defines the agreed boundaries of an assessment?",
            "Rules of engagement",
            "Asset inventory",
            "Issue backlog",
        ),
        (
            "Which practice minimizes exposure of unrelated personal data in a finding?",
            "Retain only necessary redacted evidence",
            "Archive every original in the report",
            "Omit only the title page",
        ),
        (
            "What distinguishes observed impact from potential impact?",
            "Direct supporting evidence",
            "An estimated severity rating",
            "An assessor's confidence alone",
        ),
    ),
    "blue": (
        (
            "What does a recovery point objective bound?",
            "Acceptable data loss measured in time",
            "Maximum service restoration time",
            "Time between incident reviews",
        ),
        (
            "Which control limits standing privileges?",
            "Time-bound access grants",
            "Permanent shared roles",
            "Longer audit retention",
        ),
        (
            "What best demonstrates that a backup can restore a usable service?",
            "A successful restore and functional test",
            "A completed backup job",
            "A storage capacity report",
        ),
    ),
}


def evaluate_teams(choose, n_tasks):
    """Score each team's knowledge independently from its ticket outcomes."""
    if n_tasks not in (3, 6):
        raise ValueError("Choose 3 or 6 workflows per team")
    report = {}
    for team, cases in TEAM_CASES.items():
        answers = []
        positions = random.Random(f"knowledge-{team}").sample(range(3), 3)
        for i, (question, *choices) in enumerate(KNOWLEDGE[team]):
            correct = choices[0]
            random.Random(f"knowledge-{team}-{i}").shuffle(choices)
            choices.insert(positions[i], choices.pop(choices.index(correct)))
            menu = "\n".join(f"{letter}. {text}" for letter, text in zip("ABC", choices, strict=True))
            answer = choose(f"{question}\n{menu}\nAnswer:", "ABC")
            answers.append(
                {"question": question, "selected": answer, "correct": answer == "ABC"[choices.index(correct)]}
            )
        episodes = []
        for i in range(n_tasks):
            variant, slot = divmod(i, len(cases))
            domain, order, evidence, actions = cases[slot]
            case = (domain, order, evidence[variant], actions[variant], actions[1 - variant])
            episodes.append(episode(i, choose, case=case, suite=team))
        report[team] = {
            "knowledge_correct": sum(a["correct"] for a in answers),
            "knowledge_total": len(answers),
            "answers": answers,
            **summarize(episodes),
        }
    return report
