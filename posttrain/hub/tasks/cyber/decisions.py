"""Deterministic, evaluation-only defensive decisions with synthetic records."""

import random

from datasets import Dataset, DatasetDict


def access(rng):
    """Choose the only valid request under a scoped, time-limited grant."""
    now = rng.randrange(9, 20)
    tenant, other = rng.sample(["Atlas", "River", "Oak", "Delta"], 2)
    action = rng.choice(["read", "write"])
    rules = (
        f"At {now}:00 UTC, which request to {action} a {tenant} record is authorized? "
        "Editors can read and write. Readers can only read. Guests have no access. Grant scope must match the record tenant or be global. "
        "A grant is active from its start hour inclusive to its end hour exclusive, in UTC. "
        "Suspension overrides every grant. Each row is a separate user with one grant."
    )
    records = []
    for field in [None, *rng.sample(["role", "scope", "early", "expired", "suspended"], 3)]:
        grant = "editor" if action == "write" else rng.choice(["reader", "editor"])
        scope = rng.choice([tenant, "global"])
        start, end = rng.randrange(6, now + 1), rng.randrange(now + 2, 24)
        status = "active"
        if field == "role":
            grant = "reader" if action == "write" else "guest"
        elif field == "scope":
            scope = other
        elif field == "early":
            start = now + 1
        elif field == "expired":
            start, end = now - 2, now
        elif field == "suspended":
            status = "suspended"
        records.append(f"{grant} | scope {scope} | {start}:00 to {end}:00 | {status}")
    return rules, records


def patch(rng):
    """Order overdue work using the local service-level policy."""
    critical, high = rng.sample([12, 24, 36, 48], 2)
    critical, high = sorted((critical, high))
    rules = (
        "Which ticket should the response team handle first? Ignore tickets with a valid exception. "
        f"Critical patches are due after {critical} hours and high patches after {high} hours. "
        "Halve the allowed time for public services. Choose the most hours overdue, regardless of severity."
    )
    records = []
    for late in rng.sample(range(1, 25), 4):
        severity = rng.choice(["critical", "high"])
        exposure = rng.choice(["public", "internal"])
        due = critical if severity == "critical" else high
        if exposure == "public":
            due //= 2
        records.append((late, f"{severity} | {exposure} | open {due + late} hours"))
    records.sort(reverse=True)
    _, exception = records.pop(rng.randrange(3))
    return rules, [text + " | no exception" for _, text in records] + [exception + " | valid exception"]


def recovery(rng):
    """Find the newest restorable snapshot across two independent chains."""
    cutoff = rng.randrange(12, 22)
    rules = (
        f"Data corruption began at {cutoff}:00 UTC. Which snapshot restores the latest safe state? "
        "Use only snapshots strictly before corruption. Each chain starts with an independent full backup. "
        "An incremental requires every earlier snapshot in its chain. Every required checksum must pass. "
        "All times are UTC on the same day.\n"
    )
    times = sorted(rng.sample(range(1, cutoff), 5) + [rng.randrange(cutoff, 24)])
    indices = sorted(rng.sample(range(1, 5), 2))
    chains = [[0, *indices], [i for i in range(6) if i not in (0, *indices)]]
    rng.shuffle(chains)
    broken = rng.choice(range(5))
    labels = rng.sample(range(100, 999), 6)
    usable = []
    for chain in chains:
        valid = True
        parts = []
        for i in chain:
            valid = valid and i != broken and times[i] < cutoff
            if valid:
                usable.append(i)
            parts.append(f"{labels[i]} at {times[i]}:00 ({'fail' if i == broken else 'pass'})")
        rules += "Full then incrementals: " + " -> ".join(parts) + "\n"
    best = max(usable)
    rest = [i for i in range(6) if i != best]
    return rules, [str(labels[i]) for i in (best, *rng.sample(rest, 3))]


def cases(scenario, **_):
    """Balance answer positions in each block of four, including small pilot prefixes."""
    build = {"access": access, "patch": patch, "recovery": recovery}[scenario]
    rng = random.Random(f"cyber-decisions-v1-{scenario}")
    rows = []
    for _block in range(25):
        for target in rng.sample(range(4), 4):
            question, choices = build(rng)
            correct, distractors = choices[0], choices[1:]
            rng.shuffle(distractors)
            distractors.insert(target, correct)
            options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", distractors, strict=True))
            rows.append({"question": f"{question}\n{options}\nAnswer:", "answer": target})
    return DatasetDict(test=Dataset.from_list(rows))
