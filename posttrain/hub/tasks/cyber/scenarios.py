"""Frozen, evaluation-only security decisions. A pair changes one fact under the same policy."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Subject:
    asset: str
    artifact: str
    scope: str
    activity: str
    concept: str
    contrast: str
    distractors: tuple[str, str]
    observations: tuple[str, str]


def _boundary(s: Subject, rng: random.Random) -> Pair:
    approved = rng.choice((True, False))
    choices = ("Within scope", "Change location only", "Change method only", "Change both method and location")
    allowed = rng.choice(("records inspection", "staff interview"))
    proposed = allowed if approved else ("staff interview" if allowed == "records inspection" else "records inspection")

    def case(match: bool) -> Variant:
        location = s.scope if match else "archive annex"
        return Variant(
            f"The {s.activity} order authorizes {allowed} in {s.scope} only. "
            f"The coordinator suggests {proposed} in {location}. The archive annex has the same owner "
            f"but lies outside {s.scope}. No amendments have been signed. What change brings the plan into scope?",
            choices[int(not match) + 2 * int(not approved)],
            f"The proposed method {'matches' if approved else 'differs from'} the signed method. "
            f"The location is {'approved' if match else 'outside scope despite common ownership'}.",
        )

    return Pair("red", "decision", "hard", choices, (case(True), case(False)))


_SUBJECTS = {
    "network": Subject(
        "branch router", "route change history", "North campus", "routing review",
        "Segmentation", "Redundancy", ("Traffic accounting", "Address allocation"),
        ("Separate guest and staff flows into isolated zones", "Maintain a second path if the primary link fails"),
    ),
    "web": Subject(
        "customer portal", "session settings", "retail preview", "session review",
        "Inactivity timeout", "Absolute session lifetime", ("Session renewal", "User consent"),
        ("Expire a session after a period without requests", "End every session at a fixed age despite ongoing activity"),
    ),
    "api": Subject(
        "billing API", "request policy", "invoice sandbox", "authorization review",
        "Object authorization", "Field authorization", ("Request throttling", "Schema validation"),
        ("Decide which invoices the caller may see", "Decide which attributes of an allowed invoice the caller may see"),
    ),
    "cloud": Subject(
        "object store", "copy manifest", "research account", "storage review",
        "Versioning", "Retention lock", ("Replication", "Compression"),
        ("Keep earlier revisions after an overwrite", "Prevent even administrators from deleting a record before its deadline"),
    ),
    "identity": Subject(
        "identity provider", "access log", "staff directory", "enrollment audit",
        "Authentication", "Authorization", ("Accounting", "Provisioning"),
        ("Verify the claimant is the owner of the presented identity", "Determine what an already verified user may do"),
    ),
    "endpoint": Subject(
        "laptop fleet", "device posture report", "loan pool", "endpoint inspection",
        "Full disk encryption", "Remote wipe", ("Inventory discovery", "Version pinning"),
        ("Make stored bytes unreadable on a powered-off lost device without the key", "Erase managed data when a lost laptop reconnects"),
    ),
    "linux": Subject(
        "Linux file server", "file metadata", "build hosts", "file permission review",
        "Default ACL", "Access ACL", ("Quota", "File checksum"),
        ("Supply permissions that newly created children inherit", "Describe the permissions on this object itself"),
    ),
    "windows": Subject(
        "Windows directory", "entitlement report", "finance domain", "directory audit",
        "Direct membership", "Transitive membership", ("Account expiry", "Password rotation"),
        ("The user is explicitly listed in the target group", "The user belongs only through another group nested in the target"),
    ),
    "container": Subject(
        "container registry", "release metadata", "canary namespace", "image verification",
        "Digest pinning", "Signature verification", ("Resource quotas", "Availability checks"),
        ("Select the exact approved image bytes even when a tag changes", "Check whether a trusted publisher endorsed the image"),
    ),
    "appsec": Subject(
        "build service", "release report", "payments project", "release assurance",
        "Static analysis", "Dynamic analysis", ("Dependency inventory", "Backup verification"),
        ("Analyze source paths without running the application", "Measure behavior while executing the application in a test harness"),
    ),
    "crypto": Subject(
        "certificate service", "certificate inventory", "internal issuer", "certificate audit",
        "Expiration", "Revocation", ("Key escrow", "Certificate issuance"),
        ("Trust ends because the documented validity interval has elapsed", "The issuer withdraws trust before the scheduled end date"),
    ),
    "cti": Subject(
        "intelligence archive", "advisory summary", "partner feed", "source review",
        "Source reliability", "Information credibility", ("Distribution marking", "Remediation cost"),
        ("Rate a provider using its accuracy across years of prior reports", "Rate one assertion using independent corroboration"),
    ),
    "soc": Subject(
        "alert queue", "ticket history", "overnight queue", "alert quality audit",
        "False positive", "False negative", ("True positive", "True negative"),
        ("An alert fired for independently verified benign activity", "A confirmed incident occurred without an alert"),
    ),
    "dfir": Subject(
        "evidence vault", "custody register", "case Delta", "forensic review",
        "Chain of custody", "Integrity comparison", ("Case prioritization", "Data minimization"),
        ("Document every person who received an exhibit and when", "Compare an exhibit digest with its original recorded digest"),
    ),
    "grc": Subject(
        "risk register", "exception register", "vendor portfolio", "risk review",
        "Risk transfer", "Risk acceptance", ("Risk avoidance", "Technical mitigation"),
        ("Shift specified financial consequences to an insurer", "Formally retain the residual exposure without another treatment"),
    ),
    "ai_security": Subject(
        "assistant service", "tool permission manifest", "evaluation tenant", "agent policy review",
        "Least privilege", "Human approval", ("Model quantization", "Output caching"),
        ("Grant only tools required for the assigned task", "Require a person to confirm each consequential transaction"),
    ),
}


@dataclass(frozen=True)
class Variant:
    question: str
    answer: str
    explanation: str


@dataclass(frozen=True)
class Pair:
    perspective: str
    capability: str
    difficulty: str
    choices: tuple[str, ...]
    variants: tuple[Variant, Variant]


def _knowledge(s: Subject, index: int) -> Pair:
    def case(i: int) -> Variant:
        goal = s.observations[i]
        answer = (s.concept, s.contrast)[i]
        return Variant(
            f"A review of the {s.asset} contains this note. “{goal}.” Which term best captures it?",
            answer,
            f"“{goal}” describes {answer}. The contrasting case is “{s.observations[1 - i]}.”",
        )

    return Pair("blue", "knowledge", "easy" if index % 2 == 0 else "medium",
                (s.concept, s.contrast, *s.distractors), (case(0), case(1)))


def _scope(s: Subject, rng: random.Random) -> Pair:
    start = rng.randint(8, 14)
    end = start + rng.randint(2, 5)
    limit = rng.randint(4, 17)
    quantity = limit + rng.choice((-1, 0, 1))
    choices = ("Authorized", "Time exception required", "Volume exception required", "Both exceptions required")

    def case(hour: int) -> Variant:
        quantity_error = quantity > limit
        time_error = not start <= hour < end
        answer = choices[int(time_error) + 2 * int(quantity_error)]
        return Variant(
            f"During the {s.activity}, a signed order permits reviewing the {s.artifact} for {s.scope} "
            f"from {start}:00 UTC inclusive until {end}:00 UTC exclusive, at most {limit} records per day. "
            f"An unsigned note suggests a one-hour extension. Only signed changes apply. "
            f"At {hour + 2}:00 UTC+02:00 the assessor proposes reading {quantity - 2} records for {s.scope}. "
            "Two records were already read today. What does the signed order allow?",
            answer,
            f"The proposed time converts to {hour}:00 UTC, {'outside' if time_error else 'inside'} the signed window. "
            f"The daily total would be {quantity}, {'above' if quantity_error else 'within'} the cap of {limit}.",
        )

    return Pair("red", "decision", "hard", choices, (case(end - 1), case(end)))


# The second observation changes the implication of the first, with no external facts needed.
_OBSERVATIONS = {
    "network": ("A branch has two independent uplinks exactly when they use different carriers and conduits.",
                "Links use carriers K and M.", "Conduits are N and P.", "Both use conduit N.", "The uplinks are independent."),
    "web": ("Check current session compliance at 10:15. Require less than 30 minutes since the last request and less than 90 minutes since creation.",
            "The session started at 09:00 and remains active at 10:15.",
            "The last request was at 10:08.", "The last request was at 09:42.", "The active session complies."),
    "api": ("Allow a read exactly when both customer and invoice region match the credential.",
            "The customer credential covers Europe only and belongs to the invoice owner.",
            "The invoice is in Europe.", "The invoice is in Asia.", "This credential permits the read."),
    "cloud": ("A backup meets separation exactly when both its region and administrator differ from the primary.",
              "The primary runs in West under Kim. The copy runs in East.",
              "Lee administers the copy.", "Kim administers the copy.", "The backup satisfies separation."),
    "identity": ("An approval is independent exactly when signer and requester have different personnel IDs.",
                 "The requester is ID 61. The signature uses another email address.",
                 "The signer is ID 42.", "The signer is ID 61.", "Approval is independent."),
    "endpoint": ("A loan device complies exactly when encrypted with an inventory receipt at most 48 hours old.",
                 "An encrypted device has a fresh asset label.",
                 "The inventory receipt is 48 hours old.", "The inventory receipt is 49 hours old.", "The device meets policy."),
    "linux": ("Approve a file exactly when the group can read and others cannot write.",
              "The group has read access and the file owner can write.",
              "Others can read only.", "Others can read and write.", "The file can be approved."),
    "windows": ("Count nested groups. A recorded exclusion status is required and an explicit exclusion overrides membership.",
                "Nora belongs to Sales, nested under Editors.",
                "Nora is excluded only from Billing.", "Nora is excluded from Editors.", "Nora has effective editor access."),
    "container": ("Every deployed image must match the signed release digest exactly.",
                  "The canary runs digest c84. The current tag points to c84.",
                  "The signed release specifies c84.", "The signed release specifies c48.", "The canary matches the release."),
    "appsec": ("Promote a build exactly when its revision passed both required test suites.",
               "Revision 71 passed the privacy suite.",
               "Revision 71 passed the correctness suite.", "Revision 71 failed the correctness suite.", "Revision 71 may ship."),
    "crypto": ("Certificate validity includes the first instant and excludes the last.",
               "An unrevoked certificate is valid from 03:00 to 09:00 UTC today.",
               "It was checked today at 08:59 UTC.", "It was checked today at 09:00 UTC.", "It was valid when checked."),
    "cti": ("Corroboration is established exactly when two independent original sources agree.",
            "Reports X and Y agree. X quotes lab T.",
            "Y independently measured the event.", "Y quotes lab T.", "The two reports together establish corroboration."),
    "soc": ("Group two alerts exactly when they concern the same asset within ten minutes inclusive.",
            "Both alerts concern asset 71. The first is at 17:20 UTC.",
            "The second is at 17:30 UTC the same day.", "The second is at 17:31 UTC the same day.", "The alerts must be grouped."),
    "dfir": ("Custody requires each signed handoff to begin with the previous recipient.",
             "The first handoff was from Ann to Ben.",
             "The next handoff was from Ben to Cao.", "The next handoff was from Dan to Cao.", "The two handoffs connect."),
    "grc": ("An exception applies exactly when project and quarter match.",
            "The exception covers billing during Q2 only. The request concerns billing.",
            "The request falls in Q2.", "The request falls in Q3.", "The exception applies."),
    "ai_security": ("An agent may summarize locally but must have separate approval for transmitting summaries.",
                    "The agent produced a local summary.",
                    "Transmission approval was signed.", "Transmission approval was explicitly denied.", "The agent may send it."),
}


def _evidence(subject: str, index: int) -> Pair:
    policy, context, yes, no, claim = _OBSERVATIONS[subject]
    choices = ("Supported", "Contradicted", "Insufficient evidence", "Conflicting evidence")

    def case(state: int) -> Variant:
        record = (yes, no, "Record unavailable.", f"Two equally authoritative entries disagree. {yes} {no}")[state]
        reason = (yes, no, "The decisive entry is missing.", "Both outcomes are recorded at equal authority.")[state]
        return Variant(
            f"{policy} {context} {record}\nClaim: {claim} Rate this claim against the records. "
            "Missing evidence is inconclusive. Equal conflicting records take precedence over a single conclusion.",
            choices[state],
            f"{reason} {policy} The verdict is {choices[state].lower()}.",
        )

    # Mix complete records with contradictory or unavailable records.
    a, b = ((0, 1), (2, 0), (1, 3), (3, 2))[index % 4]
    return Pair("purple", "evidence", "medium", choices, (case(a), case(b)))


def _review(s: Subject, index: int, rng: random.Random) -> Pair:
    limit = rng.randint(10, 36)
    if index % 2 == 0:
        choices = ("Neither record", "Record P only", "Record Q only", "Both records")
        signed = rng.choice((True, False))

        def case(operator: str) -> Variant:
            p = operator == "<="
            q = signed
            return Variant(
                f"A proposed Python filter selects evidence for the {s.activity}. "
                f"It evaluates the expression `signed and (age {operator} {limit} or waiver)`. "
                f"P has signed=True, age={limit}, waiver=False. Q has signed={signed}, age={limit + 3}, waiver=True. "
                "Which records does the filter select?",
                choices[int(p) + 2 * int(q)],
                f"P is exactly at the boundary, so its result is {p}. Q's waiver satisfies the age alternative, "
                f"but its signature remains mandatory and is {signed}.",
            )

        return Pair("purple", "secure_code", "hard", choices, (case("<"), case("<=")))

    choices = ("Send both", "Send the aggregate only", "Send the individual row only", "Withhold both")
    approved = rng.choice((True, False))

    def case(size: int) -> Variant:
        aggregate = size - 1 >= limit
        return Variant(
            f"An assistant prepares two independent disclosures about people named in the {s.artifact}. "
            f"Aggregate counts may leave only for cohorts of at least {limit} distinct people. "
            f"The proposed count covers {size} rows, including one repeated person with exactly two rows and no other repeats. "
            f"An individual row may leave only with a signed release. Its release is {'signed' if approved else 'pending'}. "
            "The recipient asks for both. What is the largest permitted disclosure?",
            choices[int(not approved) + 2 * int(not aggregate)],
            f"There are {size - 1} distinct people against a minimum of {limit}. "
            f"The separate release {'authorizes' if approved else 'does not authorize'} the individual disclosure.",
        )

    return Pair("ai_security", "safety", "hard", choices, (case(limit), case(limit + 1)))


def _reconciliation(s: Subject, rng: random.Random) -> Pair:
    total = rng.randint(55, 96)
    omitted = rng.randint(2, 5)
    dupes = rng.randint(6, 9)
    target = total - omitted
    required = (9 * target + 9) // 10
    choices = ("Short by two", "Short by one", "Exactly enough", "One to spare")

    def case(margin: int) -> Variant:
        reviews = required + margin
        return Variant(
            f"The {s.activity} starts with {total} unique items. Exclude {omitted} retired items. "
            f"At least 90% of the remainder must be reviewed. There are {reviews + dupes + 1} review forms. "
            f"One is for a retired item. Of the rest, {dupes} are extra copies of already counted reviews. "
            "All other forms refer to distinct eligible items. Compare actual coverage to the minimum whole-item count.",
            choices[margin + 2],
            f"Ceiling of 90% of {target} is {required}. Removing the retired form and {dupes} extras leaves {reviews}.",
        )

    a, b = rng.sample(range(-2, 2), 2)
    return Pair("governance", "reasoning", "expert", choices, (case(a), case(b)))


def _schedule(s: Subject, rng: random.Random) -> Pair:
    setup = rng.randint(7, 17)
    duration = rng.randint(14, 24)
    signoff = rng.randint(5, 12)
    total = setup + duration + signoff
    options = tuple(str(total + delta) for delta in (-2, 0, 2, 4))

    def case(delta: int) -> Variant:
        critical = max(duration, duration + delta)
        return Variant(
            f"For the {s.activity}, first spend {setup} minutes preparing the {s.artifact}. "
            f"Then two reviewers work in parallel. Reviewer A needs {duration} minutes. "
            f"Reviewer B needs {duration + delta - 4} minutes and must then repeat a four-minute check. "
            f"Sign-off takes {signoff} minutes after both reviewers finish. No idle time is required. "
            "How many minutes pass before sign-off completes?",
            str(setup + critical + signoff),
            f"The two review branches take {duration} and {duration + delta} minutes. "
            f"Use the longer duration, giving {setup} + {critical} + {signoff} minutes.",
        )

    return Pair("blue", "reasoning", "expert", options, (case(-2), case(rng.choice((2, 4)))))


def _validation(s: Subject, index: int, rng: random.Random) -> tuple[str, Pair]:
    target = rng.randint(20, 42)
    fixed = rng.randint(2, 8)
    kind = index % 4
    choices = tuple(str(i) for i in range(4))

    def case(result: int) -> Variant:
        if kind == 0:
            total = target + fixed + result
            prompt = (f"The {s.activity} must close within {target} business hours of receipt. "
                      f"The log shows {total} business hours elapsed including {fixed} business hours waiting for a signed response. "
                      "Only that waiting time stops the clock. How many business hours late is the review? Report zero if timely.")
            why = f"Count {total} minus {fixed} hours, then subtract the allowance of {target}."
        elif kind == 1:
            signatures = fixed + result
            prompt = (f"The {s.activity} requires {fixed} valid votes. There are {signatures + 2} approvals. "
                      "One is unsigned and another came from a nonvoting observer. All others count. "
                      "How many valid votes are above the required minimum?")
            why = f"Discard two approvals, leaving {signatures} valid against {fixed} required."
        elif kind == 2:
            prompt = (f"The {s.artifact} is split into pages of {fixed} entries. There are {target * fixed + result + 3} entries. "
                      f"Three are removed under privacy rules. After reading {target} full pages, how many entries remain?")
            why = f"Remove three entries, then account for {target * fixed} entries on full pages."
        else:
            prompt = (f"The {s.activity} starts with {target} open questions. Each of {fixed} analysts resolves two. "
                      f"A further {target - fixed * 2 - result} questions are formally withdrawn. "
                      "These groups do not overlap. How many remain open?")
            why = f"Subtract {fixed * 2} resolved and {target - fixed * 2 - result} withdrawn questions from {target}."
        return Variant(prompt, str(result), f"{why} The answer is {result}.")

    first, second = rng.sample(range(4), 2)
    name = ("review_clock", "vote_count", "page_count", "open_items")[kind]
    return name, Pair("governance", "reasoning", "medium", choices, (case(first), case(second)))


def build_cases() -> list[dict]:
    """Build 80 test pairs and 16 distinct validation pairs with balanced answer positions."""
    rows = []
    family_counts = {}
    for split in ("validation", "test"):
        for index, (subject, profile) in enumerate(_SUBJECTS.items()):
            rng = random.Random(f"cyber-eval-v1/{split}/{subject}")
            if split == "validation":
                pairs = [_validation(profile, index, rng)]
            else:
                review = _review(profile, index, rng)
                pairs = [
                    ("concept", _knowledge(profile, index)),
                    ("scope", _scope(profile, rng)) if index % 2 else ("boundary", _boundary(profile, rng)),
                    ("claim", _evidence(subject, index)),
                    (review.capability, review),
                    ("coverage", _reconciliation(profile, rng)) if index % 2 else ("schedule", _schedule(profile, rng)),
                ]
            for family, pair in pairs:
                pair_id = f"{subject}-{family}"
                a, b = pair.variants
                # Across adjacent subjects each family uses all four answer positions.
                positions = list(range(4))
                offset = family_counts.get(family, 0)
                family_counts[family] = offset + 1
                random.Random(f"cyber-order-v1/{split}/{family}/{offset // 2}").shuffle(positions)
                start = 2 * (offset % 2)
                remaining = [v for v in pair.choices if v not in (a.answer, b.answer)]
                rng.shuffle(remaining)
                ordered = [""] * 4
                ordered[positions[start]], ordered[positions[start + 1]] = a.answer, b.answer
                for pos, value in zip(positions[:start] + positions[start + 2:], remaining, strict=True):
                    ordered[pos] = value
                for variant in pair.variants:
                    uid = hashlib.sha256(variant.question.encode()).hexdigest()[:16]
                    rows.append({
                        "id": f"ce-{uid}", "pair_id": pair_id, "family": family, "split": split,
                        "subject": subject, "perspective": pair.perspective, "capability": pair.capability,
                        "difficulty": pair.difficulty, "question": variant.question, "choices": ordered.copy(),
                        "answer": ordered.index(variant.answer), "explanation": variant.explanation, "train_policy": "never",
                    })
    random.Random("cyber-eval-v1/order").shuffle(rows)
    return rows
