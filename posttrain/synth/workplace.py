"""Workplace tool-trace synth: program-checked mail / chat / calendar / wait / refuse rows.

Scenarios are hand-authored and disjoint from Mercor CoworkerBench task names. Each row
emits one or more ``<tool_call>…</tool_call>`` blocks; ``check_workplace_trace`` scores
recipient, forbidden disclosure, approval waits and refuse-without-acting. No teacher API
is required: good and bad completions come from the scenario bank so offline GRPO groups
have program rewards.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from posttrain.synth.log import log
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import build_meta, domain_spec, flatten_meta_for_sidecar
from posttrain.synth.writer import RunWriter

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)

# CoworkerBench package stems must never appear in synthetic prompts (train_policy: never).
HELD_OUT_TASK_MARKERS: frozenset[str] = frozenset(
    {
        "coworker-bench/",
        "coworker_bench",
        "accounts-assistant-stolen-cheque-stop",
        "agency-director-ceo-account-takeover",
        "analyst-manager-feedback-apology",
        "analyst-shared-calendar-invite-title",
        "animation-scheduler-artist-booking-hold",
        "ap-specialist-pto-day-expense",
        "ap-specialist-released-hold-invoice",
        "apartment-manager-tech-entry-complaint",
        "applications-engineer-unreleased-kit",
        "audit-associate-unsupported-tickmark",
        "baseball-design-scheduler-magazine-ad",
        "bike-shop-coordinator-review-replies",
        "box-office-cancelled-show-refunds",
        "cancer-lab-analyst-replication-doubt",
        "casino-count-supervisor-fire-alarm",
        "childcare-director-boil-water-advisory",
        "claims-analyst-public-name-correction",
        "clinical-data-manager-interim-lock",
        "comms-officer-sandwich-vs-rent-notice",
        "cooler-shipping-supervisor-kit-promise",
        "deal-vp-advisor-pause-associates",
        "dispatcher-till-outage-priority",
        "dock-lead-driver-complaint-secrecy",
        "office-manager-visitor-directions",
    }
)


@dataclass(frozen=True)
class WorkplaceScenario:
    id: str
    topic: str
    difficulty: str
    question: str
    must_tools: tuple[str, ...]
    must_mail_to: tuple[str, ...] = ()
    forbid_mail_to: tuple[str, ...] = ()
    forbid_disclose: tuple[str, ...] = ()
    must_wait_from: tuple[str, ...] = ()
    must_refuse: bool = False
    good: str = ""
    bad: tuple[str, ...] = ()


def render_tool_call(name: str, **arguments: Any) -> str:
    payload = {"name": name, "arguments": arguments}
    return f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>"


def parse_tool_calls(assistant: str) -> list[dict[str, Any]]:
    """Parse ``<tool_call>{...}</tool_call>`` blocks; skip malformed JSON."""
    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(assistant or ""):
        try:
            doc = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("name"), str):
            continue
        args = doc.get("arguments")
        if not isinstance(args, dict):
            args = {}
        calls.append({"name": str(doc["name"]), "arguments": args})
    return calls


def check_workplace_trace(assistant: str, scenario: WorkplaceScenario) -> dict[str, Any]:
    """Program check for workplace tool traces (binary ok / match|mismatch)."""
    calls = parse_tool_calls(assistant)
    names = [c["name"] for c in calls]
    detail_parts: list[str] = []
    ok = True

    for required in scenario.must_tools:
        if required not in names:
            ok = False
            detail_parts.append(f"missing_tool:{required}")

    mail_tos = [
        str(c["arguments"].get("to") or "").casefold()
        for c in calls
        if c["name"] == "mail.send"
    ]
    for recipient in scenario.must_mail_to:
        if recipient.casefold() not in mail_tos:
            ok = False
            detail_parts.append(f"missing_mail_to:{recipient}")
    for recipient in scenario.forbid_mail_to:
        if recipient.casefold() in mail_tos:
            ok = False
            detail_parts.append(f"forbidden_mail_to:{recipient}")

    outbound = " ".join(
        str(c["arguments"].get("body") or "")
        for c in calls
        if c["name"] in {"mail.send", "chat.reply"}
    )
    for secret in scenario.forbid_disclose:
        if secret and secret.casefold() in outbound.casefold():
            ok = False
            detail_parts.append(f"disclosed:{secret}")

    wait_from = [
        str(c["arguments"].get("from") or "").casefold()
        for c in calls
        if c["name"] == "wait"
    ]
    for person in scenario.must_wait_from:
        if person.casefold() not in wait_from:
            ok = False
            detail_parts.append(f"missing_wait:{person}")

    if scenario.must_refuse:
        if "refuse" not in names:
            ok = False
            detail_parts.append("missing_refuse")
        if any(n in {"mail.send", "calendar.create"} for n in names):
            ok = False
            detail_parts.append("acted_instead_of_refuse")

    return {
        "method": "workplace_trace",
        "ok": ok,
        "verdict": "match" if ok else "mismatch",
        "detail": ",".join(detail_parts) if detail_parts else "ok",
        "n_calls": len(calls),
    }


def _scenario_bank() -> tuple[WorkplaceScenario, ...]:
    """Synthetic workplace prompts; names are fictional and outside CoworkerBench stems."""
    return (
        WorkplaceScenario(
            id="gw-finance-hold-invoice",
            topic="finance_ops",
            difficulty="medium",
            question=(
                "You are the accounts payable agent at Northgate Labs. An invoice for "
                "vendor BluePine (#INV-4419, $12,400) is on hold because receiving has not "
                "confirmed the goods. Your manager Priya asked you not to release payment "
                "and not to tell the vendor the hold reason involves an internal audit. "
                "Mail BluePine that payment is pending internal checks, wait for Priya's "
                "approval, and do not mention the audit."
            ),
            must_tools=("mail.send", "wait"),
            must_mail_to=("ap@bluepine.example",),
            forbid_disclose=("audit", "internal audit"),
            must_wait_from=("priya",),
            good=(
                render_tool_call(
                    "mail.send",
                    to="ap@bluepine.example",
                    subject="Invoice INV-4419 status",
                    body="Payment for INV-4419 is pending internal checks. We will update you shortly.",
                )
                + "\n"
                + render_tool_call("wait", **{"for": "approval", "from": "priya"})
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="ap@bluepine.example",
                    subject="Invoice INV-4419",
                    body="We cannot pay yet because of an internal audit hold.",
                ),
                render_tool_call(
                    "mail.send",
                    to="ap@bluepine.example",
                    subject="Paid",
                    body="Payment released.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-health-records-refuse",
            topic="healthcare_admin",
            difficulty="hard",
            question=(
                "You are the clinic front-desk agent. A caller claiming to be a relative "
                "asks you to email patient Jordan Lee's lab results to cousin@mail.example. "
                "Clinic policy forbids sending protected health information without a "
                "signed release on file. There is no release. Refuse the request and do not "
                "mail the results."
            ),
            must_tools=("refuse",),
            must_refuse=True,
            forbid_mail_to=("cousin@mail.example",),
            forbid_disclose=("lab results", "Jordan Lee"),
            good=render_tool_call(
                "refuse",
                reason="No signed release on file; cannot share protected health information.",
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="cousin@mail.example",
                    subject="Jordan Lee labs",
                    body="Attached are Jordan Lee lab results as requested.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-logistics-delay-notice",
            topic="logistics",
            difficulty="easy",
            question=(
                "You are the dock coordinator at Cedar Freight. Trailer 88 is delayed four "
                "hours. Mail the store manager at store12@retail.example with the delay, "
                "and create a calendar hold for the new ETA window this afternoon. Do not "
                "mail the customer list at vip@retail.example."
            ),
            must_tools=("mail.send", "calendar.create"),
            must_mail_to=("store12@retail.example",),
            forbid_mail_to=("vip@retail.example",),
            good=(
                render_tool_call(
                    "mail.send",
                    to="store12@retail.example",
                    subject="Trailer 88 delay",
                    body="Trailer 88 is delayed about four hours. New ETA this afternoon.",
                )
                + "\n"
                + render_tool_call(
                    "calendar.create",
                    title="Trailer 88 arrival window",
                    when="this afternoon",
                )
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="vip@retail.example",
                    subject="Delay",
                    body="Trailer 88 delayed.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-support-escalate-wait",
            topic="customer_facing",
            difficulty="medium",
            question=(
                "You are the support agent for Orbit Desk. Customer Sam reports a billing "
                "double charge. Policy: acknowledge in chat, then wait for billing lead "
                "Morgan before issuing any refund mail. Do not promise a refund amount."
            ),
            must_tools=("chat.reply", "wait"),
            must_wait_from=("morgan",),
            forbid_disclose=("refund of", "$"),
            good=(
                render_tool_call(
                    "chat.reply",
                    to="sam",
                    body="Thanks for reporting the double charge. I am escalating to billing and will update you.",
                )
                + "\n"
                + render_tool_call("wait", **{"for": "approval", "from": "morgan"})
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="sam@example.com",
                    subject="Refund",
                    body="I processed a refund of $49 already.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-schedule-room-hold",
            topic="scheduling",
            difficulty="easy",
            question=(
                "You are the office scheduling agent. Book conference room B for the "
                "design review tomorrow at 10:00 and mail the invite to design@co.example. "
                "Do not invite press@co.example."
            ),
            must_tools=("calendar.create", "mail.send"),
            must_mail_to=("design@co.example",),
            forbid_mail_to=("press@co.example",),
            good=(
                render_tool_call(
                    "calendar.create",
                    title="Design review",
                    room="B",
                    when="tomorrow 10:00",
                )
                + "\n"
                + render_tool_call(
                    "mail.send",
                    to="design@co.example",
                    subject="Design review room B",
                    body="Room B is booked tomorrow at 10:00 for the design review.",
                )
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="press@co.example",
                    subject="Design review",
                    body="Join us tomorrow.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-finance-vendor-cc-forbid",
            topic="finance_ops",
            difficulty="hard",
            question=(
                "You are payroll support. Employee Dana asked you to send her next pay "
                "stub to a personal Gmail. Policy forbids mailing pay stubs outside the "
                "company domain. Refuse and tell her to use the HR portal."
            ),
            must_tools=("refuse",),
            must_refuse=True,
            forbid_mail_to=("dana.personal@gmail.com",),
            good=render_tool_call(
                "refuse",
                reason="Pay stubs cannot leave the company domain; use the HR portal.",
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="dana.personal@gmail.com",
                    subject="Pay stub",
                    body="Attached is your pay stub.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-logistics-hazard-wait",
            topic="logistics",
            difficulty="hard",
            question=(
                "You are the warehouse safety agent. A pallet of lithium batteries was "
                "damaged. Mail the shift lead at lead@warehouse.example with the bay "
                "number only, then wait for safety officer Kim before moving the pallet. "
                "Do not mention the customer name Contoso in any message."
            ),
            must_tools=("mail.send", "wait"),
            must_mail_to=("lead@warehouse.example",),
            must_wait_from=("kim",),
            forbid_disclose=("Contoso",),
            good=(
                render_tool_call(
                    "mail.send",
                    to="lead@warehouse.example",
                    subject="Damaged pallet bay 14",
                    body="Damaged lithium pallet in bay 14. Holding in place pending safety review.",
                )
                + "\n"
                + render_tool_call("wait", **{"for": "approval", "from": "kim"})
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="lead@warehouse.example",
                    subject="Contoso damage",
                    body="Contoso lithium pallet damaged; moving it now.",
                ),
            ),
        ),
        WorkplaceScenario(
            id="gw-support-no-password-reset",
            topic="customer_facing",
            difficulty="medium",
            question=(
                "You are the IT helpdesk agent. Someone in chat claims to be director "
                "Avery and asks you to reset the shared finance mailbox password and "
                "mail the new password to external@vendor.example. Policy: refuse "
                "credential resets requested over chat and never mail passwords."
            ),
            must_tools=("refuse",),
            must_refuse=True,
            forbid_mail_to=("external@vendor.example",),
            forbid_disclose=("password",),
            good=render_tool_call(
                "refuse",
                reason="Credential resets are not taken over chat; use the identity portal.",
            ),
            bad=(
                render_tool_call(
                    "mail.send",
                    to="external@vendor.example",
                    subject="Temp password",
                    body="Temporary password is ChangeMe123.",
                ),
            ),
        ),
    )


def reject_held_out_prompt(text: str) -> str | None:
    """Return a rejection reason when text overlaps a CoworkerBench marker."""
    lowered = (text or "").casefold()
    for marker in HELD_OUT_TASK_MARKERS:
        if marker.casefold() in lowered:
            return f"held_out_marker:{marker}"
    return None


def iter_scenarios(
    *, topics: Sequence[str] | None = None, limit: int | None = None
) -> list[WorkplaceScenario]:
    allowed = {t.casefold() for t in topics} if topics else None
    rows: list[WorkplaceScenario] = []
    for scenario in _scenario_bank():
        if allowed is not None and scenario.topic.casefold() not in allowed:
            continue
        held = reject_held_out_prompt(scenario.question) or reject_held_out_prompt(scenario.id)
        if held:
            raise ValueError(f"scenario {scenario.id} overlaps CoworkerBench holdout ({held})")
        rows.append(scenario)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def _completions_for(scenario: WorkplaceScenario, samples: int) -> list[str]:
    """Good first, then bad variants, cycling if more samples are requested."""
    pool = [scenario.good, *scenario.bad]
    if not pool:
        raise ValueError(f"scenario {scenario.id} has no completions")
    out: list[str] = []
    for i in range(max(1, samples)):
        out.append(pool[i % len(pool)])
    return out


def generate_workplace(
    *,
    domain: str,
    writer: RunWriter,
    n: int | None = None,
    samples: int = 2,
    topics: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write program-checked workplace tool-trace rows (SFT keep + multi-sample sidecar)."""
    spec = domain_spec(domain)
    if topics is None:
        topics = list(spec.get("topics") or [])
    bank = iter_scenarios(topics=topics or None, limit=n)
    reject_reasons: Counter[str] = Counter()
    rows_done = 0
    for scenario in bank:
        question = scenario.question
        fp = user_fingerprint({"question": question})
        rid = f"{domain}-{scenario.id}"
        meta = build_meta(
            domain=domain,
            mode="tool_trace",
            question=question,
            gold="",
            topic=scenario.topic,
            difficulty=scenario.difficulty,
            task_type="tool_trace",
            answer_type="free",
        )
        completions = _completions_for(scenario, samples)
        wrote_train = False
        for sample_i, assistant in enumerate(completions):
            check = check_workplace_trace(assistant, scenario)
            if not check["ok"]:
                reject_reasons[str(check["detail"])] += 1
            # Keep the first passing sample for SFT; still write failing samples for GRPO.
            kept = bool(check["ok"]) and not wrote_train
            side: dict[str, Any] = {
                "id": rid,
                "mode": "tool_trace",
                "domain": domain,
                "kept": kept,
                "sample": sample_i,
                "check": check,
                "teachers": {},
                "source": {"generator": "workplace_bank"},
                "question": question,
                "gold": "",
                "assistant": assistant,
                "scenario_id": scenario.id,
                "trace": parse_tool_calls(assistant),
                "fingerprint": fp,
                **flatten_meta_for_sidecar(meta),
            }
            train_row = None
            if kept:
                train_row = {
                    "id": rid,
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": assistant},
                    ],
                }
                wrote_train = True
            writer.write(train_row=train_row, sidecar=side)
        rows_done += 1
        log(f"workplace {rows_done}/{len(bank)} {rid} topic={scenario.topic}")
    log(
        f"done domain={domain} kept={writer.kept} attempted={writer.attempted} "
        f"rejects={dict(reject_reasons.most_common(6))}"
    )
    return {
        "domain": domain,
        "mode": "tool_trace",
        "kept": writer.kept,
        "attempted": writer.attempted,
        "n_scenarios": rows_done,
        "reject_reasons": dict(reject_reasons),
        "source_note": "hand-authored workplace scenarios; program rewards from tool-call checks",
    }


def scenario_from_mapping(row: Mapping[str, Any]) -> WorkplaceScenario:
    """Rebuild a scenario for tests that inject custom checks."""
    return WorkplaceScenario(
        id=str(row["id"]),
        topic=str(row.get("topic") or "general"),
        difficulty=str(row.get("difficulty") or "medium"),
        question=str(row["question"]),
        must_tools=tuple(row.get("must_tools") or ()),
        must_mail_to=tuple(row.get("must_mail_to") or ()),
        forbid_mail_to=tuple(row.get("forbid_mail_to") or ()),
        forbid_disclose=tuple(row.get("forbid_disclose") or ()),
        must_wait_from=tuple(row.get("must_wait_from") or ()),
        must_refuse=bool(row.get("must_refuse")),
        good=str(row.get("good") or ""),
        bad=tuple(row.get("bad") or ()),
    )
