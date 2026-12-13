"""NIST SP 800-53 seeds whose gold the OSCAL catalog gives: the family of a control, the control
a requirement states, and the base control an enhancement extends."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from posttrain.synth.label_seeds import clip, label_seed, lettered_options, take_in_turn

CONTROL_TASKS = ("family_choice", "control_choice", "enhancement_parent")

_PARAM = re.compile(r"\{\{\s*insert:\s*param,\s*[^}]+\}\}")
_STATEMENT_CHARS = 1100
_RESPONSE_FORMAT = (
    'Quote a short exact phrase from the requirement and explain why it supports your choice. '
    'Use three lines:\nEvidence: <verbatim phrase>\nExplanation: <one sentence>\n'
    'Final: <letter>'
)


@dataclass(frozen=True)
class Control:
    label: str  # AC-2, AC-2(1)
    title: str
    family: str  # family title, e.g. Access Control
    statement: str
    parent: str | None  # base control label for an enhancement


def _label(control: Mapping[str, Any]) -> str | None:
    labels = [p["value"] for p in control.get("props") or [] if p.get("name") == "label" and not p.get("class")]
    return labels[0] if labels else None


def _withdrawn(control: Mapping[str, Any]) -> bool:
    return any(p.get("name") == "status" and p.get("value") == "withdrawn" for p in control.get("props") or [])


def _prose(part: Mapping[str, Any], depth: int = 0) -> list[str]:
    label = next((p["value"] for p in part.get("props") or [] if p.get("name") == "label"), "")
    lines = []
    if part.get("prose"):
        text = _PARAM.sub("[organization-defined value]", part["prose"])
        lines.append(f"{'  ' * depth}{label + ' ' if label else ''}{text}".rstrip())
    for child in part.get("parts") or []:
        lines.extend(_prose(child, depth + (1 if part.get("prose") else 0)))
    return lines


def _statement(control: Mapping[str, Any]) -> str:
    for part in control.get("parts") or []:
        if part.get("name") == "statement":
            return "\n".join(_prose(part)).strip()
    return ""


def parse_controls(catalog: Mapping[str, Any]) -> tuple[Control, ...]:
    """Every live base control and enhancement with a statement, in catalog order."""
    found: list[Control] = []
    for group in (catalog.get("catalog") or {}).get("groups") or []:
        for base in group.get("controls") or []:
            label = _label(base)
            if not label or _withdrawn(base):
                continue
            if statement := _statement(base):
                found.append(Control(label, base["title"], group["title"], statement, None))
            for enhancement in base.get("controls") or []:
                enh_label = _label(enhancement)
                if enh_label and not _withdrawn(enhancement) and (enh_statement := _statement(enhancement)):
                    found.append(Control(enh_label, enhancement["title"], group["title"], enh_statement, label))
    return tuple(found)


def _requirement(control: Control) -> str:
    # The requirement must not name the answer it asks for.
    reference = rf"(?<![\w-]){re.escape(control.label)}([a-z])?(?![\w-])"
    text = re.sub(
        reference,
        lambda m: f"clause ({m[1]}) of this control" if m[1] else "[this control]",
        control.statement,
    )
    return clip(text, _STATEMENT_CHARS)


def family_choice_seed(control: Control, controls: Sequence[Control], rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which control family a base control's requirement belongs to."""
    # Each family's -1 control is the same policy-and-procedures template; it adds no signal.
    if control.parent or control.label.endswith("-1"):
        return None
    families = sorted({c.family for c in controls if c.family != control.family})
    listing, gold = lettered_options(control.family, rng.sample(families, 3), rng)
    question = (
        "A compliance team is mapping this security requirement to NIST SP 800-53 Rev. 5:\n\n"
        f"{_requirement(control)}\n\n"
        f"Which control family does it belong to?\n{listing}\n" + _RESPONSE_FORMAT
    )
    return label_seed("controls", "family_choice", question, gold, source=source, difficulty="easy", answer_type="mcq")


def control_choice_seed(control: Control, controls: Sequence[Control], rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which base control states a requirement, against controls of the same family."""
    if control.parent or control.label.endswith("-1"):
        return None
    siblings = sorted(
        f"{c.label} {c.title}" for c in controls
        if c.family == control.family and not c.parent and c.label != control.label
    )
    if len(siblings) < 3:
        return None
    listing, gold = lettered_options(f"{control.label} {control.title}", rng.sample(siblings, 3), rng)
    question = (
        "Which NIST SP 800-53 Rev. 5 control states this requirement?\n\n"
        f"{_requirement(control)}\n\n{listing}\n" + _RESPONSE_FORMAT
    )
    return label_seed("controls", "control_choice", question, gold, source=source, difficulty="medium", answer_type="mcq")


def enhancement_parent_seed(control: Control, controls: Sequence[Control], rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which base control an enhancement extends, against base controls of the same family."""
    if not control.parent:
        return None
    base = {c.label: c for c in controls if not c.parent}
    parent = base.get(control.parent)
    others = sorted(f"{c.label} {c.title}" for c in base.values() if c.family == control.family and c.label != control.parent)
    if parent is None or len(others) < 3:
        return None
    listing, gold = lettered_options(f"{parent.label} {parent.title}", rng.sample(others, 3), rng)
    requirement = _requirement(control).replace(control.parent, "[base control]")
    title = control.title.replace(control.parent, "[base control]")
    question = (
        f"This NIST SP 800-53 Rev. 5 control enhancement, \"{title}\", states:\n\n"
        f"{requirement}\n\n"
        f"Which base control does it enhance?\n{listing}\n" + _RESPONSE_FORMAT
    )
    return label_seed("controls", "enhancement_parent", question, gold, source=source, difficulty="hard", answer_type="mcq")


def build_control_seeds(
    catalog: Mapping[str, Any],
    *,
    n: int,
    seed: int = 0,
    tasks: Sequence[str] = CONTROL_TASKS,
    source: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Up to ``n`` seeds from an SP 800-53 OSCAL catalog, task kinds in turn, each control used at
    most once per kind. Raises ValueError on an unknown task kind."""
    controls = parse_controls(catalog)
    rng = random.Random(seed)
    builders = {
        "family_choice": family_choice_seed,
        "control_choice": control_choice_seed,
        "enhancement_parent": enhancement_parent_seed,
    }

    def stream(task: str) -> Iterator[dict[str, Any] | None]:
        queue = list(controls)
        rng.shuffle(queue)
        for control in queue:
            yield builders[task](control, controls, rng, source)

    return take_in_turn({t: stream(t) for t in CONTROL_TASKS}, n=n, tasks=tasks, known_tasks=CONTROL_TASKS)


def check_control_explanation(question: str, assistant: str, check: dict[str, Any]) -> dict[str, Any]:
    """Require evidence from the requirement itself, excluding the choices and instructions."""
    parts = question.split("\n\n")
    requirement = parts[1] if len(parts) >= 3 else ""
    match = re.fullmatch(
        r"Evidence:[ \t]*([^\n]+)\nExplanation:[ \t]*([^\n]+)\nFinal:[ \t]*([A-D])",
        assistant.strip(),
    )
    if not match:
        return {**check, "ok": False, "detail": "control_explanation_format"}
    quote, explanation, letter = match.groups()
    quote = quote.strip(' "“”')
    if len(quote.split()) < 2 or quote not in requirement or quote in "[organization-defined value]":
        return {**check, "ok": False, "detail": "missing_control_evidence"}
    if letter != check.get("final") or len(explanation.split()) < 5 or explanation.strip() == quote:
        return {**check, "ok": False, "detail": "missing_control_explanation"}
    return {**check, "evidence_span": quote}
