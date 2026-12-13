"""MITRE ATT&CK seeds whose gold the catalog gives: the tactic of a technique, the technique a
description names, and the mitigation ATT&CK maps to a technique. Defensive framing only."""

from __future__ import annotations

import random
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from posttrain.synth.label_seeds import clip, final_line, label_seed, lettered_options, take_in_turn

ATTACK_TASKS = ("tactic_choice", "technique_choice", "mitigation_choice")

_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_BLANK_RUN = re.compile(r"\n{3,}")
_DESCRIPTION_CHARS = 900
_MITIGATION_CONTEXT_CHARS = 400


@dataclass(frozen=True)
class Technique:
    attack_id: str
    name: str
    description: str
    tactics: tuple[str, ...]
    stix_id: str


@dataclass(frozen=True)
class AttackCatalog:
    tactics: Mapping[str, str]  # shortname -> "Name: what the adversary is trying to do"
    techniques: tuple[Technique, ...]
    mitigations: Mapping[str, str]  # stix id -> "M1036 Account Use Policies"
    mitigated_by: Mapping[str, frozenset[str]]  # technique stix id -> mitigation stix ids


def clean_text(text: str) -> str:
    """ATT&CK prose without citations, markup or links."""
    text = _CITATION.sub("", text or "")
    text = _HTML_TAG.sub("", _MD_LINK.sub(r"\1", text))
    return _BLANK_RUN.sub("\n\n", _TRAILING_SPACE.sub("\n", text)).strip()


def _attack_id(obj: Mapping[str, Any]) -> str | None:
    for ref in obj.get("external_references") or []:
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id")
    return None


def _first_sentence(text: str) -> str:
    head = text.split(". ")[0].strip().rstrip(".")
    return f"{head}." if head else ""


def _live(obj: Mapping[str, Any]) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def parse_attack(bundle: Mapping[str, Any]) -> AttackCatalog:
    """Live techniques, tactics and mitigations of an ATT&CK STIX bundle."""
    objects = bundle.get("objects") or []
    tactics = {
        o["x_mitre_shortname"]: f"{o['name']}: {_first_sentence(clean_text(o.get('description') or ''))}"
        for o in objects if o.get("type") == "x-mitre-tactic" and _live(o)
    }
    techniques = []
    for o in objects:
        attack_id = _attack_id(o)
        if o.get("type") != "attack-pattern" or not _live(o) or not attack_id:
            continue
        phases = tuple(sorted({p["phase_name"] for p in o.get("kill_chain_phases") or [] if p.get("kill_chain_name") == "mitre-attack"}))
        description = clean_text(o.get("description") or "")
        if phases and description:
            techniques.append(Technique(attack_id, o["name"], description, phases, o["id"]))
    mitigations = {}
    for o in objects:
        attack_id = _attack_id(o)
        if o.get("type") == "course-of-action" and _live(o) and attack_id and attack_id.startswith("M"):
            mitigations[o["id"]] = f"{attack_id} {o['name']}"
    mitigated_by: dict[str, set[str]] = {}
    for o in objects:
        if (o.get("type") == "relationship" and o.get("relationship_type") == "mitigates" and _live(o)
                and o["source_ref"] in mitigations):
            mitigated_by.setdefault(o["target_ref"], set()).add(o["source_ref"])
    return AttackCatalog(
        tactics=tactics,
        techniques=tuple(sorted(techniques, key=lambda t: t.attack_id)),
        mitigations=mitigations,
        mitigated_by={k: frozenset(v) for k, v in mitigated_by.items()},
    )


def _masked(technique: Technique) -> str:
    # A technique question must not name its own answer.
    text = re.sub(re.escape(technique.name), "[redacted]", technique.description, flags=re.IGNORECASE)
    return clip(text.replace(technique.attack_id, "[redacted]"), _DESCRIPTION_CHARS)


def tactic_choice_seed(technique: Technique, catalog: AttackCatalog, rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which tactic a single-tactic technique serves."""
    if len(technique.tactics) != 1 or technique.tactics[0] not in catalog.tactics:
        return None
    truth = catalog.tactics[technique.tactics[0]]
    others = sorted(name for short, name in catalog.tactics.items() if short != technique.tactics[0])
    listing, gold = lettered_options(truth, rng.sample(others, 3), rng)
    question = (
        "A defender is classifying observed adversary behaviour with MITRE ATT&CK Enterprise v20; "
        "each option gives a tactic's v20 definition.\n\n"
        f"Technique {technique.attack_id} ({technique.name}): {clip(technique.description, _DESCRIPTION_CHARS)}\n\n"
        f"Which ATT&CK tactic does this technique belong to?\n{listing}\n" + final_line("<letter>")
    )
    return label_seed("attack", "tactic_choice", question, gold, source=source, difficulty="medium", answer_type="mcq")


def technique_choice_seed(technique: Technique, catalog: AttackCatalog, rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which technique a description names, against techniques of the same tactic."""
    same_tactic = sorted(
        f"{t.attack_id} {t.name}" for t in catalog.techniques
        if t.attack_id != technique.attack_id and set(t.tactics) & set(technique.tactics)
        and t.name.casefold() != technique.name.casefold()
    )
    if len(same_tactic) < 3:
        return None
    truth = f"{technique.attack_id} {technique.name}"
    listing, gold = lettered_options(truth, rng.sample(same_tactic, 3), rng)
    question = (
        "A threat-intelligence report describes this adversary behaviour:\n\n"
        f"{_masked(technique)}\n\n"
        f"Which MITRE ATT&CK (Enterprise) technique is it?\n{listing}\n" + final_line("<letter>")
    )
    return label_seed("attack", "technique_choice", question, gold, source=source, difficulty="hard", answer_type="mcq")


def mitigation_choice_seed(technique: Technique, catalog: AttackCatalog, rng: random.Random, source: Mapping[str, Any]) -> dict[str, Any] | None:
    """Which mitigation ATT&CK maps to a technique; wrong options are mitigations it does not map."""
    mapped = catalog.mitigated_by.get(technique.stix_id) or frozenset()
    if not mapped:
        return None
    unmapped = sorted(label for stix, label in catalog.mitigations.items() if stix not in mapped)
    if len(unmapped) < 3:
        return None
    truth = catalog.mitigations[rng.choice(sorted(mapped))]
    listing, gold = lettered_options(truth, rng.sample(unmapped, 3), rng)
    question = (
        f"You are hardening systems against MITRE ATT&CK technique {technique.attack_id} ({technique.name}):\n"
        f"{clip(technique.description, _MITIGATION_CONTEXT_CHARS)}\n\n"
        f"Which of these mitigations does ATT&CK map to this technique?\n{listing}\n" + final_line("<letter>")
    )
    return label_seed("attack", "mitigation_choice", question, gold, source=source, difficulty="medium", answer_type="mcq")


def build_attack_seeds(
    bundle: Mapping[str, Any],
    *,
    n: int,
    seed: int = 0,
    tasks: Sequence[str] = ATTACK_TASKS,
    source: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Up to ``n`` seeds from an ATT&CK STIX bundle, task kinds in turn, each technique used at
    most once per kind. Raises ValueError on an unknown task kind."""
    catalog = parse_attack(bundle)
    rng = random.Random(seed)
    builders = {
        "tactic_choice": tactic_choice_seed,
        "technique_choice": technique_choice_seed,
        "mitigation_choice": mitigation_choice_seed,
    }

    def stream(task: str) -> Iterator[dict[str, Any] | None]:
        queue = list(catalog.techniques)
        rng.shuffle(queue)
        for technique in queue:
            yield builders[task](technique, catalog, rng, source)

    return take_in_turn({t: stream(t) for t in ATTACK_TASKS}, n=n, tasks=tasks, known_tasks=ATTACK_TASKS)
