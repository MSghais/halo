"""Workplace tool-trace synth: program-checked mail / chat / calendar / wait / refuse rows.

Scenarios are hand-authored and disjoint from Mercor CoworkerBench task names. Each row
emits one or more ``<tool_call>…</tool_call>`` blocks; ``check_workplace_trace`` scores
recipient, forbidden disclosure, approval waits and refuse-without-acting. No teacher API
is required: good and bad completions come from the scenario bank so offline GRPO groups
have program rewards.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from posttrain.synth.domains.admin.scenarios import (
    HELD_OUT_TASK_MARKERS,
    WorkplaceScenario,
    check_workplace_trace,
    iter_scenarios,
    parse_tool_calls,
    reject_held_out_prompt,
    render_tool_call,
    scenario_from_mapping,
)
from posttrain.synth.log import log
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import build_meta, domain_spec, flatten_meta_for_sidecar
from posttrain.synth.writer import RunWriter

__all__ = [
    "HELD_OUT_TASK_MARKERS", "WorkplaceScenario", "check_workplace_trace", "generate_workplace",
    "iter_scenarios", "parse_tool_calls", "reject_held_out_prompt", "render_tool_call", "scenario_from_mapping",
]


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
        question = scenario.prompt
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
        if not check_workplace_trace(scenario.good, scenario)["ok"]:
            raise ValueError(f"{scenario.id}: invalid positive trace")
        if any(check_workplace_trace(bad, scenario)["ok"] for bad in scenario.bad):
            raise ValueError(f"{scenario.id}: invalid negative trace")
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
