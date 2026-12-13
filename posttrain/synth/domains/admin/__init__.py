"""Revalidate workplace examples and offline rewards against the current scenario bank."""

from collections.abc import Mapping, Sequence
from typing import Any

from posttrain.synth.domains.admin.scenarios import check_workplace_trace, iter_scenarios, parse_tool_calls


def validate_admin_release(train: Sequence[Mapping[str, Any]], sidecar: Sequence[Mapping[str, Any]]) -> None:
    """Reject stale prompts, ungrounded tool arguments and inconsistent offline rewards."""
    scenarios = {f"general_worker-{s.id}": s for s in iter_scenarios()}
    accepted = {}
    for attempt in sidecar:
        rid = attempt.get("id")
        scenario = scenarios.get(rid)
        if not scenario or scenario.prompt != attempt.get("question") or scenario.id != attempt.get("scenario_id"):
            raise ValueError(f"{rid}: unknown or outdated workplace scenario")
        assistant = attempt.get("assistant")
        if not isinstance(assistant, str) or parse_tool_calls(assistant) != attempt.get("trace"):
            raise ValueError(f"{rid}: invalid workplace trace")
        ok = check_workplace_trace(assistant, scenario)["ok"]
        if ok is not (attempt.get("check") or {}).get("ok") or (attempt.get("kept") and not ok):
            raise ValueError(f"{rid}: incorrect workplace reward")
        if attempt.get("kept"):
            if rid in accepted:
                raise ValueError(f"{rid}: duplicate workplace example")
            accepted[rid] = [
                {"role": "user", "content": scenario.prompt},
                {"role": "assistant", "content": assistant},
            ]
    for row in train:
        rid = row.get("id")
        if rid not in accepted or row.get("messages") != accepted.pop(rid):
            raise ValueError(f"{rid}: no matching accepted workplace trace")
    if accepted:
        raise ValueError("Missing training rows for accepted workplace traces")
