"""Bounded plain-Python controller for template rows (teacher pool, critic, student band)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from posttrain.synth.check import check_template_answer, extract_final
from posttrain.synth.config import ModelSpec, SynthConfig, resolve_teacher_pool
from posttrain.synth.difficulty import student_band
from posttrain.synth.log import log
from posttrain.synth.teachers import (
    ClientFactory,
    Completer,
    RoleClients,
    default_client_factory,
    judge_reasoning_supports_final,
    prompt_hash,
    run_template_chain,
)


def roles_with_teacher(roles: RoleClients, spec: ModelSpec, client: Completer) -> RoleClients:
    """Copy of ``roles`` with reasoning (and unsplit answer) bound to ``spec``."""
    specs = dict(roles.specs)
    clients = dict(roles.clients)
    specs["reasoning"] = spec
    clients["reasoning"] = client
    if not roles.split_answer():
        specs["answer"] = spec
        clients["answer"] = client
    return replace(roles, specs=specs, clients=clients)


def critic_revise_assistant(
    roles: RoleClients,
    *,
    question: str,
    assistant: str,
    judge_detail: str,
) -> tuple[str, dict[str, dict[str, Any]], str]:
    """One revision from the teacher using judge feedback; never injects gold."""
    final = extract_final(assistant) or ""
    msgs = [
        {
            "role": "system",
            "content": (
                "You revise a worked STEM solution. Fix errors named in the feedback. "
                "Do not invent constants to force an answer. At most 20 lines. "
                "The last line MUST be exactly: Final: <answer> (plain text, no LaTeX)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Previous solution:\n{assistant}\n\n"
                f"Grader feedback:\n{judge_detail}\n\n"
                f"Previous Final was: {final}\n"
                "Write a corrected solution ending with Final: …"
            ),
        },
    ]
    text, teacher = roles.call("reasoning", msgs)
    teachers = {"reasoning": teacher, "answer": dict(teacher), "critic": teacher}
    return text, teachers, prompt_hash(msgs)


def _blind_pool(cfg: SynthConfig) -> list[ModelSpec]:
    """Primary teacher, plus at most one fallback when enabled."""
    pool = resolve_teacher_pool(cfg)
    if not cfg.limits.teacher_fallback:
        return pool[:1]
    return pool[:2]


def gate_template_row(
    roles: RoleClients,
    *,
    cfg: SynthConfig,
    question: str,
    gold: str,
    factory: ClientFactory | None = None,
) -> tuple[str, dict[str, dict[str, Any]], str, dict[str, Any], bool, dict[str, Any]]:
    """Teacher pool → gold check → hint → judge → optional critic → optional student band.

    Returns ``(assistant, teachers, prompt_hash, check, hinted, controller)``.
    """
    factory = factory or default_client_factory
    use_judge = bool(cfg.limits.judge)
    steps: list[dict[str, Any]] = []
    teachers: dict[str, dict[str, Any]] = {}
    hinted = False
    assistant = ""
    phash = ""
    check: dict[str, Any] = {"ok": False, "detail": "no_attempt", "verdict": "mismatch"}

    pool = _blind_pool(cfg)
    active = roles
    last_spec = pool[0]

    for i, spec in enumerate(pool):
        if i == 0 and spec.name == roles.specs["reasoning"].name:
            active = roles
        else:
            active = roles_with_teacher(roles, spec, factory(spec, None))
        last_spec = spec
        log(f"controller teacher_try={i} name={spec.name}")
        assistant, try_teachers, phash = run_template_chain(active, question=question)
        teachers.update(try_teachers)
        teachers[f"teacher_try_{i}"] = try_teachers.get("reasoning") or next(
            iter(try_teachers.values())
        )
        check = check_template_answer(assistant, gold)
        steps.append(
            {
                "step": "blind_solve",
                "teacher": spec.name,
                "verdict": check.get("verdict"),
                "ok": bool(check.get("ok")),
            }
        )
        if check.get("verdict") == "match":
            break
        if check.get("verdict") == "unverifiable":
            # Unverifiable: stop pool; judge may still accept (same as pre-controller).
            break
        if i >= len(pool) - 1:
            break

    if check.get("verdict") == "mismatch":
        log(f"controller: gold mismatch after {len(pool)} blind try/tries; one hinted retry")
        if last_spec.name == roles.specs["reasoning"].name:
            active = roles
        else:
            active = roles_with_teacher(roles, last_spec, factory(last_spec, None))
        assistant, try_teachers, phash = run_template_chain(
            active, question=question, gold=gold
        )
        teachers.update(try_teachers)
        check = {**check_template_answer(assistant, gold), "hinted": True}
        hinted = True
        steps.append(
            {
                "step": "hinted_retry",
                "teacher": last_spec.name,
                "verdict": check.get("verdict"),
                "ok": bool(check.get("ok")),
            }
        )

    if check.get("verdict") == "mismatch":
        check = {**check, "detail": "gold_mismatch", "ok": False}
        return assistant, teachers, phash, check, hinted, _controller_meta(steps)

    if check.get("verdict") == "unverifiable" and not use_judge:
        check = {**check, "detail": "unverifiable_no_judge", "ok": False}
        return assistant, teachers, phash, check, hinted, _controller_meta(steps)

    if use_judge:
        judge = judge_reasoning_supports_final(roles, question=question, assistant=assistant)
        check = {**check, "judge": {k: v for k, v in judge.items() if k != "teacher"}}
        if judge.get("teacher"):
            teachers["judge"] = judge["teacher"]
        check["ok"] = bool(judge["ok"])
        steps.append({"step": "judge", "ok": bool(judge["ok"]), "detail": judge.get("detail")})
        if not judge["ok"]:
            check["detail"] = "judge_rejected"
            if cfg.limits.critic_revise:
                log("controller: judge_rejected; one critic revise")
                # Critic uses the primary role clients (same writer family as the open roles).
                revised, rev_teachers, phash = critic_revise_assistant(
                    roles,
                    question=question,
                    assistant=assistant,
                    judge_detail=str(judge.get("detail") or ""),
                )
                teachers.update(rev_teachers)
                assistant = revised
                check = check_template_answer(assistant, gold)
                steps.append(
                    {
                        "step": "critic_revise",
                        "verdict": check.get("verdict"),
                        "ok": bool(check.get("ok")),
                    }
                )
                if check.get("verdict") == "mismatch":
                    check = {**check, "detail": "gold_mismatch_after_revise", "ok": False}
                elif check.get("verdict") == "unverifiable" and not use_judge:
                    check = {**check, "detail": "unverifiable_no_judge", "ok": False}
                else:
                    judge2 = judge_reasoning_supports_final(
                        roles, question=question, assistant=assistant
                    )
                    check = {
                        **check,
                        "judge": {k: v for k, v in judge2.items() if k != "teacher"},
                        "ok": bool(judge2["ok"]),
                    }
                    if judge2.get("teacher"):
                        teachers["judge_after_revise"] = judge2["teacher"]
                    steps.append(
                        {
                            "step": "judge_after_revise",
                            "ok": bool(judge2["ok"]),
                            "detail": judge2.get("detail"),
                        }
                    )
                    if not judge2["ok"]:
                        check["detail"] = "judge_rejected_after_revise"
                    else:
                        check.pop("detail", None)

    if check.get("ok") and cfg.limits.score_student:
        band = student_band(question=question, gold=gold, cfg=cfg, factory=factory)
        student_teacher = band.pop("_teacher", None)
        check["student"] = band
        if student_teacher:
            teachers["student"] = student_teacher
        steps.append(
            {
                "step": "student_band",
                "pass_rate": band.get("pass_rate"),
                "keep_band": band.get("keep_band"),
            }
        )
        if not band.get("keep_band"):
            check["ok"] = False
            check["detail"] = str(band.get("detail") or "student_band_drop")

    return assistant, teachers, phash, check, hinted, _controller_meta(steps)


def _controller_meta(steps: list[dict[str, Any]]) -> dict[str, Any]:
    teacher_tries = len([s for s in steps if s.get("step") == "blind_solve"])
    revised = any(s.get("step") == "critic_revise" for s in steps)
    return {
        "steps": steps,
        "teacher_tries": teacher_tries,
        "revised": revised,
        "budget_left": {
            "teacher_fallback": teacher_tries < 2,
            "critic_revise": not revised,
        },
    }

