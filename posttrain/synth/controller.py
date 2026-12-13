"""Bounded plain-Python controller for template rows (teacher pool, critic, student band)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from posttrain.synth.check import check_template_answer, extract_final, is_bare_final
from posttrain.synth.config import (
    ModelSpec,
    SynthConfig,
    resolve_fanout_teachers,
    resolve_independent_teacher,
    resolve_teacher_pool,
)
from posttrain.synth.difficulty import student_band
from posttrain.synth.domains.math.verification import check_math_answer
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


def resolve_teacher_roles(
    roles: RoleClients, cfg: SynthConfig, factory: ClientFactory | None = None
) -> list[tuple[ModelSpec, RoleClients]]:
    """``(teacher, roles bound to it)`` for every teacher a seed is solved by: each fan-out teacher,
    primary first, under ``limits.teacher_fanout``; otherwise only the configured reasoning role."""
    if not cfg.limits.teacher_fanout:
        return [(roles.specs["reasoning"], roles)]
    factory = factory or default_client_factory
    return [
        (spec, roles if spec.name == roles.specs["reasoning"].name else roles_with_teacher(roles, spec, factory(spec, None)))
        for spec in resolve_fanout_teachers(cfg)
    ]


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
                "Do not invent constants to force an answer. Give a concise, complete solution: only necessary equations and substitutions, without repeating the question. "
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


def check_answer_evidence(assistant: str, gold: str, *, domain: str = "", question: str = "") -> dict[str, Any]:
    """Reference-answer check with explicit program evidence, independent of the reasoning judge."""
    check = (
        check_math_answer(assistant, gold, question=question)
        if domain == "math" else check_template_answer(assistant, gold)
    )
    program_verified = check.get("verdict") == "match"
    return {
        **check,
        "program_verified": program_verified,
        "verification": "program_verified" if program_verified else "unverified",
    }


def gate_template_row(
    roles: RoleClients,
    *,
    cfg: SynthConfig,
    question: str,
    gold: str,
    domain: str = "",
    factory: ClientFactory | None = None,
) -> tuple[str, dict[str, dict[str, Any]], str, dict[str, Any], bool, dict[str, Any]]:
    """Blind teacher pool → reference check → judge → optional critic → optional student band.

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

    independent = resolve_independent_teacher(cfg)
    pool = [roles.specs["reasoning"], independent] if independent else _blind_pool(cfg)
    active = roles

    for i, spec in enumerate(pool):
        if i == 0 and spec.name == roles.specs["reasoning"].name:
            active = roles
        else:
            active = roles_with_teacher(roles, spec, factory(spec, None))
        log(f"controller teacher_try={i} name={spec.name}")
        solution, try_teachers, solution_hash = run_template_chain(active, question=question)
        teachers[f"teacher_try_{i}"] = try_teachers.get("reasoning") or next(
            iter(try_teachers.values())
        )
        evidence = check_answer_evidence(solution, gold, domain=domain, question=question)
        steps.append(
            {
                "step": "blind_solve",
                "teacher": spec.name,
                "verdict": evidence.get("verdict"),
                "ok": bool(evidence.get("ok")),
            }
        )
        if independent and i == 1:
            check["independent"] = evidence
            if not (check["program_verified"] and evidence["program_verified"]):
                conflict = "mismatch" in (check["verdict"], evidence["verdict"])
                check["detail"] = "source_gold_conflict" if conflict else "independent_unverifiable"
                check["ok"] = False
                return assistant, teachers, phash, check, hinted, _controller_meta(steps)
            break
        assistant, phash, check = solution, solution_hash, evidence
        teachers.update(try_teachers)
        if independent:
            continue
        if check.get("verdict") == "match":
            break
        if check.get("verdict") == "unverifiable":
            # Unverifiable: stop pool; judge may still accept (same as pre-controller).
            break
        if i >= len(pool) - 1:
            break

    if check.get("verdict") == "mismatch":
        check = {**check, "detail": "source_gold_conflict", "ok": False}
        return assistant, teachers, phash, check, hinted, _controller_meta(steps)

    if is_bare_final(assistant):
        # A matching letter with no steps teaches guessing; refuse it before paying for a judge.
        check = {**check, "detail": "missing_reasoning", "ok": False}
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
        if check["ok"] and not check["program_verified"]:
            check["verification"] = "judge_only"
        steps.append({"step": "judge", "ok": bool(judge["ok"]), "detail": judge.get("detail")})
        if not judge["ok"]:
            check["detail"] = "judge_rejected"
            if cfg.limits.critic_revise and not independent:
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
                check = check_answer_evidence(assistant, gold, domain=domain, question=question)
                steps.append(
                    {
                        "step": "critic_revise",
                        "verdict": check.get("verdict"),
                        "ok": bool(check.get("ok")),
                    }
                )
                if check.get("verdict") == "mismatch":
                    check = {**check, "detail": "gold_mismatch_after_revise", "ok": False}
                elif is_bare_final(assistant):
                    check = {**check, "detail": "missing_reasoning", "ok": False}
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
                    if check["ok"] and not check["program_verified"]:
                        check["verification"] = "judge_only"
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


def gate_template_fanout(
    roles: RoleClients,
    *,
    cfg: SynthConfig,
    question: str,
    gold: str,
    domain: str = "",
    factory: ClientFactory | None = None,
) -> list[dict[str, Any]]:
    """Every fan-out teacher solves ``question`` ``limits.samples`` times, each attempt through the
    single-teacher gate (blind solve, gold check, judge, critic). Returns one attempt per call, in
    teacher-pool order, with ``teacher`` and ``teacher_sample`` set. A teacher's gold mismatch reads
    ``teacher_gold_mismatch``; ``source_gold_conflict`` stays only when no teacher matched the gold."""
    single = replace(cfg.limits, teacher_fallback=False)
    attempts: list[dict[str, Any]] = []
    for spec, teacher_roles in resolve_teacher_roles(roles, cfg, factory):
        teacher_cfg = replace(cfg, roles={**cfg.roles, "reasoning": spec.name}, limits=single)
        for teacher_sample in range(max(1, cfg.limits.samples)):
            log(f"fanout teacher={spec.name} teacher_sample={teacher_sample}")
            assistant, teachers, phash, check, hinted, controller = gate_template_row(
                teacher_roles, cfg=teacher_cfg, question=question, gold=gold, domain=domain, factory=factory
            )
            attempts.append(
                {
                    "teacher": spec.name,
                    "teacher_sample": teacher_sample,
                    "assistant": assistant,
                    "teachers": teachers,
                    "prompt_hash": phash,
                    "check": check,
                    "hinted": hinted,
                    "controller": controller,
                }
            )
    if any(a["check"].get("verdict") == "match" for a in attempts):
        for a in attempts:
            if a["check"].get("detail") == "source_gold_conflict":
                a["check"] = {**a["check"], "detail": "teacher_gold_mismatch"}
    return attempts
