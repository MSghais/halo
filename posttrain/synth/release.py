"""Validation of template SFT rows and their publication evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from posttrain.synth.check import check_template_answer, is_bare_final
from posttrain.synth.decontam import EvalCorpus, annotate_decontam, build_eval_corpus, required_benchmarks
from posttrain.synth.domains.cyber.controls import check_control_explanation
from posttrain.synth.domains.math.verification import check_math_answer
from posttrain.synth.export import group_by_id
from posttrain.synth.merge import user_fingerprint


def _attempt_errors(attempt: Mapping[str, Any]) -> list[str]:
    rid = str(attempt.get("id") or "")
    check = attempt.get("check") or {}
    errors = []
    if attempt.get("hinted") or check.get("hinted"):
        errors.append(f"{rid}: gold-conditioned solution needs an independent blind solve")
    if not (check.get("judge") or {}).get("ok"):
        errors.append(f"{rid}: missing successful reasoning judge")
    if check.get("verdict") == "mismatch":
        errors.append(f"{rid}: reference-answer conflict")
    if not check.get("ok"):
        errors.append(f"{rid}: accepted attempt has failed validation")
    if check.get("training_tokens", {}).get("ok") is False:
        errors.append(f"{rid}: exceeds target training token budget")
    if check.get("student", {}).get("keep_band") is False:
        errors.append(f"{rid}: failed student difficulty filter")
    if not check.get("final"):
        errors.append(f"{rid}: missing complete Final answer")
    if is_bare_final(str(attempt.get("assistant") or "")):
        errors.append(f"{rid}: Final answer without reasoning")
    return errors


def _filtered_out(attempt: Mapping[str, Any]) -> bool:
    """True when ``synth.filter`` removed the attempt: no export or train row carries it."""
    check = attempt.get("check") or {}
    return check.get("decontam", {}).get("ok") is False or check.get("student", {}).get("keep_band") is False


def validate_template_release(
    domain: str,
    train: Sequence[Mapping[str, Any]],
    sidecar: Sequence[Mapping[str, Any]],
    *,
    corpus: EvalCorpus | None = None,
) -> list[dict[str, Any]]:
    """Return rechecked sidecar rows; raise before publication on uncertified SFT rows.

    Recomputes reference comparisons and benchmark overlap over the entire release,
    including appended Hub rows. Existing verdicts cannot substitute for these checks.
    """
    checked: list[dict[str, Any]] = []
    for raw in sidecar:
        row = dict(raw)
        check = dict(row.get("check") or {})
        if row.get("kept") or row.get("mode") == "template" or check.get("method") == "final_answer":
            assistant = str(row.get("assistant") or "")
            question = str(row.get("question") or "")
            gold = str(row.get("gold") or "")
            fresh = (
                check_math_answer(assistant, gold, question=question)
                if domain == "math" else check_template_answer(assistant, gold)
            )
            accepted = check.get("ok") is True and fresh["verdict"] != "mismatch"
            source_conflict = check.get("detail") == "source_gold_conflict"
            check.update(fresh)
            if source_conflict:
                check["detail"] = "source_gold_conflict"
            check["ok"] = accepted
            check["program_verified"] = fresh["verdict"] == "match"
            check["verification"] = (
                "program_verified" if check["program_verified"]
                else "judge_only" if fresh["verdict"] == "unverifiable" and (check.get("judge") or {}).get("ok")
                else "unverified"
            )
            if domain == "cyber_controls" and accepted:
                check = check_control_explanation(question, assistant, check)
            row["check"] = check
        checked.append(row)

    by_id = group_by_id(checked)
    seen: set[str] = set()
    train_ids = {str(row.get("id") or "") for row in train}
    errors = [
        error for row in checked
        if row.get("kept") and (str(row.get("id") or "") in train_ids or not _filtered_out(row))
        for error in _attempt_errors(row)
    ]
    for row in train:
        rid = str(row.get("id") or "")
        messages = row.get("messages")
        if not rid or not isinstance(messages, list) or len(messages) != 2 or any(
            not isinstance(turn, Mapping) for turn in messages
        ):
            errors.append(f"{rid or '<missing id>'}: expected user/assistant messages")
            continue
        if [turn.get("role") for turn in messages] != ["user", "assistant"]:
            errors.append(f"{rid}: expected user/assistant roles")
            continue
        fingerprint = user_fingerprint(row)
        if fingerprint in seen:
            errors.append(f"{rid}: duplicate question")
        seen.add(fingerprint)
        candidates = [
            attempt for attempt in by_id.get(rid, [])
            if attempt.get("kept")
            and attempt.get("question") == messages[0].get("content")
            and attempt.get("assistant") == messages[1].get("content")
        ]
        if not candidates:
            errors.append(f"{rid}: no matching accepted sidecar attempt")
            continue
    if errors:
        raise ValueError(
            "template release validation failed: " + "; ".join(errors[:10])
            + ". Revalidate the full dataset and use --replace for a reviewed cleanup."
        )

    corpus = corpus if corpus is not None else build_eval_corpus(domain)
    expected = required_benchmarks(domain)
    if (
        not corpus.complete or corpus.source != "hub" or not expected or not corpus.n_docs
        or set(corpus.required_benchmarks) != set(expected)
        or set(corpus.loaded_benchmarks) != set(expected)
    ):
        raise ValueError("template publication requires a complete Hub benchmark corpus")
    annotated, _ = annotate_decontam(checked, corpus)
    rejected = {
        str(row.get("id") or "") for row in annotated
        if not (row.get("check") or {}).get("decontam", {}).get("ok")
    }
    blocked = sorted({str(row.get("id") or "") for row in train} & rejected)
    if blocked:
        raise ValueError(
            f"template release contains contaminated or duplicate questions: {blocked[:10]}; "
            "run synth.filter and review the replacement before publishing"
        )
    return annotated
