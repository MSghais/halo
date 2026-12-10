"""Student pass@k difficulty scoring for synth template rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from posttrain.synth.check import check_template_answer
from posttrain.synth.config import ModelSpec, SynthConfig, resolve_served, teacher_record
from posttrain.synth.log import log
from posttrain.synth.teachers import Completer, default_client_factory

EASY_PASS_RATE = 0.75
MEDIUM_PASS_RATE = 0.25

STUDENT_SYSTEM = (
    "You solve a STEM problem. At most 20 lines of reasoning. "
    "The last line MUST be exactly: Final: <answer> "
    "using plain text only (digits, e-notation, units; no LaTeX)."
)


def open_student(
    cfg: SynthConfig,
    model_name: str,
    *,
    factory=None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[Completer, ModelSpec, float, int]:
    """Chat client for the named synth model used as the pass@k student."""
    spec = cfg.model(model_name)
    factory = factory or default_client_factory
    client = factory(spec, None)
    temp = 0.7 if temperature is None else float(temperature)
    tokens = int(max_tokens if max_tokens is not None else min(1024, cfg.limits.max_tokens))
    return client, spec, temp, tokens


def difficulty_from_pass_rate(pass_rate: float) -> str:
    if pass_rate >= EASY_PASS_RATE:
        return "easy"
    if pass_rate >= MEDIUM_PASS_RATE:
        return "medium"
    return "hard"


def keep_for_band(pass_rate: float, *, drop_extremes: bool) -> bool:
    """Olmo-style: drop always-wrong and nearly-always-right when drop_extremes."""
    if not drop_extremes:
        return True
    if pass_rate <= 0.0:
        return False
    if pass_rate >= EASY_PASS_RATE:
        return False
    return True


def package_student_band(scored: Mapping[str, Any], *, drop_extremes: bool) -> dict[str, Any]:
    """Turn a ``score_pass_at_k`` result into the sidecar ``check.student`` shape."""
    out = {key: val for key, val in scored.items() if key != "student"}
    if not scored.get("ok"):
        out["keep_band"] = not drop_extremes
        if scored.get("student"):
            out["_teacher"] = scored["student"]
        return out
    rate = float(scored["pass_rate"])
    keep = keep_for_band(rate, drop_extremes=drop_extremes)
    out["keep_band"] = keep
    if not keep:
        out["detail"] = "drop_easy" if rate >= EASY_PASS_RATE else "drop_hard"
    if scored.get("student"):
        out["_teacher"] = scored["student"]
    return out


def student_band(
    *,
    question: str,
    gold: str,
    cfg: SynthConfig | None = None,
    factory=None,
    student_model: str | None = None,
    pass_k: int | None = None,
    drop_extremes: bool | None = None,
    client: Completer | None = None,
    spec: ModelSpec | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Score pass@k for the configured student; return check.student-shaped dict."""
    if client is None or spec is None:
        if cfg is None:
            raise ValueError("student_band needs cfg when client/spec are not passed")
        name = student_model or cfg.limits.student_model
        client, spec, temp, tokens = open_student(cfg, name, factory=factory)
        if temperature is None:
            temperature = temp
        if max_tokens is None:
            max_tokens = tokens
    k = int(
        pass_k
        if pass_k is not None
        else (cfg.limits.pass_k if cfg is not None else 4)
    )
    drop = (
        bool(drop_extremes)
        if drop_extremes is not None
        else (cfg.limits.drop_extremes if cfg is not None else True)
    )
    temp = 0.7 if temperature is None else float(temperature)
    default_tokens = min(1024, cfg.limits.max_tokens) if cfg is not None else 1024
    tokens = int(max_tokens if max_tokens is not None else default_tokens)
    scored = score_pass_at_k(
        client,
        question=question,
        gold=gold,
        k=k,
        spec=spec,
        temperature=temp,
        max_tokens=tokens,
    )
    return package_student_band(scored, drop_extremes=drop)


def score_pass_at_k(
    client: Completer,
    *,
    question: str,
    gold: str,
    k: int,
    spec: ModelSpec,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Draw k student answers; score each with check_template_answer against gold.

    Each rollout is stored as ``{text, verdict, length}`` so DPO can pair on-policy
    match/mismatch texts without reusing teacher attempts.
    """
    k = max(1, int(k))
    n_pass = 0
    n_unverifiable = 0
    finals: list[str | None] = []
    rollouts: list[dict[str, Any]] = []
    msgs = [
        {"role": "system", "content": STUDENT_SYSTEM},
        {"role": "user", "content": f"Question:\n{question}"},
    ]
    teacher: dict[str, Any] | None = None
    for i in range(k):
        text = client.complete(msgs, temperature=temperature, max_tokens=max_tokens) or ""
        if teacher is None:
            provider, served = resolve_served(spec)
            endpoint = getattr(client, "endpoint", None)
            if endpoint is not None:
                provider = getattr(endpoint, "provider", None) or provider
                served = getattr(endpoint, "model", None) or served
            teacher = teacher_record(
                spec,
                temperature=temperature,
                text=text,
                provider=str(provider),
                model=str(served),
            )
        check = check_template_answer(text, gold)
        verdict = str(check["verdict"])
        finals.append(check.get("final"))
        rollouts.append(
            {
                "text": text,
                "verdict": verdict,
                "length": len(text),
            }
        )
        if verdict == "unverifiable":
            n_unverifiable += 1
        elif check["ok"]:
            n_pass += 1
        log(
            f"pass@k sample={i} ok={bool(check.get('ok'))} "
            f"final={check.get('final')!r} gold={gold!r}"
        )
    n_checked = k - n_unverifiable
    if n_checked == 0:
        return {
            "method": "student_pass_at_k",
            "ok": False,
            "detail": "unverifiable",
            "pass_rate": None,
            "n_pass": 0,
            "n_try": k,
            "n_unverifiable": n_unverifiable,
            "difficulty": None,
            "finals": finals,
            "rollouts": rollouts,
            "student": teacher,
        }
    # Only program-checked samples count: a judge-only answer says nothing about difficulty.
    pass_rate = n_pass / n_checked
    difficulty = difficulty_from_pass_rate(pass_rate)
    return {
        "method": "student_pass_at_k",
        "ok": True,
        "pass_rate": pass_rate,
        "n_pass": n_pass,
        "n_try": k,
        "n_unverifiable": n_unverifiable,
        "difficulty": difficulty,
        "finals": finals,
        "rollouts": rollouts,
        "student": teacher,
    }


def annotate_pass_at_k(
    rows: Sequence[Mapping[str, Any]],
    *,
    client: Completer,
    spec: ModelSpec,
    k: int,
    temperature: float,
    max_tokens: int,
    drop_extremes: bool,
    n_limit: int | None = None,
    skip_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score unique ids that have gold via ``student_band`` packaging; skip decontam fails."""
    skip_ids = skip_ids or set()
    by_id: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid or rid in by_id:
            continue
        if rid in skip_ids:
            continue
        gold = row.get("gold")
        if gold is None or str(gold).strip() == "":
            continue
        by_id[rid] = row

    scores: dict[str, dict[str, Any]] = {}
    n_scored = 0
    for rid, row in by_id.items():
        if n_limit is not None and n_scored >= n_limit:
            break
        question = str(row.get("question") or "")
        gold = str(row.get("gold") or "")
        log(f"pass@k id={rid} k={k} q={question[:80]!r}…")
        scores[rid] = student_band(
            question=question,
            gold=gold,
            client=client,
            spec=spec,
            temperature=temperature,
            max_tokens=max_tokens,
            pass_k=k,
            drop_extremes=drop_extremes,
        )
        n_scored += 1

    id_keep: dict[str, bool] = {}
    dropped_easy = 0
    dropped_hard = 0
    band_hist: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0, "unscored": 0}
    for rid, student in scores.items():
        if not student.get("ok"):
            band_hist["unscored"] += 1
            id_keep[rid] = bool(student.get("keep_band"))
            continue
        pass_rate = float(student["pass_rate"])
        difficulty = str(student["difficulty"])
        band_hist[difficulty] = band_hist.get(difficulty, 0) + 1
        keep = bool(student.get("keep_band"))
        id_keep[rid] = keep
        if not keep:
            if pass_rate >= EASY_PASS_RATE:
                dropped_easy += 1
            else:
                dropped_hard += 1

    out: list[dict[str, Any]] = []
    seen_unscored: set[str] = set()
    for row in rows:
        side = dict(row)
        rid = str(side.get("id") or "")
        check = dict(side.get("check") or {})
        student = scores.get(rid)
        if student is None:
            if rid in skip_ids:
                check["student"] = {
                    "method": "student_pass_at_k",
                    "ok": False,
                    "detail": "skipped_decontam",
                    "keep_band": False,
                }
            else:
                # n_limit / no-gold rows: do not treat as a band drop until scored.
                check["student"] = {
                    "method": "student_pass_at_k",
                    "ok": False,
                    "detail": "unscored",
                    "keep_band": True,
                }
                if rid and rid not in seen_unscored:
                    seen_unscored.add(rid)
                    band_hist["unscored"] += 1
            side["check"] = check
            out.append(side)
            continue
        teacher = student.get("_teacher")
        student_public = {k: v for k, v in student.items() if k != "_teacher"}
        check["student"] = student_public
        if teacher:
            teachers = dict(side.get("teachers") or {})
            teachers["student"] = teacher
            side["teachers"] = teachers
        if not student_public.get("ok"):
            side["check"] = check
            out.append(side)
            continue
        # Preserve seed/teacher prior; student band is a separate learning-signal field.
        seed_diff = (
            side.get("difficulty_seed")
            or (side.get("meta") or {}).get("difficulty_seed")
            or side.get("difficulty")
            or (side.get("meta") or {}).get("difficulty")
        )
        student_diff = str(student_public.get("difficulty") or "")
        meta = dict(side.get("meta") or {})
        if seed_diff not in (None, ""):
            side["difficulty_seed"] = seed_diff
            side["difficulty"] = seed_diff
            meta["difficulty_seed"] = seed_diff
            meta["difficulty"] = seed_diff
        if student_diff:
            side["difficulty_student"] = student_diff
            meta["difficulty_student"] = student_diff
        if student_public.get("pass_rate") is not None:
            side["student_pass_rate"] = float(student_public["pass_rate"])
            meta["student_pass_rate"] = float(student_public["pass_rate"])
        side["meta"] = meta
        side["check"] = check
        out.append(side)

    kept_ids = sorted(rid for rid, keep in id_keep.items() if keep)
    stats = {
        "scored_ids": len(scores),
        "dropped_easy": dropped_easy,
        "dropped_hard": dropped_hard,
        "kept_band_ids": len(kept_ids),
        "band_histogram": band_hist,
        "kept_ids": kept_ids,
    }
    return out, stats
