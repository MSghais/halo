"""Load synth/config.yaml: named models, role assignment, decision calls, limits, publish, sandbox."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import replace as replace_fields
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE = Path(__file__).with_name("config.yaml")
ROLE_NAMES = ("question", "reasoning", "answer")
DECISION_NAMES = ("judge", "label")


@dataclass(frozen=True)
class ModelSpec:
    """Canonical synth teacher. ``name`` is the dataset identity; ``served`` maps provider → API id."""

    name: str
    provider: str
    model: str
    served: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.served:
            object.__setattr__(self, "served", {self.provider: self.model})


@dataclass(frozen=True)
class DecisionCall:
    """One keep/drop decision: the named model and the provider to call it through."""

    model: str
    provider: str


@dataclass(frozen=True)
class Decisions:
    """Decision calls by name, with the deterministic sampling they share."""

    calls: Mapping[str, DecisionCall]
    temperature: float = 0.0
    max_tokens: int = 2048
    reasoning_effort: str = "low"


@dataclass(frozen=True)
class PublishSettings:
    enabled: bool = True
    private: bool = True
    repo: str = ""
    sidecar: bool = True
    append: bool = True  # pull existing Hub rows, dedupe-append, then republish
    allow_share_alike: bool = False  # permit cc-by-sa rows on the Hub card


@dataclass(frozen=True)
class Limits:
    n: int = 200
    samples: int = 1
    temperature: float = 0.7
    max_tokens: int = 1024
    max_pages: int = 3
    seed: int = 0
    offset: int = 0
    sample_all: bool = False
    judge: bool = True
    teacher_fallback: bool = True
    independent_teacher: str | None = None
    teacher_fanout: bool = False  # every teacher_pool member solves every seed, ``samples`` times each
    rerun_known: bool = False  # solve seeds already in the local or Hub dataset again
    critic_revise: bool = True
    student_model: str = "inkling-2-small"
    score_student: bool = False
    pass_k: int = 4
    drop_extremes: bool = True


@dataclass(frozen=True)
class SandboxSettings:
    """Docker sandbox that runs teacher-written code (code mode)."""

    image: str = "python:3.12-slim"
    timeout_s: int = 10
    memory: str = "256m"


@dataclass(frozen=True)
class SynthConfig:
    models: Mapping[str, ModelSpec]
    roles: Mapping[str, Any]  # role→name; teacher_pool→list[str]
    decisions: Decisions
    limits: Limits = field(default_factory=Limits)
    publish: PublishSettings = field(default_factory=PublishSettings)
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)

    def model(self, name: str) -> ModelSpec:
        if name not in self.models:
            raise ValueError(f"synth model {name!r} is not one of {sorted(self.models)}")
        return self.models[name]


def parse_model_row(name: str, row: Mapping[str, Any], *, path: Path | str = CONFIG_FILE) -> ModelSpec:
    """Legacy ``provider``+``model``, or ``served`` map (+ optional default ``provider``)."""
    served_raw = row.get("served")
    if isinstance(served_raw, Mapping) and served_raw:
        served = {str(k): str(v) for k, v in served_raw.items() if v}
        if not served:
            raise ValueError(f"{path}: models.{name}.served has no provider ids")
        preferred = str(row.get("provider") or next(iter(served)))
        if preferred not in served:
            raise ValueError(
                f"{path}: models.{name}.provider {preferred!r} is not in served "
                f"{sorted(served)}"
            )
        return ModelSpec(
            name=name,
            provider=preferred,
            model=served[preferred],
            served=served,
        )
    provider = row.get("provider")
    model = row.get("model")
    if not provider or not model:
        raise ValueError(
            f"{path}: models.{name} needs provider+model or a non-empty served map"
        )
    return ModelSpec(
        name=name,
        provider=str(provider),
        model=str(model),
        served={str(provider): str(model)},
    )


def resolve_served(
    spec: ModelSpec,
    *,
    provider: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Pick ``(provider, served_model_id)`` for an API call.

    Uses ``provider`` when given, else ``spec.provider`` when that key is in ``served``,
    else the first served provider whose ``api_key_env`` is set in ``env``, else raises.
    """
    served = dict(spec.served) or {spec.provider: spec.model}
    if provider is not None:
        if provider not in served:
            raise ValueError(
                f"model {spec.name!r} has no served id for provider {provider!r}; "
                f"have {sorted(served)}"
            )
        return provider, served[provider]

    preferred = spec.provider if spec.provider in served else next(iter(served))
    # Prefer the configured default when its key is present (or when we cannot check keys).
    env = env if env is not None else os.environ
    try:
        from posttrain.providers.endpoints import load_providers  # noqa: PLC0415

        providers = load_providers()
    except Exception:  # noqa: BLE001 — config may load without providers.yaml in odd tests
        return preferred, served[preferred]

    def _has_key(prov: str) -> bool:
        row = providers.get(prov) or {}
        key_env = row.get("api_key_env")
        return bool(key_env and env.get(str(key_env)))

    if preferred in served and _has_key(preferred):
        return preferred, served[preferred]
    for prov, mid in served.items():
        if _has_key(prov):
            return prov, mid
    # Fall back to preferred even without a key so callers get a clear auth error later.
    if preferred in served:
        return preferred, served[preferred]
    raise ValueError(f"model {spec.name!r} has an empty served map")


def parse_decisions(
    raw: Mapping[str, Any], models: Mapping[str, ModelSpec], *, path: Path | str = CONFIG_FILE
) -> Decisions:
    """The ``decisions`` block. Every name in DECISION_NAMES needs a model from ``models`` and a
    provider that model's ``served`` map lists; a missing provider means the model's default."""
    calls: dict[str, DecisionCall] = {}
    for name in DECISION_NAMES:
        row = raw.get(name) or {}
        model = row.get("model")
        if not model:
            raise ValueError(f"{path}: decisions.{name}.model must name a model")
        if model not in models:
            raise ValueError(f"{path}: decisions.{name}.model {model!r} is not in models")
        provider = str(row.get("provider") or models[model].provider)
        if provider not in models[model].served:
            raise ValueError(
                f"{path}: decisions.{name}.provider {provider!r} does not serve {model!r}; "
                f"its served map has {sorted(models[model].served)}"
            )
        calls[name] = DecisionCall(model=str(model), provider=provider)
    return Decisions(
        calls=calls,
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning_effort=str(raw.get("reasoning_effort") or ""),
    )


def load_config(path: Path = CONFIG_FILE) -> SynthConfig:
    """The config in ``path`` (default: synth/config.yaml)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = {
        name: parse_model_row(name, row or {}, path=path)
        for name, row in (raw.get("models") or {}).items()
    }
    if not models:
        raise ValueError(f"{path}: models must name at least one API writer")
    roles_raw = dict(raw.get("roles") or {})
    all_name = roles_raw.get("all")
    if not all_name:
        raise ValueError(f"{path}: roles.all must name a model")
    if all_name not in models:
        raise ValueError(f"{path}: roles.all {all_name!r} is not in models")
    roles: dict[str, Any] = {"all": all_name}
    for role in ROLE_NAMES:
        value = roles_raw.get(role)
        if value is not None and value not in models:
            raise ValueError(f"{path}: roles.{role} {value!r} is not in models")
        roles[role] = value
    pool_raw = roles_raw.get("teacher_pool")
    if pool_raw is None:
        pool = [str(all_name)]
    elif isinstance(pool_raw, list):
        pool = [str(x) for x in pool_raw if x]
    else:
        raise ValueError(f"{path}: roles.teacher_pool must be a list of model names")
    for name in pool:
        if name not in models:
            raise ValueError(f"{path}: roles.teacher_pool member {name!r} is not in models")
    roles["teacher_pool"] = pool
    lim = raw.get("limits") or {}
    pub = raw.get("publish") or {}
    box = raw.get("sandbox") or {}
    student = str(lim.get("student_model") or "inkling-2-small")
    if student not in models:
        raise ValueError(f"{path}: limits.student_model {student!r} is not in models")
    return SynthConfig(
        models=models,
        roles=roles,
        decisions=parse_decisions(raw.get("decisions") or {}, models, path=path),
        limits=Limits(
            n=int(lim.get("n", 200)),
            samples=int(lim.get("samples", 1)),
            temperature=float(lim.get("temperature", 0.7)),
            max_tokens=int(lim.get("max_tokens", 1024)),
            max_pages=int(lim.get("max_pages", 3)),
            seed=int(lim.get("seed", 0)),
            offset=int(lim.get("offset", 0)),
            sample_all=bool(lim.get("sample_all", False)),
            judge=bool(lim.get("judge", True)),
            teacher_fallback=bool(lim.get("teacher_fallback", True)),
            teacher_fanout=bool(lim.get("teacher_fanout", False)),
            rerun_known=bool(lim.get("rerun_known", False)),
            critic_revise=bool(lim.get("critic_revise", True)),
            student_model=student,
            score_student=bool(lim.get("score_student", False)),
            pass_k=int(lim.get("pass_k", 4)),
            drop_extremes=bool(lim.get("drop_extremes", True)),
        ),
        publish=PublishSettings(
            enabled=bool(pub.get("enabled", True)),
            private=bool(pub.get("private", True)),
            repo=str(pub.get("repo") or ""),
            sidecar=bool(pub.get("sidecar", True)),
            append=bool(pub.get("append", True)),
            allow_share_alike=bool(pub.get("allow_share_alike", False)),
        ),
        sandbox=SandboxSettings(
            image=str(box.get("image") or SandboxSettings.image),
            timeout_s=int(box.get("timeout_s", SandboxSettings.timeout_s)),
            memory=str(box.get("memory") or SandboxSettings.memory),
        ),
    )


def resolve_roles(cfg: SynthConfig) -> dict[str, ModelSpec]:
    """Model for each role: an empty role uses ``roles.all``."""
    default = cfg.model(cfg.roles["all"])  # type: ignore[arg-type]
    out: dict[str, ModelSpec] = {}
    for role in ROLE_NAMES:
        name = cfg.roles.get(role) or cfg.roles["all"]
        out[role] = cfg.model(name)  # type: ignore[arg-type]
    out["all"] = default
    return out


def resolve_teacher_pool(cfg: SynthConfig) -> list[ModelSpec]:
    """Ordered teacher specs for blind-solve fallback (deduped, primary first)."""
    primary = (cfg.roles.get("reasoning") or cfg.roles["all"])
    names: list[str] = []
    for name in [str(primary), *(cfg.roles.get("teacher_pool") or [])]:
        if name and name not in names:
            names.append(str(name))
    return [cfg.model(n) for n in names]


def resolve_independent_teacher(cfg: SynthConfig) -> ModelSpec | None:
    """Require two standalone solvers and a separate judge before any provider calls."""
    name = cfg.limits.independent_teacher
    if not name:
        return None
    if not cfg.limits.judge:
        raise ValueError("Independent verification requires a reasoning judge")
    roles = resolve_roles(cfg)
    if roles["answer"] != roles["reasoning"]:
        raise ValueError("Independent verification requires a single writer per solution")
    second = cfg.model(name)
    judge = cfg.model(cfg.decisions.calls["judge"].model)
    seen: set[str] = set()
    for spec in (roles["reasoning"], second, judge):
        ids = {spec.name, spec.model, *spec.served.values()}
        if seen.intersection(ids):
            raise ValueError("Independent verification requires distinct solvers and judge")
        seen.update(ids)
    return second


def resolve_fanout_teachers(cfg: SynthConfig) -> list[ModelSpec]:
    """The teachers a fan-out run asks on every seed: the whole pool, primary first. Raises when
    the pool has one member, or when the judge is one of the teachers it grades."""
    pool = resolve_teacher_pool(cfg)
    if len(pool) < 2:
        raise ValueError("teacher_fanout needs at least two teachers: set roles.teacher_pool or --teacher-pool")
    if cfg.limits.independent_teacher:
        raise ValueError("teacher_fanout and independent_teacher are separate modes; pick one")
    if not cfg.limits.judge:
        raise ValueError("teacher_fanout compares teachers through the judge; drop --no-judge")
    judge = cfg.model(cfg.decisions.calls["judge"].model)
    judge_ids = {judge.name, judge.model, *judge.served.values()}
    graded = [spec.name for spec in pool if judge_ids & {spec.name, spec.model, *spec.served.values()}]
    if graded:
        raise ValueError(
            f"judge {judge.name!r} is also a fan-out teacher ({graded}) and would grade its own answers; "
            "pass --judge-model with a model outside --teacher-pool"
        )
    return pool


def resolve_decisions(cfg: SynthConfig) -> dict[str, tuple[ModelSpec, str]]:
    """Decision name -> (model spec, provider to call it through)."""
    return {name: (cfg.model(call.model), call.provider) for name, call in cfg.decisions.calls.items()}


def apply_cli_overrides(
    cfg: SynthConfig,
    *,
    model: str | None = None,
    question_model: str | None = None,
    reasoning_model: str | None = None,
    answer_model: str | None = None,
    judge_model: str | None = None,
    label_model: str | None = None,
    n: int | None = None,
    samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_pages: int | None = None,
    no_publish: bool = False,
    private: bool | None = None,
    public: bool = False,
    replace: bool = False,
    seed: int | None = None,
    offset: int | None = None,
    sample_all: bool | None = None,
    no_judge: bool = False,
    teacher_pool: list[str] | None = None,
    no_teacher_fallback: bool = False,
    teacher_fanout: bool | None = None,
    rerun_known: bool | None = None,
    no_critic_revise: bool = False,
    student_model: str | None = None,
    score_student: bool | None = None,
    pass_k: int | None = None,
    drop_extremes: bool | None = None,
) -> SynthConfig:
    """A copy of ``cfg`` with CLI flags applied. Unknown model names raise ValueError."""
    roles = dict(cfg.roles)
    if model is not None:
        cfg.model(model)
        roles["all"] = model
    if question_model is not None:
        cfg.model(question_model)
        roles["question"] = question_model
    if reasoning_model is not None:
        cfg.model(reasoning_model)
        roles["reasoning"] = reasoning_model
    if answer_model is not None:
        cfg.model(answer_model)
        roles["answer"] = answer_model
    if teacher_pool is not None:
        for name in teacher_pool:
            cfg.model(name)
        roles["teacher_pool"] = list(teacher_pool)
    calls = dict(cfg.decisions.calls)
    for name, value in (("judge", judge_model), ("label", label_model)):
        if value is not None:
            spec = cfg.model(value)
            # Keep the configured provider when the new model has it, else use the model's default.
            provider = calls[name].provider if calls[name].provider in spec.served else spec.provider
            calls[name] = DecisionCall(model=value, provider=provider)
    decisions = replace_fields(cfg.decisions, calls=calls)
    lim = cfg.limits
    if n is not None:
        lim = replace_fields(lim, n=n)
    if samples is not None:
        lim = replace_fields(lim, samples=samples)
    if temperature is not None:
        lim = replace_fields(lim, temperature=temperature)
    if max_tokens is not None:
        lim = replace_fields(lim, max_tokens=max_tokens)
    if max_pages is not None:
        lim = replace_fields(lim, max_pages=max_pages)
    if seed is not None:
        lim = replace_fields(lim, seed=seed)
    if offset is not None:
        lim = replace_fields(lim, offset=offset)
    if sample_all is not None:
        lim = replace_fields(lim, sample_all=sample_all)
    if no_judge:
        lim = replace_fields(lim, judge=False)
    if no_teacher_fallback:
        lim = replace_fields(lim, teacher_fallback=False)
    if teacher_fanout is not None:
        lim = replace_fields(lim, teacher_fanout=teacher_fanout)
    if rerun_known is not None:
        lim = replace_fields(lim, rerun_known=rerun_known)
    if no_critic_revise:
        lim = replace_fields(lim, critic_revise=False)
    if student_model is not None:
        cfg.model(student_model)
        lim = replace_fields(lim, student_model=student_model)
    if score_student is not None:
        lim = replace_fields(lim, score_student=score_student)
    if pass_k is not None:
        lim = replace_fields(lim, pass_k=pass_k)
    if drop_extremes is not None:
        lim = replace_fields(lim, drop_extremes=drop_extremes)
    pub = cfg.publish
    if no_publish:
        pub = replace_fields(pub, enabled=False)
    if public:
        pub = replace_fields(pub, private=False)
    elif private is True:
        pub = replace_fields(pub, private=True)
    if replace:
        pub = replace_fields(pub, append=False)
    return replace_fields(cfg, roles=roles, decisions=decisions, limits=lim, publish=pub)


def teacher_record(
    spec: ModelSpec,
    *,
    temperature: float,
    text: str,
    provider: str | None = None,
    model: str | None = None,
    thinking: str = "",
) -> dict[str, Any]:
    """One sidecar teacher entry. ``name`` is canonical; ``provider``/``model`` are the live call;
    ``thinking`` is the provider's separate reasoning trace, kept only when it sent one."""
    live_provider = provider or spec.provider
    live_model = model or spec.model
    record = {
        "name": spec.name,
        "provider": live_provider,
        "model": live_model,
        "temperature": temperature,
        "text": text,
    }
    if thinking:
        record["thinking"] = thinking
    return record
