"""Load synth/config.yaml: named models, role assignment, limits, publish."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from dataclasses import replace as replace_fields
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE = Path(__file__).with_name("config.yaml")
ROLE_NAMES = ("question", "reasoning", "answer")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model: str


@dataclass(frozen=True)
class PublishSettings:
    enabled: bool = True
    private: bool = True
    repo: str = ""
    sidecar: bool = True
    append: bool = True  # pull existing Hub rows, dedupe-append, then republish


@dataclass(frozen=True)
class Limits:
    n: int = 200
    samples: int = 1
    temperature: float = 0.7
    max_tokens: int = 1024
    max_pages: int = 3


@dataclass(frozen=True)
class SynthConfig:
    models: Mapping[str, ModelSpec]
    roles: Mapping[str, str | None]
    limits: Limits = field(default_factory=Limits)
    publish: PublishSettings = field(default_factory=PublishSettings)

    def model(self, name: str) -> ModelSpec:
        if name not in self.models:
            raise ValueError(f"synth model {name!r} is not one of {sorted(self.models)}")
        return self.models[name]


def load_config(path: Path = CONFIG_FILE) -> SynthConfig:
    """The config in ``path`` (default: synth/config.yaml)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = {
        name: ModelSpec(name=name, provider=row["provider"], model=row["model"])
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
    roles = {"all": all_name}
    for role in ROLE_NAMES:
        value = roles_raw.get(role)
        if value is not None and value not in models:
            raise ValueError(f"{path}: roles.{role} {value!r} is not in models")
        roles[role] = value
    lim = raw.get("limits") or {}
    pub = raw.get("publish") or {}
    return SynthConfig(
        models=models,
        roles=roles,
        limits=Limits(
            n=int(lim.get("n", 200)),
            samples=int(lim.get("samples", 1)),
            temperature=float(lim.get("temperature", 0.7)),
            max_tokens=int(lim.get("max_tokens", 1024)),
            max_pages=int(lim.get("max_pages", 3)),
        ),
        publish=PublishSettings(
            enabled=bool(pub.get("enabled", True)),
            private=bool(pub.get("private", True)),
            repo=str(pub.get("repo") or ""),
            sidecar=bool(pub.get("sidecar", True)),
            append=bool(pub.get("append", True)),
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


def apply_cli_overrides(
    cfg: SynthConfig,
    *,
    model: str | None = None,
    question_model: str | None = None,
    reasoning_model: str | None = None,
    answer_model: str | None = None,
    n: int | None = None,
    samples: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_pages: int | None = None,
    no_publish: bool = False,
    private: bool | None = None,
    public: bool = False,
    replace: bool = False,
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
    pub = cfg.publish
    if no_publish:
        pub = replace_fields(pub, enabled=False)
    if public:
        pub = replace_fields(pub, private=False)
    elif private is True:
        pub = replace_fields(pub, private=True)
    if replace:
        pub = replace_fields(pub, append=False)
    return replace_fields(cfg, roles=roles, limits=lim, publish=pub)


def teacher_record(spec: ModelSpec, *, temperature: float, text: str) -> dict[str, Any]:
    """One sidecar teacher entry for a role that ran."""
    return {
        "name": spec.name,
        "provider": spec.provider,
        "model": spec.model,
        "temperature": temperature,
        "text": text,
    }
