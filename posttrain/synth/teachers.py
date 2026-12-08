"""Resolve named synth models to ChatClient instances and run a role chain."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from posttrain.providers import ChatClient, resolve_endpoint
from posttrain.synth.check import assemble_assistant
from posttrain.synth.config import ModelSpec, SynthConfig, resolve_roles, resolve_served, teacher_record


class Completer(Protocol):
    def complete(
        self,
        prompt: str | list[dict],
        *,
        response_format: dict | None = None,
        reasoning_effort: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...


ClientFactory = Callable[[ModelSpec], Completer]


def default_client_factory(spec: ModelSpec) -> ChatClient:
    provider, served = resolve_served(spec)
    endpoint = resolve_endpoint(provider, model=served)
    return ChatClient(endpoint)


def _live_provider_model(client: Completer, spec: ModelSpec) -> tuple[str, str]:
    """Provider + served id actually used for the call (Endpoint when present)."""
    endpoint = getattr(client, "endpoint", None)
    if endpoint is not None:
        provider = getattr(endpoint, "provider", None) or spec.provider
        model = getattr(endpoint, "model", None) or spec.model
        return str(provider), str(model)
    provider, served = resolve_served(spec)
    return provider, served


@dataclass
class RoleClients:
    """One completer per role, with the model specs used for the sidecar."""

    specs: Mapping[str, ModelSpec]
    clients: Mapping[str, Completer]
    temperature: float
    max_tokens: int

    def split_answer(self) -> bool:
        """True when reasoning and answer use different named models."""
        return self.specs["reasoning"].name != self.specs["answer"].name

    def call(self, role: str, messages: list[dict]) -> tuple[str, dict[str, Any]]:
        from posttrain.synth.log import log

        client = self.clients[role]
        spec = self.specs[role]
        text = client.complete(
            messages, temperature=self.temperature, max_tokens=self.max_tokens
        )
        provider, served = _live_provider_model(client, spec)
        preview = (text or "").replace("\n", "\\n")
        if len(preview) > 160:
            preview = preview[:160] + "…"
        log(
            f"role={role} name={spec.name} provider={provider} model={served} "
            f"chars={len(text or '')} preview={preview!r}"
        )
        return text, teacher_record(
            spec,
            temperature=self.temperature,
            text=text,
            provider=provider,
            model=served,
        )


def open_roles(cfg: SynthConfig, *, factory: ClientFactory | None = None) -> RoleClients:
    """Clients for every role. An unknown model name already failed in resolve_roles."""
    factory = factory or default_client_factory
    specs = resolve_roles(cfg)
    clients = {role: factory(specs[role]) for role in ("question", "reasoning", "answer")}
    return RoleClients(
        specs=specs,
        clients=clients,
        temperature=cfg.limits.temperature,
        max_tokens=cfg.limits.max_tokens,
    )


def prompt_hash(messages: list[dict]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def run_template_chain(
    roles: RoleClients,
    *,
    question: str,
    gold: str,
) -> tuple[str, dict[str, dict[str, Any]], str]:
    """Worked solution that must end on ``gold``. Gold is for the teacher only, never the student row."""
    from posttrain.synth.check import extract_final
    from posttrain.synth.log import log

    teachers: dict[str, dict[str, Any]] = {}
    split = roles.split_answer()
    if split:
        reason_msgs = [
            {
                "role": "system",
                "content": (
                    "You write a short worked solution for a physics problem that arrives at "
                    "a known answer. At most 20 lines. Do not write a Final: line."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Target answer (do not contradict this):\n{gold}"
                ),
            },
        ]
        reasoning, teachers["reasoning"] = roles.call("reasoning", reason_msgs)
        answer_msgs = [
            {
                "role": "system",
                "content": (
                    "Reply with exactly one line: Final: <answer>. "
                    "Copy the target answer in plain text (no LaTeX)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\nWorked solution:\n{reasoning}\n\n"
                    f"Target answer:\n{gold}"
                ),
            },
        ]
        answer_line, teachers["answer"] = roles.call("answer", answer_msgs)
        assistant = assemble_assistant(reasoning=reasoning, answer_line=answer_line, split=True)
        return assistant, teachers, prompt_hash(reason_msgs)

    msgs = [
        {
            "role": "system",
            "content": (
                "You write a short worked solution for a physics problem that arrives at "
                "a known answer. At most 20 lines of reasoning. "
                "The last line MUST be exactly: Final: <answer> "
                "using plain text only (digits, e-notation, units; no LaTeX)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Target answer (your Final: line must match this):\n{gold}"
            ),
        },
    ]
    text, teachers["reasoning"] = roles.call("reasoning", msgs)
    if extract_final(text) is None:
        log(f"no Final: in first reply ({len(text)} chars); forcing Final: line")
        follow = [
            {
                "role": "system",
                "content": "Reply with exactly one line: Final: <answer>. Plain text, no LaTeX.",
            },
            {
                "role": "user",
                "content": (
                    f"Previous reply was missing Final:. "
                    f"Emit only: Final: {gold}"
                ),
            },
        ]
        line, teachers["answer"] = roles.call("answer", follow)
        text = assemble_assistant(reasoning=text, answer_line=line or f"Final: {gold}", split=True)
    else:
        teachers["answer"] = dict(teachers["reasoning"])
    return text, teachers, prompt_hash(msgs)


def run_grounded_chain(
    roles: RoleClients,
    *,
    excerpt: str,
    label_type: str,
    persona: str,
    citation_id: str,
    support_span: str,
    question: str | None,
    use_question_model: bool,
) -> tuple[str, str, dict[str, dict[str, Any]], str]:
    """Question (optional) + assistant for a grounded seed. Returns question, assistant, teachers, hash."""
    teachers: dict[str, dict[str, Any]] = {}
    q = question or ""
    if use_question_model:
        q_msgs = [
            {
                "role": "system",
                "content": (
                    "Tu écris une seule question en français pour un exercice open-book. "
                    f"Type d'étiquette: {label_type}. Persona: {persona}. "
                    f"La question doit citer {citation_id}. Réponds uniquement par la question."
                ),
            },
            {"role": "user", "content": f"Extrait:\n{excerpt}"},
        ]
        q, teachers["question"] = roles.call("question", q_msgs)
        q = q.strip()
        hash_msgs = q_msgs
    else:
        hash_msgs = [{"role": "user", "content": q}]

    split = roles.split_answer()
    span_note = (
        f"Pour une réponse de type answer, copie verbatim ce support_span: {support_span!r}."
        if label_type == "answer" and support_span
        else ""
    )
    if split:
        reason_msgs = [
            {
                "role": "system",
                "content": (
                    "Tu rédiges la réponse assistante en français pour un exercice open-book. "
                    f"label_type={label_type}. Mentionne {citation_id}. "
                    "N'écris pas de ligne Final:. "
                    + span_note
                ),
            },
            {
                "role": "user",
                "content": f"Document:\n{excerpt}\n\nQuestion ({persona}): {q}",
            },
        ]
        reasoning, teachers["reasoning"] = roles.call("reasoning", reason_msgs)
        if label_type == "answer":
            answer_msgs = [
                {
                    "role": "system",
                    "content": (
                        "À partir de l'extrait et du raisonnement, écris la réponse finale "
                        f"qui cite {citation_id} et reprend le support_span. "
                        "Réponds uniquement par le texte de la réponse."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Extrait:\n{excerpt}\n\nQuestion: {q}\n\n"
                        f"Raisonnement:\n{reasoning}\n\nsupport_span: {support_span}"
                    ),
                },
            ]
            answer_text, teachers["answer"] = roles.call("answer", answer_msgs)
            assistant = answer_text.strip()
            if citation_id not in assistant and support_span:
                assistant = f"D'après {citation_id}: {support_span}"
        else:
            assistant = reasoning
            teachers["answer"] = dict(teachers["reasoning"])
        return q, assistant, teachers, prompt_hash(hash_msgs)

    msgs = [
        {
            "role": "system",
            "content": (
                "Tu rédiges la réponse assistante en français pour un exercice open-book. "
                f"label_type={label_type}. Mentionne {citation_id}. "
                + span_note
            ),
        },
        {
            "role": "user",
            "content": f"Document:\n{excerpt}\n\nQuestion ({persona}): {q}",
        },
    ]
    text, teachers["reasoning"] = roles.call("reasoning", msgs)
    teachers["answer"] = dict(teachers["reasoning"])
    return q, text, teachers, prompt_hash(msgs)
