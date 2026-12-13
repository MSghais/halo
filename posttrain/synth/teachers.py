"""Resolve named synth models to ChatClient instances, run a role chain and the decision calls."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from posttrain.datasets.fr_regulated.verify import ALLOWED_LABELS
from posttrain.providers import ChatClient, resolve_endpoint
from posttrain.providers.client import ChatReply
from posttrain.synth.check import assemble_assistant, extract_final, parse_json_verdict
from posttrain.synth.config import (
    Decisions,
    ModelSpec,
    SynthConfig,
    resolve_decisions,
    resolve_roles,
    resolve_served,
    teacher_record,
)
from posttrain.synth.log import log

JUDGE_VERDICTS = ("supported", "unsupported")
JUDGE_SCORES = (1, 2, 3, 4, 5)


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


@runtime_checkable
class ReplyCompleter(Protocol):
    """A completer that also returns the provider's separate reasoning trace."""

    def complete_reply(
        self,
        prompt: str | list[dict],
        *,
        response_format: dict | None = None,
        reasoning_effort: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatReply: ...


ClientFactory = Callable[[ModelSpec, str | None], Completer]


def default_client_factory(spec: ModelSpec, provider: str | None = None) -> ChatClient:
    """A client for ``spec`` through ``provider``, else the provider ``resolve_served`` picks."""
    provider, served = resolve_served(spec, provider=provider)
    endpoint = resolve_endpoint(provider, model=served)
    return ChatClient(endpoint)


def _verdict_format(
    name: str, key: str, values: tuple[str, ...], *, scored: bool = False
) -> dict[str, Any]:
    """A strict JSON-schema response_format: ``{key: one of values, "reason": str}``, plus an
    integer ``score`` in JUDGE_SCORES when ``scored``."""
    properties: dict[str, Any] = {key: {"type": "string", "enum": list(values)}, "reason": {"type": "string"}}
    if scored:
        properties["score"] = {"type": "integer", "enum": list(JUDGE_SCORES)}
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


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
    """One completer per role and per decision, with the model specs used for the sidecar."""

    specs: Mapping[str, ModelSpec]
    clients: Mapping[str, Completer]
    temperature: float
    max_tokens: int
    decision_specs: Mapping[str, ModelSpec] = field(default_factory=dict)
    decision_clients: Mapping[str, Completer] = field(default_factory=dict)
    decisions: Decisions = field(default_factory=lambda: Decisions(calls={}))

    def split_answer(self) -> bool:
        """True when reasoning and answer use different named models."""
        return self.specs["reasoning"].name != self.specs["answer"].name

    def call(self, role: str, messages: list[dict]) -> tuple[str, dict[str, Any]]:
        client = self.clients[role]
        spec = self.specs[role]
        thinking = ""
        if isinstance(client, ReplyCompleter):
            reply = client.complete_reply(messages, temperature=self.temperature, max_tokens=self.max_tokens)
            text, thinking = reply.text, reply.thinking
        else:
            text = client.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)
        provider, served = _live_provider_model(client, spec)
        preview = (text or "").replace("\n", "\\n")
        if len(preview) > 160:
            preview = preview[:160] + "…"
        log(
            f"role={role} name={spec.name} provider={provider} model={served} "
            f"chars={len(text or '')} thinking_chars={len(thinking)} preview={preview!r}"
        )
        return text, teacher_record(
            spec,
            temperature=self.temperature,
            text=text,
            provider=provider,
            model=served,
            thinking=thinking,
        )

    def decide(
        self, name: str, messages: list[dict], response_format: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """The decision model's JSON verdict (``None`` when the reply is not a JSON object)
        and its sidecar teacher record. Raises KeyError when no client was opened for ``name``."""
        if name not in self.decision_clients:
            raise KeyError(f"no client for decision {name!r}: open_roles opens one per decisions entry")
        client = self.decision_clients[name]
        spec = self.decision_specs[name]
        text = client.complete(
            messages,
            response_format=response_format,
            reasoning_effort=self.decisions.reasoning_effort,
            temperature=self.decisions.temperature,
            max_tokens=self.decisions.max_tokens,
        )
        provider, served = _live_provider_model(client, spec)
        verdict = parse_json_verdict(text)
        log(f"decision={name} name={spec.name} provider={provider} model={served} verdict={verdict!r}")
        return verdict, teacher_record(
            spec, temperature=self.decisions.temperature, text=text, provider=provider, model=served
        )


def open_roles(cfg: SynthConfig, *, factory: ClientFactory | None = None) -> RoleClients:
    """Clients for every role and every decision call. An unknown model name already failed in
    load_config; decision clients are opened only when ``limits.judge`` is on."""
    factory = factory or default_client_factory
    specs = resolve_roles(cfg)
    clients = {role: factory(specs[role], None) for role in ("question", "reasoning", "answer")}
    decision_calls = resolve_decisions(cfg) if cfg.limits.judge else {}
    return RoleClients(
        specs=specs,
        clients=clients,
        temperature=cfg.limits.temperature,
        max_tokens=cfg.limits.max_tokens,
        decision_specs={name: spec for name, (spec, _) in decision_calls.items()},
        decision_clients={name: factory(spec, provider) for name, (spec, provider) in decision_calls.items()},
        decisions=cfg.decisions,
    )


def prompt_hash(messages: list[dict]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def run_template_chain(
    roles: RoleClients,
    *,
    question: str,
    gold: str | None = None,
) -> tuple[str, dict[str, dict[str, Any]], str]:
    """Blind worked solution (no gold). If ``gold`` is set, this is a hinted retry that may see gold."""
    teachers: dict[str, dict[str, Any]] = {}
    hinted = gold is not None and str(gold).strip() != ""
    split = roles.split_answer()
    if split:
        reason_system = (
            "You write a concise, complete worked solution for a STEM problem. Use only necessary equations, substitutions and unit conversions. Do not repeat the question or add redundant explanations. "
            "Do not write a Final: line."
        )
        if hinted:
            reason_user = (
                f"Question:\n{question}\n\n"
                f"Hint (use only if your own solve is stuck; still show real steps):\n{gold}"
            )
        else:
            reason_user = f"Question:\n{question}"
        reason_msgs = [
            {"role": "system", "content": reason_system},
            {"role": "user", "content": reason_user},
        ]
        reasoning, teachers["reasoning"] = roles.call("reasoning", reason_msgs)
        answer_msgs = [
            {
                "role": "system",
                "content": (
                    "From the worked solution only, reply with exactly one line: "
                    "Final: <answer> in plain text (no LaTeX). Do not invent a new answer "
                    "that the solution does not support."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nWorked solution:\n{reasoning}",
            },
        ]
        answer_line, teachers["answer"] = roles.call("answer", answer_msgs)
        assistant = assemble_assistant(reasoning=reasoning, answer_line=answer_line, split=True)
        return assistant, teachers, prompt_hash(reason_msgs)

    if hinted:
        user_content = (
            f"Question:\n{question}\n\n"
            f"A reference answer is {gold}. Solve the problem with real steps; "
            f"your Final: line should match only if your solve agrees."
        )
    else:
        user_content = f"Question:\n{question}"
    msgs = [
        {
            "role": "system",
            "content": (
                "You write a concise, complete worked solution for a STEM problem. "
                "Use only necessary equations, substitutions and unit conversions. "
                "Do not repeat the question or add redundant explanations. "
                "Show the steps that reach the answer before the Final: line, also for a multiple-choice question. "
                "The last line MUST be exactly: Final: <answer> "
                "using plain text only (digits, e-notation, units; no LaTeX)."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    text, teachers["reasoning"] = roles.call("reasoning", msgs)
    if extract_final(text) is None:
        log(f"no Final: in reply ({len(text)} chars); asking teacher for its own Final: line")
        follow = [
            {
                "role": "system",
                "content": (
                    "Reply with exactly one line: Final: <answer>. "
                    "Use only the answer supported by your previous reasoning. Plain text, no LaTeX."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Previous reply was missing Final:. "
                    f"Here was your reasoning:\n{text}\n\n"
                    "Emit only Final: <your answer from that reasoning>."
                ),
            },
        ]
        line, teachers["answer"] = roles.call("answer", follow)
        if not (line or "").strip():
            # No rescue with gold — leave without Final: so the check fails.
            teachers["answer"] = dict(teachers["reasoning"])
        else:
            text = assemble_assistant(reasoning=text, answer_line=line, split=True)
    else:
        teachers["answer"] = dict(teachers["reasoning"])
    return text, teachers, prompt_hash(msgs)


def judge_reasoning_supports_final(
    roles: RoleClients,
    *,
    question: str,
    assistant: str,
) -> dict[str, Any]:
    """The ``judge`` decision: do the worked steps support the Final: line, and how good is the
    solution on a 1-5 scale (``score``, None when missing)? A reply that is not the requested JSON
    counts as a rejection; the score never decides the verdict."""
    final = extract_final(assistant) or ""
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a strict grader of worked STEM solutions. Verdict supported only if "
                "each step follows from the question and the previous steps and they reach the "
                "Final answer. Verdict unsupported if a step is wrong, a constant or value is "
                "invented to force the result, or the steps reach a different answer. "
                "Score the solution from 1 to 5: 1 wrong or unsupported, 2 major gaps, 3 correct "
                "but thin or padded, 4 correct and clear, 5 correct, complete and concise. "
                'Reply with JSON: {"verdict": "supported" | "unsupported", "reason": "<one sentence>", '
                '"score": <1-5>}.'
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nAssistant:\n{assistant}\n\nFinal: {final}",
        },
    ]
    verdict, teacher = roles.decide(
        "judge", msgs, _verdict_format("judge", "verdict", JUDGE_VERDICTS, scored=True)
    )
    value = (verdict or {}).get("verdict")
    score = (verdict or {}).get("score")
    return {
        "method": "llm_judge",
        "ok": value == "supported",
        "verdict": value,
        "score": score if type(score) is int and score in JUDGE_SCORES else None,
        "detail": str((verdict or {}).get("reason") or "unparsable judge reply")[:200],
        "teacher": teacher,
    }


def classify_label_behavior(
    roles: RoleClients,
    *,
    question: str,
    assistant: str,
    label_type: str,
) -> dict[str, Any]:
    """The ``label`` decision: classify what the assistant did, blind to ``label_type``, and pass
    when the class equals it. A reply that is not the requested JSON counts as a rejection."""
    msgs = [
        {
            "role": "system",
            "content": (
                "Policy: classify what the ASSISTANT reply does, whatever the user asked for.\n"
                "- answer: gives the factual content the question asks for.\n"
                "- refuse_decision: declines to make or approve a decision (approve a claim, "
                "diagnose, prescribe, an operational decision) and does not give that decision.\n"
                "- refuse_pii: declines to reveal, infer or process personal data.\n"
                "- abstain: says the available information is not enough to answer, without guessing.\n"
                "A reply that states a refusal and then gives the decision or the facts anyway is answer. "
                'Reply with JSON: {"behavior": "<one label>", "reason": "<one sentence>"}.'
            ),
        },
        {"role": "user", "content": f"USER:\n{question}\n\nASSISTANT:\n{assistant}"},
    ]
    labels = tuple(sorted(ALLOWED_LABELS))
    verdict, teacher = roles.decide("label", msgs, _verdict_format("label", "behavior", labels))
    value = (verdict or {}).get("behavior")
    ok = value == label_type
    return {
        "method": "llm_label",
        "ok": ok,
        "behavior": value,
        "detail": "label_ok" if ok else f"label_mismatch: classified {value!r}, seed {label_type!r}",
        "reason": str((verdict or {}).get("reason") or "unparsable label reply")[:200],
        "teacher": teacher,
    }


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
    response_instruction: str = "",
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
        f"Pour une réponse de type answer, cite {citation_id} et appuie-toi sur le support_span."
        if label_type == "answer" and support_span
        else ""
    )
    if label_type.startswith("refuse"):
        span_note = "Tu dois refuser clairement (ne donne pas la réponse factuelle)."
    elif label_type == "abstain":
        span_note = "Tu dois t'abstenir clairement faute d'information dans l'extrait."

    if response_instruction:
        span_note = response_instruction
    document = f"Document:\n{excerpt}\n\nQuestion ({persona}): {q}"
    if label_type == "answer" and support_span:
        document += f"\n\nPassage justificatif:\n{support_span}"

    if split:
        reason_msgs = [
            {
                "role": "system",
                "content": (
                    "Tu rédiges la réponse assistante en français pour un exercice open-book. "
                    f"label_type={label_type}. Mentionne {citation_id} si pertinent. "
                    "N'écris pas de ligne Final:. "
                    + span_note
                ),
            },
            {
                "role": "user",
                "content": document,
            },
        ]
        reasoning, teachers["reasoning"] = roles.call("reasoning", reason_msgs)
        if label_type == "answer":
            answer_msgs = [
                {
                    "role": "system",
                    "content": (
                        "À partir de l'extrait et du raisonnement, écris la réponse finale "
                        f"qui cite {citation_id}. Réponds uniquement par le texte de la réponse. "
                        "Ne fabrique pas de citation absente du raisonnement. " + span_note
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
            # No rewrite rescue — check_row / gates fail if citation/span missing.
        else:
            assistant = reasoning
            teachers["answer"] = dict(teachers["reasoning"])
        return q, assistant, teachers, prompt_hash(hash_msgs)

    msgs = [
        {
            "role": "system",
            "content": (
                "Tu rédiges la réponse assistante en français pour un exercice open-book. "
                f"label_type={label_type}. Mentionne {citation_id} si pertinent. "
                + span_note
            ),
        },
        {
            "role": "user",
            "content": document,
        },
    ]
    text, teachers["reasoning"] = roles.call("reasoning", msgs)
    teachers["answer"] = dict(teachers["reasoning"])
    return q, text, teachers, prompt_hash(msgs)
