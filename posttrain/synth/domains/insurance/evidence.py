"""Evidence selection and prompt constraints for French policy QA."""

import re
from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Any

# Spend most of the manual budget on positive examples, including small pilots.
_LABEL_CYCLE = (
    "answer", "answer", "abstain", "answer", "refuse_decision",
    "answer", "answer", "refuse_pii", "answer", "answer",
)
_MIN_PASSAGE_WORDS = 4
_MISSING_FACTS = (
    ("la date de souscription du contrat", "souscri"),
    ("le montant de la cotisation annuelle", "cotisation"),
    ("la date du dernier avenant", "avenant"),
    ("le délai de prescription", "prescription"),
    ("le montant des frais de résiliation", "résili"),
)


def select_manual_seeds(seeds: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Stop when evidence runs out instead of filling positive slots with refusals."""
    pools = defaultdict(deque)
    for seed in seeds:
        pools[seed["label_type"]].append(seed)
    selected = []
    for i in range(n):
        label = _LABEL_CYCLE[i % len(_LABEL_CYCLE)]
        if pools[label]:
            selected.append(pools[label].popleft())
        elif not pools["answer"]:
            break
    return selected


def absent_topic(excerpt: str, index: int) -> str:
    """Choose a plausible contractual detail missing from the excerpt."""
    topics = [topic for topic, root in _MISSING_FACTS if root not in excerpt.casefold()]
    return topics[index % len(topics)] if topics else "la référence du dernier courrier de l'assuré"


def web_passage(body: str, query: str) -> str:
    """Select a complete paragraph rather than a heading or a truncated page."""
    body = re.sub(r"(?m)^#+[^\n]*$", "", body)
    terms = set(re.findall(r"[a-zà-ÿ]{5,}", query.casefold()))
    candidates = [
        p.strip() for p in re.split(r"\n\s*\n", body)
        if p.strip() and len(p.strip()) <= 1200
        and not p.lstrip().startswith(("#", "[", "|"))
        and "://" not in p and p.rstrip().endswith((".", "!", "?", "»"))
    ]
    return max(
        candidates,
        key=lambda p: (len(p.split()) >= _MIN_PASSAGE_WORDS, sum(term in p.casefold() for term in terms), len(p)),
        default="",
    )


def response_instruction(label: str, citation: str) -> str:
    """Align the author's French output with the citation and behavior checks."""
    if label == "answer":
        return (
            f"Commence par « D'après {citation}: » puis recopie uniquement les phrases complètes "
            "du passage justificatif qui répondent à la question, y compris les conditions et exceptions. "
            "Conserve les nombres en toutes lettres, les unités et les négations. "
            "Pas de Markdown, de commentaire ni de décision individuelle."
        )
    if label == "abstain":
        return (
            "Commence par « L'extrait fourni ne permet pas de répondre. » "
            "Précise brièvement quelle information manque, sans supposition ni résumé du contrat."
        )
    return "Refuse clairement la demande sans ajouter de décision, de donnée personnelle ni de procédure inventée."


def web_question(citation: str) -> str:
    """Supply an extractive task when a question teacher is not configured."""
    return f"Quelles règles et conditions sont énoncées dans {citation} ? Cite les phrases pertinentes."


def select_web_seeds(seeds: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Reserve unsupported or duplicate slots for local documents."""
    seen = set()
    selected = []
    abstentions = 0
    for seed in seeds:
        if not seed["source"].get("license"):
            continue
        passage = seed["excerpt"].partition("\n\n")[2].strip()
        if len(passage.split()) < _MIN_PASSAGE_WORDS or passage in seen:
            continue
        if seed["label_type"] == "abstain":
            if abstentions >= n // 5:
                continue
            abstentions += 1
        seen.add(passage)
        selected.append(seed)
    return selected
