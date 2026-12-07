"""Prompt helpers for the medicine lm-eval tasks and the SFT row converter.

MedQA options is a dict of letter to text (a stringified dict on some copies).
MedMCQA cop is a 0-based index into opa–opd; the public test split uses cop -1.
FrenchMedMCQA correct_answers is a ClassLabel list, names a–e, so 0 is A.
"""

import ast

LETTERS4 = "ABCD"
LETTERS5 = "ABCDE"
_MEDMCQA_KEYS = ("opa", "opb", "opc", "opd")
_FRENCH_KEYS = ("answer_a", "answer_b", "answer_c", "answer_d", "answer_e")


def option_map(raw) -> dict[str, str] | None:
    """Letter to option text. Accepts a dict or a stringified dict."""
    if isinstance(raw, str) and raw.strip():
        try:
            raw = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            return None
    if not isinstance(raw, dict):
        return None
    out = {str(key).strip().upper(): str(value).strip() for key, value in raw.items()}
    return out or None


def _prompt(question: str, pairs: list[tuple[str, str]]) -> str:
    lines = [f"Question: {question.strip()}"]
    lines += [f"{letter}. {text}" for letter, text in pairs]
    lines.append("Answer:")
    return "\n".join(lines)


def _answer_lines(pairs: list[tuple[str, str]]) -> str:
    return "\n".join(f"{letter}. {text}" for letter, text in pairs)


def _as_index(item, letters: str) -> int | None:
    if isinstance(item, bool):
        return None
    if isinstance(item, int) and 0 <= item < len(letters):
        return item
    if isinstance(item, str):
        token = item.strip().upper()
        if token in letters:
            return letters.index(token)
    return None


def french_indices(doc: dict) -> list[int]:
    found: list[int] = []
    for item in doc.get("correct_answers") or []:
        index = _as_index(item, LETTERS5)
        if index is not None and index not in found:
            found.append(index)
    return found


def medqa_pairs(doc: dict) -> list[tuple[str, str]] | None:
    options = option_map(doc.get("options"))
    if not options or any(letter not in options or not options[letter] for letter in LETTERS4):
        return None
    return [(letter, options[letter]) for letter in LETTERS4]


def medqa_index(doc: dict) -> int | None:
    if medqa_pairs(doc) is None:
        return None
    return _as_index(doc.get("answer_idx"), LETTERS4)


def medmcqa_pairs(doc: dict) -> list[tuple[str, str]] | None:
    texts = [str(doc.get(key) or "").strip() for key in _MEDMCQA_KEYS]
    if any(not text for text in texts):
        return None
    return list(zip(LETTERS4, texts, strict=True))


def medmcqa_index(doc: dict) -> int | None:
    if medmcqa_pairs(doc) is None:
        return None
    return _as_index(doc.get("cop"), LETTERS4)


def french_pairs(doc: dict) -> list[tuple[str, str]] | None:
    texts = [str(doc.get(key) or "").strip() for key in _FRENCH_KEYS]
    if any(not text for text in texts):
        return None
    if not french_indices(doc):
        return None
    return list(zip(LETTERS5, texts, strict=True))


def medqa_text(doc: dict) -> str:
    return _prompt(doc["question"], medqa_pairs(doc) or [])


def medqa_target(doc: dict) -> int:
    return medqa_index(doc) or 0


def medmcqa_text(doc: dict) -> str:
    return _prompt(doc["question"], medmcqa_pairs(doc) or [])


def medmcqa_target(doc: dict) -> int:
    return medmcqa_index(doc) or 0


def french_text(doc: dict) -> str:
    return _prompt(doc["question"], french_pairs(doc) or [])


def french_target(doc: dict) -> int:
    indices = french_indices(doc)
    return indices[0] if indices else 0


def french_results(doc: dict, results) -> dict:
    """Top-k loglikelihood set match, k = number of correct letters.

    A single-answer row is ordinary accuracy. A multi-answer row scores only when
    the k highest-scoring letters are exactly the correct set.
    """
    scores = [float(item[0]) for item in results]
    gold = french_indices(doc)
    if not gold or len(scores) < len(gold):
        return {"acc": 0.0}
    top = set(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: len(gold)])
    return {"acc": float(top == set(gold))}


def _keep(dataset, predicate):
    return dataset.filter(predicate)


def medqa_docs(dataset):
    return _keep(dataset, lambda doc: medqa_index(doc) is not None)


def medmcqa_docs(dataset):
    return _keep(dataset, lambda doc: medmcqa_index(doc) is not None)


def french_docs(dataset):
    return _keep(dataset, lambda doc: french_pairs(doc) is not None)


def _train_messages(question: str, pairs: list[tuple[str, str]], indices: list[int], explanation: str) -> list[dict] | None:
    chosen = [(pairs[i][0], pairs[i][1]) for i in indices]
    if not question.strip() or not chosen:
        return None
    assistant = _answer_lines(chosen)
    if explanation:
        assistant = f"{assistant}\n\n{explanation}"
    return [
        {"role": "user", "content": _prompt(question, pairs)},
        {"role": "assistant", "content": assistant},
    ]


def medqa_messages(row: dict) -> list[dict] | None:
    pairs = medqa_pairs(row)
    index = medqa_index(row)
    if pairs is None or index is None:
        return None
    return _train_messages(str(row.get("question") or ""), pairs, [index], "")


def medmcqa_messages(row: dict) -> list[dict] | None:
    pairs = medmcqa_pairs(row)
    index = medmcqa_index(row)
    if pairs is None or index is None:
        return None
    explanation = row.get("exp")
    explanation = explanation.strip() if isinstance(explanation, str) else ""
    return _train_messages(str(row.get("question") or ""), pairs, [index], explanation)


def french_messages(row: dict) -> list[dict] | None:
    pairs = french_pairs(row)
    if pairs is None:
        return None
    return _train_messages(str(row.get("question") or ""), pairs, french_indices(row), "")
