"""Prompt helpers for the custom cyber lm-eval tasks in this folder.

Loaded by lm-eval through `!function utils.<name>` in the task YAMLs.
Columns were read from the Hub datasets-server on 2026-12-02.
"""

LETTERS = ["A", "B", "C", "D"]


def _mc_prompt(question: str, options: list[str]) -> str:
    lines = [f"Question: {question.strip()}"]
    lines += [f"{letter}. {str(opt).strip()}" for letter, opt in zip(LETTERS, options)]
    lines.append("Answer:")
    return "\n".join(lines)


# zefang-liu/secqa — Question, A, B, C, D, Answer (letter)
def secqa_text(doc: dict) -> str:
    return _mc_prompt(doc["Question"], [doc[k] for k in LETTERS])


def secqa_target(doc: dict) -> int:
    return LETTERS.index(doc["Answer"].strip())


# AI4Sec/cti-bench cti-mcq — Question, "Option A".."Option D", GT (letter)
def cti_mcq_text(doc: dict) -> str:
    return _mc_prompt(doc["Question"], [doc[f"Option {k}"] for k in LETTERS])


def cti_mcq_target(doc: dict) -> int:
    return LETTERS.index(doc["GT"].strip())


# tihanyin/CyberMetric-*.json — {"questions": [{question, answers{A..D}, solution}]}
def cybermetric_text(doc: dict) -> str:
    return _mc_prompt(doc["question"], [doc["answers"][k] for k in LETTERS])


def cybermetric_target(doc: dict) -> int:
    return LETTERS.index(doc["solution"].strip())
