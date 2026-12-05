"""Prompt + filter helpers for the custom science lm-eval tasks in this folder.

Loaded by lm-eval through `!function utils.<name>` in the task YAMLs.
m-a-p/SuperGPQA columns (read from the Hub datasets-server on 2026-12-03):
  question, options (list, up to 10), answer, answer_letter (A..J),
  discipline, field, subfield, difficulty, is_calculation.
SuperGPQA ships one split named `train`; it is the eval set (train_policy: never).
"""

LETTERS = "ABCDEFGHIJ"


def _text(doc: dict) -> str:
    lines = [f"Question: {doc['question'].strip()}"]
    lines += [f"{LETTERS[i]}. {str(opt).strip()}" for i, opt in enumerate(doc["options"])]
    lines.append("Answer:")
    return "\n".join(lines)


def supergpqa_text(doc: dict) -> str:
    return _text(doc)


def supergpqa_choices(doc: dict) -> list[str]:
    return [f" {LETTERS[i]}" for i in range(len(doc["options"]))]


def supergpqa_target(doc: dict) -> int:
    return LETTERS.index(doc["answer_letter"].strip())


def _keep(dataset, pred):
    return dataset.filter(pred)


# field / discipline values from datasets-server statistics (2026-12-03).
def physics_docs(dataset):
    # field == Physics: n=2845. Astronomy (405) is left to the science umbrella.
    return _keep(dataset, lambda d: d["field"] == "Physics")


def engineering_docs(dataset):
    # discipline == Engineering: n=7892 (electrical, power, civil, chemical, optical, ...).
    return _keep(dataset, lambda d: d["discipline"] == "Engineering")


def biology_docs(dataset):
    # field == Biology: n=1120. Clinical/basic medicine stay out (medicine is not bio).
    return _keep(dataset, lambda d: d["field"] == "Biology")


def science_docs(dataset):
    # discipline == Science minus Mathematics: n=9838-2622=7216
    # (physics, chemistry, biology, astronomy, geology, atmospheric, oceanography, ...).
    return _keep(
        dataset, lambda d: d["discipline"] == "Science" and d["field"] != "Mathematics"
    )
