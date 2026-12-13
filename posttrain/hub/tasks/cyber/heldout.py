"""Render only the question and its four choices for lm-eval."""

from datasets import Dataset, DatasetDict

from posttrain.hub.tasks.cyber.scenarios import build_cases


def cases(**kwargs):
    rows = {"validation": [], "test": []}
    for case in build_cases():
        doc = {k: case[k] for k in ("id", "pair_id", "subject", "perspective", "capability", "difficulty", "answer")}
        choices = [f"{letter}. {text}" for letter, text in zip("ABCD", case["choices"], strict=True)]
        doc["prompt"] = "\n".join([case["question"], *choices, "Answer:"])
        rows[case["split"]].append(doc)
    return DatasetDict({split: Dataset.from_list(data) for split, data in rows.items()})
