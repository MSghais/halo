"""Prompt helpers for the custom marketing / communication lm-eval tasks.

Loaded by lm-eval through `!function utils.<name>` in the task YAMLs.
Columns read from the pinned Hub files on 2026-12-03.
"""


# poseljacob/tweet-human-vs-ai-v5 — text, label (1 = human, 0 = AI)
def tweet_hva_text(doc: dict) -> str:
    return (
        f"Tweet: {doc['text'].strip()}\n"
        "Was this tweet written by a human or an AI?\n"
        "Answer:"
    )


def tweet_hva_target(doc: dict) -> int:
    # choices: ["human", "AI"]
    return 0 if int(doc["label"]) == 1 else 1
