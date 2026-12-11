"""Complete conversation lengths for a target student's training token budget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TrainingTokenBudget:
    tokenizer: Any
    name: str
    max_tokens: int

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_training_tokens must be positive")

    def check(self, question: str, assistant: str) -> dict[str, Any]:
        """Count the full rendered conversation; never truncate a training answer."""
        messages = [{"role": "user", "content": question}, {"role": "assistant", "content": assistant}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        count = len(self.tokenizer(rendered, add_special_tokens=False)["input_ids"])
        return {"tokenizer": self.name, "max_tokens": self.max_tokens, "tokens": count, "ok": count <= self.max_tokens}
