"""Score the pinned Gemma math checkpoints on GSM8K with Halo's bundled libraries."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Callable
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from time import monotonic

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

BASE_MODEL = "google/gemma-4-E2B-it"
BASE_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
ADAPTER_MODEL = "MSGEncrypted/gemma4-e2b-it-math-sft-lora"
ADAPTER_REVISION = "b4f75c64521f100a9e88aadf801c267008081247"
DATASET = "openai/gsm8k"
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
RETENTION_DATASET = "google/boolq"
RETENTION_REVISION = "35b264d03638db9f4ce671b711558bf7ff0f80d5"
RETENTION_SEED = 7171
RETENTION_ROWS_PER_LABEL = 64
RETENTION_MAX_NEW_TOKENS = 8
SEEDS = (1234, 2345, 3456)
FEWSHOT = 5
MAX_NEW_TOKENS = 192
FINAL_ANSWER = re.compile(r"^####[ \t]+([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*$")
ANSWER_INSTRUCTION = "End with a line like `#### 123` containing your numeric answer and no trailing punctuation."


def get_answer(text: str) -> str | None:
    lines = text.strip().splitlines()
    matched = FINAL_ANSWER.fullmatch(lines[-1].strip()) if lines else None
    if matched is None:
        return None
    number = Decimal(matched.group(1).replace(",", ""))
    canonical = format(number, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    return "0" if number.is_zero() else canonical


def build_prompt(tokenizer, demonstrations: list[dict], question: str) -> str:
    turns = []
    for row in demonstrations:
        turns.extend(
            [
                {"role": "user", "content": f"{row['question']}\n\n{ANSWER_INSTRUCTION}"},
                {"role": "assistant", "content": row["answer"]},
            ]
        )
    turns.append({"role": "user", "content": f"{question}\n\n{ANSWER_INSTRUCTION}"})
    return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)


def build_retention_inputs(tokenizer, limit: int) -> tuple[list[int], list[str], list[str]]:
    validation = load_dataset(RETENTION_DATASET, revision=RETENTION_REVISION, split="validation")
    labels = validation["answer"]
    rows_per_label = min(RETENTION_ROWS_PER_LABEL, max(1, limit // 2)) if limit else RETENTION_ROWS_PER_LABEL
    randomizer = random.Random(RETENTION_SEED)
    indices = sorted(
        index
        for label in (False, True)
        for index in randomizer.sample([index for index, value in enumerate(labels) if value == label], rows_per_label)
    )
    prompts = []
    answers = []
    for row in validation.select(indices):
        user = f"Passage: {row['passage']}\n\nQuestion: {row['question']}\nAnswer only yes or no."
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
        ))
        answers.append("yes" if row["answer"] else "no")
    return indices, prompts, answers


def get_yes_no(text: str) -> str | None:
    answer = text.strip().lower().removesuffix(".")
    return answer if answer in {"yes", "no"} else None


def score(
    model,
    tokenizer,
    prompts: list[str],
    answers: list[str],
    batch_size: int,
    *,
    parse_answer: Callable[[str], str | None] = get_answer,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    started = monotonic()
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    samples = []
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            indices = order[offset : offset + batch_size]
            inputs = tokenizer(
                [prompts[index] for index in indices],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            completions = tokenizer.batch_decode(
                generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            for index, completion in zip(indices, completions, strict=True):
                prediction = parse_answer(completion)
                samples.append(
                    {
                        "index": index,
                        "answer": answers[index],
                        "completion": completion,
                        "prediction": prediction,
                        "correct": prediction == answers[index],
                    }
                )
    samples.sort(key=lambda row: row["index"])
    correct = sum(sample["correct"] for sample in samples)
    return {
        "correct": correct,
        "total": len(samples),
        "accuracy": correct / len(samples),
        "elapsed_seconds": monotonic() - started,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("pair", "base", "adapter"), default="pair")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--limit", type=int, default=0, help="Positive values run a smoke subset.")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True, help="JSON file outside the checkout.")
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        parser.error("--limit must be nonnegative and --batch-size must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("--output must be outside the checkout")
    if not torch.cuda.is_available():
        raise RuntimeError("The evaluation requires a CUDA GPU")

    started = monotonic()
    data = load_dataset(DATASET, "main", revision=DATASET_REVISION)
    if args.limit >= len(data["test"]):
        parser.error("Use --limit 0 for the full test split")
    test = data["test"].select(range(args.limit)) if args.limit else data["test"]
    answers = [get_answer(answer) for answer in test["answer"]]
    if len(test) == 0 or any(answer is None for answer in answers):
        raise ValueError("GSM8K has empty test data or an invalid reference answer")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left")
    retention_indices, retention_prompts, retention_answers = build_retention_inputs(tokenizer, args.limit)
    configure_float32_matmul_precision()
    model = Gemma4ForConditionalGeneration.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="eager",
    ).eval()
    finalize_loaded_model(model)
    if args.arm != "base":
        model = PeftModel.from_pretrained(model, ADAPTER_MODEL, revision=ADAPTER_REVISION).eval()

    output = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter_model": ADAPTER_MODEL,
        "adapter_revision": ADAPTER_REVISION,
        "metric": "gsm8k_numeric_final_line_exact_match",
        "limited": bool(args.limit),
        "batch_size": args.batch_size,
        "max_new_tokens": MAX_NEW_TOKENS,
        "gpu": torch.cuda.get_device_name(),
        "retention": {
            "dataset": RETENTION_DATASET,
            "dataset_revision": RETENTION_REVISION,
            "split": "validation",
            "metric": "boolq_yes_no_exact_match",
            "selection_seed": RETENTION_SEED,
            "indices": retention_indices,
            "max_new_tokens": RETENTION_MAX_NEW_TOKENS,
        },
        "seeds": [],
    }
    arms = ("base", "adapter") if args.arm == "pair" else (args.arm,)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        indices = random.Random(seed).sample(range(len(data["train"])), FEWSHOT)
        demonstrations = [data["train"][index] for index in indices]
        prompts = [build_prompt(tokenizer, demonstrations, question) for question in test["question"]]
        result = {"seed": seed, "fewshot_train_indices": indices, "retention": {}}
        for arm in arms:
            context = model.disable_adapter() if args.arm == "pair" and arm == "base" else nullcontext()
            with context:
                result[arm] = score(model, tokenizer, prompts, answers, args.batch_size)
                compact = {key: value for key, value in result[arm].items() if key != "samples"}
                sys.stdout.write(json.dumps({"seed": seed, "arm": arm, **compact}) + "\n")
                retained = score(
                    model,
                    tokenizer,
                    retention_prompts,
                    retention_answers,
                    args.batch_size,
                    parse_answer=get_yes_no,
                    max_new_tokens=RETENTION_MAX_NEW_TOKENS,
                )
                result["retention"][arm] = retained
                compact = {key: value for key, value in retained.items() if key != "samples"}
                sys.stdout.write(json.dumps({"seed": seed, "task": "boolq", "arm": arm, **compact}) + "\n")
                sys.stdout.flush()
        output["seeds"].append(result)
        output["elapsed_seconds"] = monotonic() - started
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, ensure_ascii=False))
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
