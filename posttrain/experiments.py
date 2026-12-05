"""Evaluation specifications and matched before/after benchmark comparisons."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean

import yaml

_SETTINGS = (
    "tasks_requested", "limit", "apply_chat_template", "num_fewshot_override",
    "harness", "lm_eval_version", "halo_image",
)
_TASK_SETTINGS = ("n", "n_original", "num_fewshot", "version", "parent", "subtasks")
_OPTIONAL_SETTINGS = ("model_revision", "tokenizer", "tokenizer_revision")


def lm_eval_model_name(model_type: str | None) -> str:
    """lm-eval registry name for a transformers ``model_type``.

    ``mistral3`` is the Ministral composite. ``AutoModelForCausalLM`` rejects
    that config; the ``mistral3`` backend loads ``Mistral3ForConditionalGeneration``.
    """
    if model_type == "mistral3":
        return "mistral3"
    return "hf"


def load_eval_spec(path: str | Path) -> dict:
    """Read a specification, normalize defaults and reject unknown or invalid fields."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    allowed = {"name", "tasks", "seeds", "limit", "num_fewshot", "apply_chat_template", "batch_size"}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError("evaluation specification must be a mapping with supported fields only")
    for key in ("name", "tasks", "seeds"):
        if key not in spec:
            raise ValueError(f"evaluation specification requires {key}")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise ValueError("name must be a nonempty string")
    tasks = spec["tasks"]
    if not isinstance(tasks, list) or not tasks or any(
        not isinstance(task, str) or not task.strip() or "," in task for task in tasks
    ):
        raise ValueError("tasks must be a nonempty list of task names")
    if len(set(tasks)) != len(tasks):
        raise ValueError("tasks must be unique")
    seeds = spec["seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a nonempty list of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    result = {"limit": 0, "num_fewshot": 0, "apply_chat_template": True, "batch_size": "auto", **spec}
    for key in ("limit", "num_fewshot"):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(result["apply_chat_template"]) is not bool:
        raise ValueError("apply_chat_template must be a boolean")
    batch = result["batch_size"]
    if not (batch == "auto" or (type(batch) is int and batch > 0)):
        raise ValueError("batch_size must be 'auto' or a positive integer")
    result["batch_size"] = str(batch)
    return result


def _index_results(results: Sequence[dict], subject: str) -> dict[int, dict]:
    indexed = {}
    for result in results:
        if result.get("schema") != "halo-eval/v1" or result.get("subject") != subject:
            raise ValueError(f"expected halo-eval/v1 {subject} result")
        seed = result.get("seed")
        if type(seed) is not int or seed < 0 or seed in indexed:
            raise ValueError(f"invalid or duplicate {subject} seed: {seed}")
        for key in _SETTINGS:
            if key not in result:
                raise ValueError(f"{subject} seed {seed} missing {key}")
        if not result["tasks_requested"] or not result.get("tasks"):
            raise ValueError("evaluation must contain requested tasks and task results")
        for key in ("harness", "lm_eval_version", "halo_image"):
            if not result[key]:
                raise ValueError(f"evaluation requires {key}")
        indexed[seed] = result
    if not indexed:
        raise ValueError(f"no {subject} evaluations")
    return indexed


def _finite_score(metric: Mapping, task: str, name: str) -> float:
    value = metric.get("value")
    # lm-eval's mean is a numpy float. It is a float subclass, and type() is not float.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{task}/{name} requires a finite numeric score")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{task}/{name} requires a finite numeric score")
    return value


def compare_evaluations(before: Sequence[dict], after: Sequence[dict]) -> dict:
    """Compare all matched seeds, refusing incompatible settings, tasks or sample counts."""
    baselines = _index_results(before, "baseline")
    trained = _index_results(after, "run")
    if baselines.keys() != trained.keys():
        raise ValueError("baseline and trained evaluations must have the same seeds")
    seeds = sorted(baselines)
    reference = baselines[seeds[0]]
    tasks = {}
    for seed in seeds:
        baseline, result = baselines[seed], trained[seed]
        if ("sample_fingerprints" in baseline) != ("sample_fingerprints" in result):
            raise ValueError(f"seed {seed}: one-sided sample_fingerprints")
        if "sample_fingerprints" in baseline:
            fingerprints = baseline["sample_fingerprints"]
            if not isinstance(fingerprints, dict) or not fingerprints or any(
                not isinstance(value, str) or not value for value in fingerprints.values()
            ):
                raise ValueError(f"seed {seed}: sample_fingerprints must be a nonempty mapping of hashes")
            if fingerprints != result["sample_fingerprints"]:
                raise ValueError(f"seed {seed}: mismatched sample_fingerprints")
        for item in (baseline, result):
            for key in _SETTINGS:
                if item[key] != reference[key]:
                    raise ValueError(f"seed {seed}: mismatched {key}")
            for key in _OPTIONAL_SETTINGS:
                if (key in item) != (key in reference) or item.get(key) != reference.get(key):
                    raise ValueError(f"seed {seed}: mismatched {key}")
            if set(item["tasks"]) != set(reference["tasks"]):
                raise ValueError(f"seed {seed}: mismatched task results")
        for task, original in reference["tasks"].items():
            left, right = baseline["tasks"][task], result["tasks"][task]
            for row in (left, right):
                for key in _TASK_SETTINGS:
                    if key not in row or row[key] != original.get(key):
                        raise ValueError(f"seed {seed}: mismatched {task}.{key}")
                if type(row["n"]) is not int or row["n"] <= 0:
                    raise ValueError(f"{task} requires a positive sample count")
                if not row.get("metrics") or set(row["metrics"]) != set(original["metrics"]):
                    raise ValueError(f"seed {seed}: mismatched {task} metrics")
            task_result = tasks.setdefault(task, {
                **{key: original[key] for key in _TASK_SETTINGS}, "metrics": {},
            })
            for name in original["metrics"]:
                base_score = _finite_score(left["metrics"][name], task, name)
                trained_score = _finite_score(right["metrics"][name], task, name)
                metric = task_result["metrics"].setdefault(name, {"per_seed": []})
                metric["per_seed"].append({
                    "seed": seed, "baseline": base_score, "trained": trained_score,
                    "delta": trained_score - base_score,
                })
    for task in tasks.values():
        for metric in task["metrics"].values():
            for key in ("baseline", "trained", "delta"):
                metric[f"{key}_mean"] = mean(row[key] for row in metric["per_seed"])
    return {
        "schema": "halo-comparison/v1", "seeds": seeds, "repeats": len(seeds),
        "limited": bool(reference["limit"]), "claim": False,
        "settings": {key: reference[key] for key in (*_SETTINGS, *_OPTIONAL_SETTINGS) if key in reference},
        "tasks": tasks,
    }
