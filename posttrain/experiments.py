"""Evaluation specifications and matched before/after benchmark comparisons."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean

import yaml

from posttrain.datasets.catalog_lib import domain_eval_benchmarks, lm_eval_tasks, load_benchmarks, load_catalog

logger = logging.getLogger(__name__)

_ROLES = ("primary", "secondary", "guard", "monitor", "stretch")
_SETTINGS = (
    "tasks_requested", "limit", "apply_chat_template", "num_fewshot_override",
    "harness", "lm_eval_version", "halo_image",
)
_TASK_SETTINGS = ("n", "n_original", "num_fewshot", "version", "parent", "subtasks")
_OPTIONAL_SETTINGS = ("model_revision", "tokenizer", "tokenizer_revision")


COMPOSITE_LM_CLASSES = {
    "mistral3": "Mistral3ForConditionalGeneration",
    "inkling2_loop": "Inkling2LoopForConditionalGeneration",
}

# Two-stage Modal stacks. Both the preset loader and experiment_app import these.
STACK_FIRST_METHODS = frozenset({"sft", "teacher-distill"})
STACK_SECOND_METHODS = frozenset({"dpo", "grpo/offline", "kto"})


def stack_method_refusal(index: int, method: str) -> str | None:
    """Error text when ``method`` is not allowed at stack stage ``index``, else None."""
    if index not in (0, 1):
        raise ValueError("stack stage index must be 0 or 1")
    allowed = STACK_FIRST_METHODS if index == 0 else STACK_SECOND_METHODS
    if method in allowed:
        return None
    which = "first" if index == 0 else "second"
    return f"{which} stage method must be {', '.join(sorted(allowed))}"


def lm_eval_model_name(model_type: str | None) -> str:
    """Select a conditional generation backend for composite text evaluations."""
    return model_type if model_type in COMPOSITE_LM_CLASSES else "hf"


def _domain_tasks(domain: str, roles: list[str], tasks: list[str] | None) -> list[str]:
    """The spec's task list checked against, or built from, the domain's catalog eval benchmarks.

    Raises ValueError when the domain's primary benchmark maps to no lm-eval task, or when
    explicit ``tasks`` leave out one of its primary tasks.
    """
    evals = domain_eval_benchmarks(load_catalog(), domain)
    benchmarks = load_benchmarks()
    primary, primary_skipped = lm_eval_tasks(evals, benchmarks, ("primary",))
    if primary_skipped or not primary:
        raise ValueError(
            f"domain {domain!r} primary benchmark has no lm-eval task ({'; '.join(primary_skipped) or 'none listed'}); "
            "map it in hub/benchmarks.yaml"
        )
    if tasks is not None:
        missing = [task for task in primary if task not in tasks]
        if missing:
            raise ValueError(f"tasks leave out domain {domain!r} primary tasks {missing}; add them or drop tasks")
        return tasks
    catalog_tasks, skipped = lm_eval_tasks(evals, benchmarks, tuple(roles))
    for reason in skipped:
        logger.warning("domain %s: skipping benchmark %s", domain, reason)
    return catalog_tasks


def resolve_task_limits(tasks: Sequence[str], limit: int = 0, limits: Mapping[str, int] | None = None) -> dict[str, int]:
    """Per-task row caps. ``0`` means the whole task. A map must name every task exactly once."""
    if limits is None:
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        return {task: limit for task in tasks}
    if not isinstance(limits, Mapping) or not limits:
        raise ValueError("limits must be a nonempty mapping of task name to nonnegative integer")
    if set(limits) != set(tasks):
        missing = sorted(set(tasks) - set(limits))
        extra = sorted(set(limits) - set(tasks))
        raise ValueError(
            "limits must name every task exactly once"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {extra}" if extra else "")
        )
    out = {}
    for task, value in limits.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"limits[{task!r}] must be a nonnegative integer")
        out[task] = value
    return out


def summary_limit(task_limits: Mapping[str, int]) -> int:
    """``0`` when every task is uncapped; otherwise the largest positive cap (marks the run limited)."""
    positives = [value for value in task_limits.values() if value > 0]
    return max(positives) if positives else 0


def resolve_task_chat(
    tasks: Sequence[str],
    apply_chat_template: bool = True,
    chat_tasks: Sequence[str] | None = None,
) -> dict[str, bool]:
    """Per-task chat-template flag. ``chat_tasks`` turns the template on for those names only."""
    if chat_tasks is None:
        return {task: apply_chat_template for task in tasks}
    named = set(chat_tasks)
    unknown = sorted(named - set(tasks))
    if unknown:
        raise ValueError(f"chat_tasks names unknown tasks {unknown}; must be a subset of {list(tasks)}")
    if len(named) != len(chat_tasks):
        raise ValueError("chat_tasks must be unique")
    return {task: task in named for task in tasks}


def load_eval_spec(path: str | Path) -> dict:
    """Read a specification, normalize defaults and reject unknown or invalid fields.

    ``tasks`` defaults to the lm-eval tasks of ``domain``'s catalog eval benchmarks whose role
    is in ``roles`` (default: every role but ``stretch``); explicit ``tasks`` must hold every primary task.
    ``limits`` caps each named task; its keys must be exactly the resolved task list. Tasks without
    a map use ``limit`` (default 0, the whole task).
    ``chat_tasks`` scores those tasks with the chat template on and every other listed task with it off.
    """
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    allowed = {
        "name", "domain", "roles", "tasks", "seeds", "limit", "limits",
        "num_fewshot", "apply_chat_template", "batch_size", "chat_tasks",
    }
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError("evaluation specification must be a mapping with supported fields only")
    for key in ("name", "domain", "seeds"):
        if key not in spec:
            raise ValueError(f"evaluation specification requires {key}")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise ValueError("name must be a nonempty string")
    if not isinstance(spec["domain"], str) or not spec["domain"].strip():
        raise ValueError("domain must be a catalog domain name")
    roles = spec.get("roles", [role for role in _ROLES if role != "stretch"])
    if not isinstance(roles, list) or not roles or any(role not in _ROLES for role in roles):
        raise ValueError(f"roles must be a nonempty list drawn from {list(_ROLES)}")
    if len(set(roles)) != len(roles):
        raise ValueError("roles must be unique")
    if "tasks" in spec and "roles" in spec:
        raise ValueError("roles selects catalog tasks; give tasks or roles, not both")
    tasks = spec.get("tasks")
    if tasks is not None:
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
    raw_limits = spec.pop("limits", None) if "limits" in spec else None
    raw_chat_tasks = spec.pop("chat_tasks", None) if "chat_tasks" in spec else None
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
    result["tasks"] = _domain_tasks(spec["domain"], roles, tasks)
    if not result["tasks"]:
        raise ValueError(f"domain {spec['domain']!r} has no lm-eval task for roles {roles}")
    result["limits"] = resolve_task_limits(result["tasks"], result["limit"], raw_limits)
    result["limit"] = summary_limit(result["limits"])
    if raw_chat_tasks is not None:
        if not isinstance(raw_chat_tasks, list) or not raw_chat_tasks or any(
            not isinstance(task, str) or not task.strip() for task in raw_chat_tasks
        ):
            raise ValueError("chat_tasks must be a nonempty list of task names")
        result["chat_tasks"] = list(raw_chat_tasks)
    result["task_chat"] = resolve_task_chat(
        result["tasks"], result["apply_chat_template"], result.get("chat_tasks"),
    )
    if "chat_tasks" in result:
        # Mixed groups: the scalar flag is the majority for display and baseline cache keys.
        result["apply_chat_template"] = any(result["task_chat"].values())
    return result


def heldout_loss(log_history: Sequence[Mapping], global_step: int) -> dict | None:
    """Held-out ``eval_loss`` of the base model (step 0) and of the last evaluation, or None without one.

    Raises ValueError when the first evaluation is not at step 0 (``eval_on_start`` off), so no
    base value exists, or when nothing was evaluated after it.
    """
    points = [(row.get("step"), row["eval_loss"]) for row in log_history if "eval_loss" in row]
    if not points:
        return None
    for step, loss in points:
        if not isinstance(step, int) or not 0 <= step <= global_step:
            raise ValueError(f"Invalid evaluation step {step}")
        if not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid held-out loss at step {step}")
    if any(a[0] > b[0] for a, b in zip(points, points[1:])):
        raise ValueError("Evaluation steps are out of order")
    (first_step, base), (last_step, trained) = points[0], points[-1]
    if first_step != 0:
        raise ValueError(f"first held-out evaluation is at step {first_step}; set eval_on_start: true for a base value")
    if last_step == 0:
        raise ValueError("held-out loss was evaluated only at step 0; lower eval_steps")
    return {
        "base": base, "trained": trained, "delta": trained - base,
        "final_checkpoint_evaluated": last_step == global_step,
        "last_step": last_step, "global_step": global_step, "points": len(points),
    }


def baseline_cache_key(settings: Mapping, files: Mapping[str, bytes]) -> str:
    """Digest of every input a baseline evaluation's scores depend on: its settings and the evaluator's files."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in sorted(files):
        digest.update(name.encode())
        digest.update(files[name])
    return digest.hexdigest()[:24]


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
