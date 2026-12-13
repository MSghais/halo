"""Verified per-task baseline indexes for the Modal runs volume."""

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from posttrain.experiments import baseline_cache_key
from posttrain.layout import HUB_DIR

logger = logging.getLogger(__name__)


def sample_fingerprint(rows):
    return hashlib.sha256(json.dumps(sorted(
        [[str(row.get(key, "")) for key in ("doc_id", "doc_hash", "prompt_hash", "target_hash")]
         for row in rows]
    ), sort_keys=True).encode()).hexdigest()


def task_files(task, root=HUB_DIR / "tasks"):
    """Include the task's templates, function modules and local data, independent of mount path."""
    files = {}
    pending = list(root.glob(f"*/{task}.yaml"))
    while pending:
        path = pending.pop()
        name = str(path.relative_to(root))
        if name in files:
            continue
        files[name] = path.read_bytes()
        if path.suffix in {".jsonl", ".py"}:
            continue
        text = files[name].decode()
        pending.extend(path.parent / f"{module}.py" for module in re.findall(r"!function (\w+)\.", text))
        pending.extend(path.parent / template for template in re.findall(r"^include:\s*(\S+)", text, re.M))
        pending.extend(root / data for data in re.findall(r"hub/tasks/([\w./-]+\.jsonl)", text))
    return files


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(summary, task):
    """Keep an lm-eval group and all its descendants together."""
    names = {task}
    for name in summary["tasks"]:
        parent = name
        seen = set()
        while parent and parent != task:
            if parent in seen:
                raise ValueError("cyclic task group")
            seen.add(parent)
            parent = summary["tasks"][parent]["parent"]
        if parent == task:
            names.add(name)
    return names


def _samples(directory, name):
    return directory / ("samples_" + re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") + ".jsonl")


def _task_limit(settings, task):
    limits = settings.get("task_limits")
    if isinstance(limits, dict) and task in limits:
        return int(limits[task])
    return int(settings.get("limit") or 0)


def _summary_task_limit(summary, task):
    limits = summary.get("task_limits")
    if isinstance(limits, dict) and task in limits:
        return int(limits[task])
    return int(summary.get("limit") or 0)


class BaselineCache:
    def __init__(self, root, settings, judged):
        self.root = root
        self.settings = settings
        self.limit = settings["limit"]
        self.task_limits = {
            task: _task_limit(settings, task) for task in settings["tasks"]
        }
        self.keys = {}
        for task in settings["tasks"]:
            # Bump the protocol when model loading, scoring or prompt construction changes.
            # Limit stays out of the key so a larger cached run can prime a smaller one.
            identity = {**settings, "protocol": 2, "tasks": [task]}
            del identity["limit"]
            identity.pop("task_limits", None)
            if task not in judged:
                identity["judge_model"] = None
            self.keys[task] = baseline_cache_key(identity, task_files(task))
        self.hits = {}
        self.responses = {}

    def _index(self, task):
        return self.root / "cache" / "v2" / self.keys[task]

    def _entry(self, task, directory, summary):
        if (summary["schema"] != "halo-eval/v1" or summary["subject"] != "baseline"
                or summary["model"]["pretrained"] != self.settings["model"]
                or task not in summary["tasks_requested"]
                or summary.get("batch_size", self.settings["batch_size"]) != self.settings["batch_size"]
                or summary["num_fewshot_override"] != (None if self.settings["num_fewshot"] < 0
                                                       else self.settings["num_fewshot"])
                or any(summary[k] != self.settings[k] for k in (
                    "model_revision", "tokenizer", "tokenizer_revision", "seed", "apply_chat_template",
                    "halo_image", "lm_eval_version",
                ))):
            raise ValueError(f"incompatible baseline for {task}")
        # Limit equality is the caller's job: save checks the request, lookup matches the
        # index filename so a larger cached run can still prime a smaller one.
        samples = {}
        for name in _rows(summary, task):
            result = summary["tasks"][name]
            if not result["metrics"] or not all(math.isfinite(m["value"]) for m in result["metrics"].values()):
                raise ValueError(f"invalid metrics for {name}")
            if result["subtasks"]:
                continue
            path = _samples(directory, name)
            with path.open() as stream:
                rows = [json.loads(line) for line in stream]
            if (not rows or len({row["doc_id"] for row in rows}) != result["n"]
                    or sample_fingerprint(rows) != summary["sample_fingerprints"][name]):
                raise ValueError(f"incomplete samples for {name}")
            samples[name] = _digest(path)
        if not samples:
            raise ValueError(f"no samples for {task}")
        return {"key": self.keys[task], "source": directory.name, "results": _digest(directory / "results.json"), "samples": samples}

    def save(self, directory, tasks):
        summary = json.loads((directory / "results.json").read_text())
        for task in tasks:
            if _summary_task_limit(summary, task) != self.task_limits[task]:
                raise ValueError(f"baseline limit mismatch for {task}")
            entry = self._entry(task, directory, summary)
            index = self._index(task)
            index.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=index, delete=False) as stream:
                json.dump(entry, stream)
            Path(stream.name).replace(index / f"{self.task_limits[task]}.json")

    def lookup(self):
        self.hits.clear()
        self.responses.clear()
        for task in self.keys:
            index = self._index(task)
            exact = index / f"{self.task_limits[task]}.json"
            for path in sorted(index.glob("*.json"), key=lambda p: (p != exact, -int(p.stem) if p.stem.isdigit() else 1)):
                try:
                    entry = json.loads(path.read_text())
                    if not re.fullmatch(r"[A-Za-z0-9._-]+", entry["source"]) or entry["source"] in {".", ".."}:
                        raise ValueError("invalid source directory")
                    directory = self.root / "eval" / entry["source"]
                    summary = json.loads((directory / "results.json").read_text())
                    if _summary_task_limit(summary, task) != int(path.stem):
                        raise ValueError("baseline limit mismatch")
                    if self._entry(task, directory, summary) != entry:
                        raise ValueError("baseline checksum or limit mismatch")
                except (OSError, KeyError, TypeError, ValueError) as error:
                    logger.warning("Ignoring invalid baseline %s because %s", path, error)
                    continue
                if path == exact:
                    self.hits[task] = (directory, summary)
                    break
                self.responses[task] = [_samples(directory, name) for name in entry["samples"]]
                break
        logger.info("Baseline hits=%s missing=%s", list(self.hits), self.missing)

    @property
    def missing(self):
        return [task for task in self.keys if task not in self.hits]

    def merge(self, summary, directory):
        for task, (source, previous) in self.hits.items():
            for name in _rows(previous, task):
                summary["tasks"][name] = previous["tasks"][name]
                if name in previous["sample_fingerprints"]:
                    summary["sample_fingerprints"][name] = previous["sample_fingerprints"][name]
                    _samples(directory, name).write_bytes(_samples(source, name).read_bytes())
        summary["cache"] = {
            "hit": not self.missing, "keys": self.keys, "evaluated": self.missing,
            "sources": {task: source.name for task, (source, _) in self.hits.items()},
        }

    def seed_responses(self, prefix):
        """Prime lm-eval's local request cache from verified deterministic text responses only."""
        from lm_eval.api.model import hash_args  # noqa: PLC0415 - evaluation image only
        from sqlitedict import SqliteDict  # noqa: PLC0415 - evaluation image only

        with SqliteDict(str(prefix) + "_rank0.db") as db:
            for paths in self.responses.values():
                for path in paths:
                    with path.open() as stream:
                        for line in stream:
                            row = json.loads(line)
                            for args, outputs in zip(row["arguments"], row["resps"], strict=True):
                                if len(outputs) != 1 or len(args) != 2 or not isinstance(args[0], str):
                                    continue
                                value = outputs[0]
                                if isinstance(args[1], dict) and args[1].get("do_sample") is False and isinstance(value, str):
                                    db[hash_args("generate_until", args)] = value
                                elif (isinstance(args[1], str) and isinstance(value, list) and len(value) == 2
                                      and isinstance(value[1], bool) and math.isfinite(value[0])):
                                    db[hash_args("loglikelihood", args)] = tuple(value)
            db.commit()
            logger.info("Primed %d baseline requests", len(db))
