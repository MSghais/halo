"""N-gram decontamination of synth rows against hub eval benchmarks.

Uses ``posttrain.datasets.contamination.BenchmarkIndex`` (13-gram coverage) so synth
filter matches the same overlap rule as catalog train/eval checks.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from posttrain.datasets.contamination import ITEM_FIELDS, BenchmarkIndex, tokens
from posttrain.layout import HUB_DIR
from posttrain.synth.check import strip_eq_markup
from posttrain.synth.log import log
from posttrain.synth.merge import user_fingerprint
from posttrain.synth.meta import domain_spec
from posttrain.synth.ngrams import jaccard, ngrams, normalize_text

BENCHMARKS_PATH = HUB_DIR / "benchmarks.yaml"

# Physics-relevant evals from hub/benchmarks.yaml (competition score risk for WebInstruct).
PHYSICS_BENCHMARK_IDS: tuple[str, ...] = (
    "supergpqa_physics",
    "mmlu_pro_physics",
    "mmlu_college_physics",
    "mmlu_high_school_physics",
    "mmlu_conceptual_physics",
    "physics_gre_all_multiple_choice",
    "hle_diamond_physics",
)

MATH_BENCHMARK_IDS: tuple[str, ...] = (
    "gsm8k",
    "mmlu_pro_math",
    "hle_diamond_math",
    "aime25",
    # math_500 has task: null / no reliable Hub text path in benchmarks.yaml — skip.
)

BIOLOGY_BENCHMARK_IDS: tuple[str, ...] = (
    "supergpqa_biology",
    "mmlu_pro_biology",
    "hle_diamond_biology_medicine",
)

ENGINEERING_BENCHMARK_IDS: tuple[str, ...] = (
    "supergpqa_engineering",
    "mmlu_pro_engineering",
    "hle_diamond_engineering",
)

CHEMISTRY_BENCHMARK_IDS: tuple[str, ...] = (
    "mmlu_pro_chemistry",
    "hle_diamond_chemistry",
)

CODE_BENCHMARK_IDS: tuple[str, ...] = (
    "humaneval",
    "mbpp",
)

DOMAIN_BENCHMARKS: dict[str, tuple[str, ...]] = {
    "physics": PHYSICS_BENCHMARK_IDS,
    "math": MATH_BENCHMARK_IDS,
    "biology": BIOLOGY_BENCHMARK_IDS,
    "engineering": ENGINEERING_BENCHMARK_IDS,
    "chemistry": CHEMISTRY_BENCHMARK_IDS,
    "code": CODE_BENCHMARK_IDS,
    # CoworkerBench has no Hub question column for n-gram indexing; workplace.py
    # rejects held-out task-name markers instead. Keep the key for filter_domain.
    "general_worker": (),
}


def required_benchmarks(domain: str) -> tuple[str, ...] | None:
    """Eval ids a domain's rows are checked against: ``DOMAIN_BENCHMARKS``, else the domain's
    taxonomy ``decontam_benchmarks`` (domain packages declare theirs there). None when neither."""
    if domain in DOMAIN_BENCHMARKS:
        return DOMAIN_BENCHMARKS[domain]
    declared = domain_spec(domain).get("decontam_benchmarks")
    return tuple(declared) if declared else None


@dataclass
class EvalCorpus:
    """Indexed eval prompts for one domain (or an injected test corpus)."""

    index: BenchmarkIndex = field(default_factory=BenchmarkIndex)
    n_docs: int = 0
    required_benchmarks: tuple[str, ...] = ()
    loaded_benchmarks: tuple[str, ...] = ()
    complete: bool = False
    source: str = "unverified"
    coverage: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def docs(self) -> int:
        """Compat for stats that used ``len(corpus.docs)``."""
        return self.n_docs


def load_benchmarks_yaml(path: Path = BENCHMARKS_PATH) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    benches = data.get("benchmarks") or {}
    if not isinstance(benches, dict):
        raise ValueError(f"{path}: benchmarks must be a mapping")
    return benches


def extract_row_text(row: Mapping[str, Any]) -> str:
    """Extract prompt fields only, never answer or metadata columns. Column names match
    case-insensitively (cti-bench and SecQA capitalise ``Question`` / ``Prompt``)."""
    by_name = {str(k).casefold(): v for k, v in row.items()}
    for key in (*ITEM_FIELDS, "messages"):
        val = by_name.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val:
            parts: list[str] = []
            for turn in val:
                if isinstance(turn, dict) and turn.get("role") == "user" and isinstance(turn.get("content"), str):
                    parts.append(turn["content"])
            if parts:
                return "\n".join(parts).strip()
    return ""


def _row_matches_benchmark(benchmark_id: str, row: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Subset filters when one Hub dataset backs several catalog ids."""
    if benchmark_id == "supergpqa_physics":
        return str(row.get("field") or "") == "Physics"
    if benchmark_id.startswith("mmlu_pro_"):
        want = benchmark_id.removeprefix("mmlu_pro_").replace("_", " ")
        cat = str(row.get("category") or row.get("subject") or "").casefold()
        return want in cat or want.replace(" ", "") in cat.replace(" ", "")
    if benchmark_id.startswith("hle_diamond_"):
        want = benchmark_id.removeprefix("hle_diamond_").replace("_", " ")
        # biology_medicine → match biology or medicine
        tokens = [t for t in want.split() if t]
        blob = " ".join(
            str(row.get(k) or "")
            for k in ("category", "subject", "field", "discipline", "raw_subject")
        ).casefold()
        return any(t in blob for t in tokens)
    _ = spec
    return True


def _cybermetric_questions(spec: Mapping[str, Any]) -> list[str]:
    """Read questions from a CyberMetric JSON file. datasets cannot load that layout."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    config = str(spec.get("config") or "")
    hf = str(spec.get("hf_dataset") or "")
    if not config or not hf:
        raise ValueError("cybermetric benchmark needs hf_dataset and config")
    path = hf_hub_download(hf, f"{config}.json", repo_type="dataset")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(questions, list):
        raise ValueError(f"{config}.json has no questions list")
    texts: list[str] = []
    for row in questions:
        if not isinstance(row, dict):
            continue
        text = str(row.get("question") or "").strip()
        if text:
            texts.append(text)
    return texts


def load_hub_benchmark_texts(
    benchmark_id: str,
    spec: Mapping[str, Any],
    *,
    max_rows: int | None = None,
) -> list[str]:
    """Stream question texts from a Hub dataset named in benchmarks.yaml."""
    if benchmark_id.startswith("cybermetric_"):
        texts = _cybermetric_questions(spec)
        if max_rows is not None:
            return texts[:max_rows]
        return texts
    hf = spec.get("hf_dataset")
    if not hf:
        return []
    from datasets import load_dataset  # noqa: PLC0415

    split = str(spec.get("split") or "test")
    config = spec.get("config")
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config:
        kwargs["name"] = config
    if spec.get("revision"):
        kwargs["revision"] = spec["revision"]
    log(f"decontam: loading {benchmark_id} ← {hf} split={split} config={config!r}")
    ds = load_dataset(str(hf), **kwargs)
    texts: list[str] = []
    for position, row in enumerate(ds):
        if not _row_matches_benchmark(benchmark_id, row, spec):
            continue
        text = extract_row_text(row)
        if not text:
            raise ValueError(f"{benchmark_id} row {position} has no readable prompt")
        texts.append(text)
        if max_rows is not None and len(texts) >= max_rows:
            break
    return texts


def build_eval_corpus(
    domain: str,
    *,
    benches: Mapping[str, Any] | None = None,
    max_per_benchmark: int | None = None,
    injected: Sequence[tuple[str, str]] | None = None,
) -> EvalCorpus:
    """Index all required benchmarks; raise on missing, failed or empty benchmark loads.

    A capped corpus is incomplete. Explicit injected corpora are offline fixtures and
    carry their own benchmark scope rather than claiming Hub coverage.
    """
    if max_per_benchmark is not None and max_per_benchmark <= 0:
        raise ValueError("max_per_benchmark must be positive or None")
    corpus = EvalCorpus(source="injected" if injected is not None else "hub")
    pairs: list[tuple[str, str]]
    if injected is not None:
        pairs = [(bid, text) for bid, text in injected if bid and text.strip()]
        corpus.required_benchmarks = tuple(dict.fromkeys(bid for bid, _ in pairs))
    else:
        ids = required_benchmarks(domain)
        if not ids:
            raise ValueError(f"domain {domain!r} has no required decontamination benchmarks")
        corpus.required_benchmarks = ids
        benches = load_benchmarks_yaml() if benches is None else benches
        pairs = []
        for bid in ids:
            spec = benches.get(bid)
            if not isinstance(spec, Mapping) or not spec.get("hf_dataset"):
                raise ValueError(f"required decontamination benchmark {bid!r} has no Hub dataset metadata")
            try:
                texts = load_hub_benchmark_texts(bid, spec, max_rows=max_per_benchmark)
            except Exception as exc:
                raise RuntimeError(f"could not load required decontamination benchmark {bid!r}: {exc}") from exc
            if not texts:
                raise RuntimeError(f"required decontamination benchmark {bid!r} has no question texts")
            corpus.coverage[bid] = {"revision": spec.get("revision"), "matched": len(texts)}
            pairs.extend((bid, text) for text in texts)
            log(f"decontam: {bid} → {len(texts)} texts")

    per_bench: dict[str, int] = {}
    digests = {bid: hashlib.sha256() for bid in corpus.required_benchmarks}
    for bid, text in pairs:
        idx = per_bench.get(bid, 0)
        prompt = strip_eq_markup(text)
        normalized = " ".join(tokens(prompt))
        if not normalized:
            raise ValueError(f"{bid} has a prompt empty after normalization")
        digests[bid].update((normalized + "\n").encode())
        if corpus.index.add(bid, idx, prompt):
            per_bench[bid] = idx + 1
            corpus.n_docs += 1
    for bid, counts in corpus.coverage.items():
        indexed = per_bench.get(bid, 0)
        counts.update(indexed=indexed, too_short=counts["matched"] - indexed, sha256=digests[bid].hexdigest())
    corpus.loaded_benchmarks = tuple(bid for bid in corpus.required_benchmarks if per_bench.get(bid))
    missing = set(corpus.required_benchmarks) - set(corpus.loaded_benchmarks)
    if missing:
        raise RuntimeError(f"required decontamination benchmarks have no indexable questions: {sorted(missing)}")
    if not corpus.n_docs:
        raise ValueError("decontamination corpus has no indexable questions")
    corpus.complete = max_per_benchmark is None
    return corpus


def check_question_contamination(question: str, corpus: EvalCorpus) -> dict[str, Any]:
    """Flag overlap; an incomplete corpus never certifies a question as clean."""
    q = strip_eq_markup(question)
    hits = corpus.index.match(q)
    evidence = {
        "n": corpus.index.n,
        "complete": corpus.complete,
        "source": corpus.source,
        "required_benchmarks": list(corpus.required_benchmarks),
        "loaded_benchmarks": list(corpus.loaded_benchmarks),
    }
    if not hits:
        return {
            **evidence,
            "ok": corpus.complete,
            "detail": "clean" if corpus.complete else "incomplete_corpus",
            "benchmarks": [],
            "kinds": [],
        }
    benches = sorted({b for b, _, _ in hits})
    kinds = sorted({k for _, _, k in hits})
    detail = "exact_overlap" if "exact" in kinds else "near_overlap"
    return {
        **evidence,
        "ok": False,
        "detail": detail,
        "benchmarks": benches,
        "kinds": kinds,
    }


def near_duplicate_ids(
    rows: Sequence[Mapping[str, Any]],
    *,
    jaccard_threshold: float = 0.8,
) -> set[str]:
    """Ids to drop as near-duplicates of an earlier *other* id (not multi-sample siblings)."""
    drop: set[str] = set()
    seen_fp: dict[str, str] = {}
    kept_grams: list[tuple[str, set[str]]] = []
    seen_ids: set[str] = set()
    for row in rows:
        rid = str(row.get("id") or "")
        if not rid or rid in drop or rid in seen_ids:
            continue
        seen_ids.add(rid)
        q = normalize_text(strip_eq_markup(str(row.get("question") or "")))
        fp = user_fingerprint({"question": q})
        if fp in seen_fp and seen_fp[fp] != rid:
            drop.add(rid)
            continue
        grams = ngrams(q)
        for other_id, other_grams in kept_grams:
            if other_id == rid:
                continue
            if jaccard(grams, other_grams) >= jaccard_threshold:
                drop.add(rid)
                break
        if rid in drop:
            continue
        seen_fp[fp] = rid
        kept_grams.append((rid, grams))
    return drop


def annotate_decontam(
    rows: Sequence[Mapping[str, Any]],
    corpus: EvalCorpus,
    *,
    jaccard_threshold: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Copy rows with ``check.decontam``; mark near-dups. Returns (annotated, stats)."""
    near = near_duplicate_ids(rows, jaccard_threshold=jaccard_threshold)
    out: list[dict[str, Any]] = []
    n_contam = 0
    n_near = 0
    for row in rows:
        side = dict(row)
        rid = str(side.get("id") or "")
        check = dict(side.get("check") or {})
        q = str(side.get("question") or "")
        decontam = check_question_contamination(q, corpus)
        if rid in near:
            decontam = {
                **decontam,
                "ok": False,
                "detail": "near_duplicate",
                "benchmarks": list(decontam.get("benchmarks") or []),
            }
            n_near += 1
        elif not decontam["ok"]:
            n_contam += 1
        check["decontam"] = decontam
        side["check"] = check
        out.append(side)
    stats = {
        "n_in": len(rows),
        "dropped_contam": n_contam,
        "dropped_near_dup": n_near,
        "eval_docs": corpus.n_docs,
        "benchmark_coverage": corpus.coverage,
        "corpus_complete": corpus.complete,
        "required_benchmarks": list(corpus.required_benchmarks),
        "loaded_benchmarks": list(corpus.loaded_benchmarks),
    }
    return out, stats
