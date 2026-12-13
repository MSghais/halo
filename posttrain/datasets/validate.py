#!/usr/bin/env python3
"""CPU-only Halo data / config checks against Halo 1.3.0 data.md rules.

Exit codes (whitehalo convention): 0 = all PASS, 1 = any FAIL, 2 = usage error.

    
    uv sync --group local
    uv run --group local python datasets/validate.py --domain general --method sft -n 500
    uv run --group local python datasets/validate.py --config sft_path_check.yaml
    uv run --group local python datasets/validate.py --entry chat_ultrachat --method sft --fixtures-only

Not Halo training. Does not prove Modal accepts a YAML — still run Modal ::parse_config.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required: pip install pyyaml", file=sys.stderr)
    raise SystemExit(2) from None

DATASETS_DIR = Path(__file__).resolve().parent
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))
sys.path.insert(0, str(DATASETS_DIR.parents[1]))

from posttrain.layout import checkout_file, load_track  # noqa: E402

from catalog_lib import (  # noqa: E402
    CATALOG_PATH,
    as_list as catalog_as_list,
    load_catalog,
    resolve_domain_halo_dataset,
)

FIXTURES_DIR = DATASETS_DIR / "fixtures"

ALLOWED_ROLES = frozenset({"system", "user", "assistant"})

# Halo human-docs/data.md (1.3.0): required conversation columns per method.
METHOD_COLUMNS: dict[str, tuple[str, ...]] = {
    "sft": ("prompt",),  # or conversation_field rename
    "teacher-distill": ("messages",),
    "dpo": ("prompt", "chosen", "rejected"),
    "smpo": ("chosen", "rejected"),
    "kto": ("prompt", "completion", "label"),
    "grpo/offline": ("prompt", "completions", "rewards"),
    "offline": ("prompt", "completions", "rewards"),
}

NGRAM_N = 13


class CheckResult:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []  # level, name, detail

    def add(self, level: str, name: str, detail: str) -> None:
        self.rows.append((level, name, detail))
        print(f"{level:4}  {name}: {detail}")

    @property
    def failed(self) -> bool:
        return any(level == "FAIL" for level, _, _ in self.rows)


def load_yaml_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_config_path(raw: str, track: str | None) -> Path:
    """A path that exists as given, else one under the track's configs/ (or checkout-relative)."""
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    try:
        return load_track(track).config_path(raw)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"config not found: {raw}") from e


def as_list(val: object) -> list:
    return catalog_as_list(val)


def parse_hub_ref(ref: str) -> tuple[str, str | None, str | None]:
    """Return (path, subset_or_None, split_or_None) from Halo-style Hub refs.

    Supports: org/name, org/name@split, org/name:config, org/name:config@split
    """
    subset = None
    split = None
    s = ref.strip()
    if "@" in s:
        s, split = s.rsplit("@", 1)
        split = split or None
    if ":" in s:
        # Hub config / subset — only first colon after org/name
        path, subset = s.split(":", 1)
    else:
        path = s
    return path, subset, split


def resolve_chat_template_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    s = raw.strip()
    if not s.endswith((".jinja", ".jinja2", ".j2")):
        return None
    local = checkout_file(s)
    if not local.is_file():
        raise FileNotFoundError(f"chat_template not found: {raw} (resolved {local})")
    return local


def conversation_column(method: str, cfg: dict | None, *, catalog_field: str | None = None) -> str:
    """Resolve the chat column name.

    Halo SFT defaults to ``prompt`` unless ``conversation_field`` renames it.
    Catalog entries often set ``train.conversation_field: messages`` — prefer that
    when no YAML is passed.
    """
    cfg = cfg or {}
    if method in ("sft", "teacher-distill"):
        if cfg.get("conversation_field"):
            return str(cfg["conversation_field"])
        if catalog_field:
            return str(catalog_field)
        return "messages" if method == "teacher-distill" else "prompt"
    return "messages"


def entry_by_id(catalog: dict, entry_id: str) -> dict:
    hit = next((e for e in catalog.get("entries") or [] if e.get("id") == entry_id), None)
    if hit is None:
        raise KeyError(entry_id)
    return hit


def domain_train_refs(catalog: dict, domain: str) -> list[str]:
    return [str(x) for x in resolve_domain_halo_dataset(catalog, domain)]


def never_train_refs(catalog: dict) -> set[str]:
    out: set[str] = set()
    for e in catalog.get("entries") or []:
        train = e.get("train") or {}
        if train.get("train_policy") == "never":
            out.update(str(x) for x in as_list(train.get("halo_dataset")))
        for ev in as_list(e.get("eval")):
            if ev.get("train_policy") == "never":
                out.add(e.get("id", ""))
                if ev.get("hf_path"):
                    out.add(str(ev["hf_path"]))
                if ev.get("benchmark"):
                    out.add(str(ev["benchmark"]))
    return {x for x in out if x}


def fixture_path(entry_id: str) -> Path:
    return FIXTURES_DIR / f"{entry_id}.parquet"


def fixture_meta_path(entry_id: str) -> Path:
    return FIXTURES_DIR / f"{entry_id}.meta.json"


def load_fixture_rows(entry_id: str) -> list[dict]:
    path = fixture_path(entry_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing fixture {path}; run: uv run --group local python datasets/capture_fixtures.py"
        )
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    return table.to_pylist()


def stream_hub_rows(
    hf_path: str,
    *,
    split: str,
    subset: str | None,
    n: int,
) -> tuple[list[dict], str | None]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"path": hf_path, "split": split, "streaming": True}
    if subset:
        kwargs["name"] = subset
    ds = load_dataset(**kwargs)
    rows = []
    revision = None
    for i, row in enumerate(ds):
        if i >= n:
            break
        rows.append(dict(row))
    # Best-effort Hub revision from datasets info when available.
    info = getattr(ds, "info", None)
    revision = getattr(info, "version", None)
    if revision is not None:
        revision = str(revision)
    return rows, revision


def load_features_map(
    hf_path: str,
    *,
    split: str,
    subset: str | None,
) -> dict[str, str]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"path": hf_path, "split": f"{split}[:1]"}
    if subset:
        kwargs["name"] = subset
    ds = load_dataset(**kwargs)
    feats = ds.features
    return {name: str(feats[name]) for name in feats}


def check_row_shape(messages: Any, *, col: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(messages, list) or not messages:
        return [f"{col} must be a non-empty list of {{role, content}} dicts"]
    has_assistant = False
    for i, turn in enumerate(messages):
        if not isinstance(turn, dict):
            errs.append(f"{col}[{i}] is not a dict")
            continue
        role = turn.get("role")
        content = turn.get("content")
        if role not in ALLOWED_ROLES:
            errs.append(f"{col}[{i}].role={role!r} not in {sorted(ALLOWED_ROLES)}")
        if content is None or (isinstance(content, str) and content.strip() == ""):
            errs.append(f"{col}[{i}].content empty")
        if role == "assistant":
            has_assistant = True
    if not has_assistant:
        errs.append(f"{col} has no assistant turn")
    return errs


def tokenize_lengths(
    rows: list[Any],
    *,
    model_name: str,
    chat_template: str | None,
    max_length: int | None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    path = resolve_chat_template_path(chat_template)
    if path is not None:
        tok.chat_template = path.read_text(encoding="utf-8")
    elif chat_template and tok.chat_template is None:
        tok.chat_template = chat_template
    if tok.chat_template is None:
        raise RuntimeError(
            "tokenizer.chat_template unset; set chat_template in YAML (Ministral-3-Base needs jinja)"
        )
    lengths: list[int] = []
    for messages in rows:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        lengths.append(len(ids))
    lengths.sort()
    n = len(lengths)
    def pct(p: float) -> int:
        if n == 0:
            return 0
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return lengths[idx]

    over = 0
    if max_length is not None:
        over = sum(1 for L in lengths if L > max_length)
    return {
        "n": n,
        "p50": pct(50),
        "p95": pct(95),
        "max": lengths[-1] if lengths else 0,
        "frac_over_max_length": (over / n) if n else 0.0,
        "max_length": max_length,
    }


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def ngrams(text: str, n: int = NGRAM_N) -> set[str]:
    toks = normalize_text(text).split(" ")
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def messages_to_text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return str(messages)
    parts = []
    for turn in messages:
        if isinstance(turn, dict):
            parts.append(str(turn.get("content") or ""))
        else:
            parts.append(str(turn))
    return " ".join(parts)


def check_required_columns(
    result: CheckResult,
    *,
    method: str,
    columns: Iterable[str],
    conv_col: str,
) -> None:
    cols = set(columns)
    if method == "sft":
        ok = conv_col in cols or "prompt" in cols
        if ok:
            result.add("PASS", "required_columns", f"method=sft column present ({conv_col!r} or prompt)")
        else:
            result.add("FAIL", "required_columns", f"method=sft needs {conv_col!r} or prompt; have {sorted(cols)}")
        return
    needed = METHOD_COLUMNS.get(method)
    if needed is None:
        result.add("WARN", "required_columns", f"unknown method {method!r}; skipped")
        return
    if method == "teacher-distill":
        needed = (conv_col,)
    missing = [c for c in needed if c not in cols]
    if missing:
        result.add("FAIL", "required_columns", f"method={method} missing {missing}; have {sorted(cols)}")
    else:
        result.add("PASS", "required_columns", f"method={method} has {list(needed)}")


def check_mix_column_survival(
    result: CheckResult,
    feature_maps: list[tuple[str, dict[str, str]]],
    *,
    conv_col: str,
) -> None:
    if len(feature_maps) < 2:
        result.add("PASS", "mix_column_survival", "single source — no mix intersection")
        return
    common = set(feature_maps[0][1])
    for _, feats in feature_maps[1:]:
        common &= set(feats)
    missing_anywhere: dict[str, list[str]] = {}
    all_names = set().union(*(set(f) for _, f in feature_maps))
    for name in sorted(all_names - common):
        lacking = [src for src, feats in feature_maps if name not in feats]
        missing_anywhere[name] = lacking
    type_drop: list[str] = []
    for name in sorted(common):
        types = {feats[name] for _, feats in feature_maps}
        if len(types) > 1:
            type_drop.append(name)
    kept = sorted(common - set(type_drop))
    result.add(
        "PASS" if conv_col in kept else "FAIL",
        "mix_column_survival",
        f"kept={kept}; dropped_missing={missing_anywhere}; dropped_type={type_drop}; conv_col={conv_col!r}",
    )


def check_contamination_exclusion(
    result: CheckResult,
    dataset_refs: list[str],
    catalog: dict,
) -> None:
    banned = never_train_refs(catalog)
    hits = []
    for ref in dataset_refs:
        path, _, _ = parse_hub_ref(ref)
        for b in banned:
            if b and (b == ref or b == path or b in ref):
                hits.append((ref, b))
    # Also: catalog eval_benchmarks refs must not appear as train halo_dataset strings.
    for domain, dom in (catalog.get("domains") or {}).items():
        for ev in dom.get("eval_benchmarks") or []:
            ref = ev.get("ref")
            if not ref:
                continue
            try:
                ent = entry_by_id(catalog, ref)
            except KeyError:
                continue
            for tr in as_list((ent.get("train") or {}).get("halo_dataset")):
                if tr in dataset_refs:
                    hits.append((tr, f"eval_benchmark {domain}/{ref}"))
            for item in as_list(ent.get("eval")):
                hf = item.get("hf_path")
                if hf and any(hf in r or r.startswith(hf) for r in dataset_refs):
                    hits.append((hf, f"eval hf_path {domain}/{ref}"))
    if hits:
        result.add("FAIL", "eval_exclusion", f"train dataset includes never-train refs: {hits}")
    else:
        result.add("PASS", "eval_exclusion", "no eval_benchmarks / train_policy:never refs in dataset")


def check_ngram_overlap(
    result: CheckResult,
    train_texts: list[str],
    eval_texts: list[str],
) -> None:
    train_grams: set[str] = set()
    for t in train_texts:
        train_grams |= ngrams(t)
    flagged = 0
    for t in eval_texts:
        g = ngrams(t)
        if g and (g & train_grams):
            flagged += 1
    level = "WARN" if flagged else "PASS"
    result.add(
        level,
        "13gram_overlap",
        f"flagged_eval_items={flagged}/{len(eval_texts)} (n={NGRAM_N}); train_sample={len(train_texts)}",
    )


def resolve_eval_texts(catalog: dict, domain: str | None, n_eval: int) -> list[str]:
    if not domain:
        return []
    dom = (catalog.get("domains") or {}).get(domain) or {}
    texts: list[str] = []
    for ev in dom.get("eval_benchmarks") or []:
        ref = ev.get("ref")
        if not ref:
            continue
        ent = entry_by_id(catalog, ref)
        for item in as_list(ent.get("eval")):
            hf = item.get("hf_path")
            if not hf:
                continue
            split = item.get("split") or "test"
            subset = item.get("subset")
            try:
                rows, _ = stream_hub_rows(hf, split=split, subset=subset, n=n_eval)
            except Exception as exc:  # noqa: BLE001
                print(f"WARN  eval_load: {hf}@{split}: {exc}", file=sys.stderr)
                continue
            for row in rows:
                # Prefer common fields.
                for key in ("question", "problem", "prompt", "text", "messages"):
                    if key in row and row[key] is not None:
                        texts.append(messages_to_text(row[key]))
                        break
                else:
                    texts.append(messages_to_text(row))
    return texts


def rows_for_entry(
    catalog: dict,
    entry_id: str,
    *,
    n: int,
    fixtures_only: bool,
) -> tuple[list[dict], list[str]]:
    ent = entry_by_id(catalog, entry_id)
    train = ent.get("train") or {}
    if fixtures_only or fixture_path(entry_id).is_file():
        try:
            rows = load_fixture_rows(entry_id)
            cols = sorted(rows[0].keys()) if rows else []
            return rows[:n], cols
        except FileNotFoundError:
            if fixtures_only:
                raise
    if train.get("convert"):
        # Halo trains on the converted file, so the raw Hub columns are not what to check.
        path = checkout_file(str(as_list(train.get("halo_dataset"))[0]))
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; run: datasets/convert.py --entry {entry_id} -n 0")
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in itertools.islice(f, n)]
        return rows, sorted(rows[0].keys()) if rows else []
    hf = train.get("hf_path")
    if not hf:
        raise ValueError(f"entry {entry_id} has no train.hf_path")
    split = train.get("split") or "train"
    subset = train.get("subset")
    rows, _ = stream_hub_rows(hf, split=split, subset=subset, n=n)
    cols = sorted(rows[0].keys()) if rows else []
    return rows, cols


def validate_sources(
    result: CheckResult,
    *,
    catalog: dict,
    method: str,
    dataset_refs: list[str],
    entry_ids: list[str],
    cfg: dict | None,
    n: int,
    fixtures_only: bool,
    domain: str | None,
    skip_length: bool,
    skip_overlap: bool,
) -> None:
    catalog_fields = []
    for eid in entry_ids:
        try:
            cf = (entry_by_id(catalog, eid).get("train") or {}).get("conversation_field")
            if cf:
                catalog_fields.append(str(cf))
        except KeyError:
            pass
    catalog_field = catalog_fields[0] if len(set(catalog_fields)) == 1 else (
        catalog_fields[0] if catalog_fields else None
    )
    conv_col = conversation_column(method, cfg, catalog_field=catalog_field)
    check_contamination_exclusion(result, dataset_refs, catalog)

    feature_maps: list[tuple[str, dict[str, str]]] = []
    all_messages: list[Any] = []
    train_texts: list[str] = []

    for entry_id in entry_ids:
        ent = entry_by_id(catalog, entry_id)
        train = ent.get("train") or {}
        if not train:
            result.add("WARN", f"entry:{entry_id}", "no train side")
            continue
        entry_conv = conversation_column(
            method, cfg, catalog_field=train.get("conversation_field") or catalog_field
        )
        try:
            rows, cols = rows_for_entry(catalog, entry_id, n=n, fixtures_only=fixtures_only)
        except Exception as exc:  # noqa: BLE001
            result.add("FAIL", f"load:{entry_id}", str(exc))
            continue
        check_required_columns(result, method=method, columns=cols, conv_col=entry_conv)
        # Prefer conversation column; SFT may use prompt.
        col = entry_conv if entry_conv in (rows[0] if rows else {}) else ("prompt" if "prompt" in cols else entry_conv)
        shape_errs = 0
        for row in rows:
            if col not in row:
                shape_errs += 1
                continue
            errs = check_row_shape(row[col], col=col)
            if errs:
                shape_errs += 1
            else:
                all_messages.append(row[col])
                train_texts.append(messages_to_text(row[col]))
        if shape_errs:
            result.add("FAIL", f"row_shape:{entry_id}", f"{shape_errs}/{len(rows)} rows failed on {col!r}")
        else:
            result.add("PASS", f"row_shape:{entry_id}", f"{len(rows)} rows ok on {col!r}")

        hf = train.get("hf_path")
        if hf and not fixtures_only:
            try:
                feats = load_features_map(
                    hf,
                    split=train.get("split") or "train",
                    subset=train.get("subset"),
                )
                feature_maps.append((entry_id, feats))
            except Exception as exc:  # noqa: BLE001
                result.add("WARN", f"features:{entry_id}", f"could not load features: {exc}")
        elif fixture_path(entry_id).is_file():
            # Approximate features from fixture column types.
            feats = {k: type(v).__name__ for k, v in (rows[0].items() if rows else [])}
            feature_maps.append((entry_id, feats))

    check_mix_column_survival(result, feature_maps, conv_col=conv_col)

    if not skip_length and cfg and all_messages and cfg.get("model_name_or_path"):
        try:
            stats = tokenize_lengths(
                all_messages[: min(len(all_messages), n)],
                model_name=cfg["model_name_or_path"],
                chat_template=cfg.get("chat_template"),
                max_length=cfg.get("max_length"),
            )
            frac = stats["frac_over_max_length"]
            level = "FAIL" if frac > 0.25 else ("WARN" if frac > 0 else "PASS")
            result.add(
                level,
                "token_length",
                f"p50={stats['p50']} p95={stats['p95']} max={stats['max']} "
                f"frac_over_max_length={frac:.3f} (max_length={stats['max_length']})",
            )
        except Exception as exc:  # noqa: BLE001
            result.add("WARN", "token_length", f"skipped: {exc}")
    elif not skip_length:
        result.add("WARN", "token_length", "skipped (need --config with model_name_or_path)")

    if not skip_overlap:
        eval_texts = resolve_eval_texts(catalog, domain, n_eval=max(n, 200))
        if eval_texts and train_texts:
            check_ngram_overlap(result, train_texts, eval_texts)
        else:
            result.add(
                "WARN",
                "13gram_overlap",
                f"skipped (train_texts={len(train_texts)} eval_texts={len(eval_texts)}; pass --domain)",
            )


def entry_ids_for_refs(catalog: dict, refs: list[str]) -> list[str]:
    """Map Halo dataset refs back to catalog entry ids when possible."""
    by_halo: dict[str, str] = {}
    for e in catalog.get("entries") or []:
        for h in as_list((e.get("train") or {}).get("halo_dataset")):
            by_halo[str(h)] = e["id"]
            path, _, _ = parse_hub_ref(str(h))
            by_halo.setdefault(path, e["id"])
    out: list[str] = []
    for ref in refs:
        path, _, _ = parse_hub_ref(ref)
        eid = by_halo.get(ref) or by_halo.get(path)
        if eid and eid not in out:
            out.append(eid)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default=None, help="track under posttrain/tracks/")
    p.add_argument("--config", help="Halo YAML under the track's configs/ (or a path)")
    p.add_argument("--domain", help="catalog domain id")
    p.add_argument("--entry", help="catalog entry id")
    p.add_argument(
        "--method",
        default="sft",
        help="sft | teacher-distill | dpo | smpo | grpo/offline",
    )
    p.add_argument("-n", type=int, default=500, help="rows to sample per train source")
    p.add_argument("--fixtures-only", action="store_true", help="read datasets/fixtures only")
    p.add_argument("--skip-length", action="store_true")
    p.add_argument("--skip-overlap", action="store_true")
    args = p.parse_args(argv)

    if not args.config and not args.domain and not args.entry:
        print("provide --config and/or --domain and/or --entry", file=sys.stderr)
        return 2

    catalog = load_catalog()
    cfg: dict | None = None
    dataset_refs: list[str] = []
    entry_ids: list[str] = []
    domain = args.domain

    if args.config:
        cfg_path = resolve_config_path(args.config, args.track)
        cfg = load_yaml_config(cfg_path)
        dataset_refs = [str(x) for x in as_list(cfg.get("dataset"))]
        entry_ids = entry_ids_for_refs(catalog, dataset_refs)
        if not entry_ids and dataset_refs:
            print(f"WARN: no catalog entries for dataset refs {dataset_refs}", file=sys.stderr)

    if args.domain:
        if args.domain not in (catalog.get("domains") or {}):
            print(f"unknown domain: {args.domain}", file=sys.stderr)
            return 2
        domain = args.domain
        refs = domain_train_refs(catalog, args.domain)
        dataset_refs = refs or dataset_refs
        entry_ids = entry_ids_for_refs(catalog, refs) or [
            s["ref"]
            for s in (catalog["domains"][args.domain].get("train_sources") or [])
            if s.get("include_in_halo", True)
        ]

    if args.entry:
        entry_ids = [args.entry]
        ent = entry_by_id(catalog, args.entry)
        dataset_refs = [str(x) for x in as_list((ent.get("train") or {}).get("halo_dataset"))] or dataset_refs
        domain = domain or ent.get("domain")

    if not entry_ids:
        print("no entry ids to validate", file=sys.stderr)
        return 2

    result = CheckResult()
    # Refuse emitting mix_weight_intent as dataset_ratio (documentation check on catalog domains).
    for dname, dom in (catalog.get("domains") or {}).items():
        for src in dom.get("train_sources") or []:
            if "weight" in src and "mix_weight_intent" not in src:
                result.add(
                    "FAIL",
                    "ratio_semantics",
                    f"domain {dname} still has legacy weight= (rename to mix_weight_intent)",
                )
            if "dataset_ratio" in src:
                result.add(
                    "FAIL",
                    "ratio_semantics",
                    f"domain {dname} train_sources must not set dataset_ratio (that is a Halo keep-fraction)",
                )
    if not any(name == "ratio_semantics" for _, name, _ in result.rows):
        result.add("PASS", "ratio_semantics", "catalog uses mix_weight_intent; not emitted as dataset_ratio")

    validate_sources(
        result,
        catalog=catalog,
        method=args.method,
        dataset_refs=dataset_refs,
        entry_ids=entry_ids,
        cfg=cfg,
        n=args.n,
        fixtures_only=args.fixtures_only,
        domain=domain,
        skip_length=args.skip_length,
        skip_overlap=args.skip_overlap,
    )

    print(f"\n# summary: fails={sum(1 for l,_,_ in result.rows if l=='FAIL')} "
          f"warns={sum(1 for l,_,_ in result.rows if l=='WARN')} "
          f"passes={sum(1 for l,_,_ in result.rows if l=='PASS')}")
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
