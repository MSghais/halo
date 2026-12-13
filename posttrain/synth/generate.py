"""CLI: ``python -m posttrain.synth.generate template|grounded|code|tool_trace|<domain seed command> ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from posttrain.datasets.prepare import require_publishable_license
from posttrain.synth.code import generate_code
from posttrain.synth.config import (
    apply_cli_overrides,
    load_config,
    resolve_fanout_teachers,
    resolve_independent_teacher,
)
from posttrain.synth.decontam import build_eval_corpus
from posttrain.synth.domains import seed_commands
from posttrain.synth.export import read_jsonl, write_exports, write_jsonl
from posttrain.synth.grounded import generate_grounded
from posttrain.synth.lengths import TrainingTokenBudget
from posttrain.synth.log import log
from posttrain.synth.meta import domain_spec, resolve_template_source
from posttrain.synth.publish import (
    default_hub_downloader,
    publish_domain,
    pull_hub_jsonl,
    repo_exists,
    resolve_hub_layout,
)
from posttrain.synth.sandbox import verify_sandbox
from posttrain.synth.teachers import open_roles
from posttrain.synth.template import generate_template, snapshot_known_paths
from posttrain.synth.webseeds import coverage_counts, require_grounded_web
from posttrain.synth.workplace import generate_workplace
from posttrain.synth.writer import OUT_ROOT, RunWriter


def _add_shared_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="synth config YAML")
    p.add_argument("--model", default=None, help="sets roles.all")
    p.add_argument("--question-model", default=None)
    p.add_argument("--reasoning-model", default=None)
    p.add_argument("--answer-model", default=None)
    p.add_argument("--judge-model", default=None, help="sets decisions.judge.model")
    p.add_argument("--label-model", default=None, help="sets decisions.label.model")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-pages", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="Hub shuffle or manual sampling seed")
    p.add_argument("--offset", type=int, default=None, help="skip first N matching Hub rows")
    p.add_argument(
        "--sample-all",
        action="store_true",
        help="always draw k samples (for DPO / offline GRPO); SFT keeps first kept only",
    )
    p.add_argument(
        "--no-judge",
        action="store_true",
        help="skip the decision calls (decisions.judge, decisions.label in the config)",
    )
    p.add_argument(
        "--teacher-pool",
        default=None,
        help="comma-separated model names for blind-solve fallback order",
    )
    p.add_argument(
        "--no-teacher-fallback",
        action="store_true",
        help="disable trying the next teacher_pool member on gold mismatch",
    )
    p.add_argument(
        "--teacher-fanout",
        action="store_true",
        help="every --teacher-pool member solves every seed --samples times (template modes only)",
    )
    p.add_argument(
        "--rerun-known",
        action="store_true",
        help="solve seeds already in the local or Hub dataset again (with --teacher-fanout, appends)",
    )
    p.add_argument(
        "--no-critic-revise",
        action="store_true",
        help="disable one critic revise after judge_rejected",
    )
    p.add_argument(
        "--student-model",
        default=None,
        help="named model for optional pass@k scoring (default: limits.student_model)",
    )
    p.add_argument(
        "--score-student",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run student pass@k during generate and drop extremes (default: off)",
    )
    p.add_argument("--no-publish", action="store_true")
    p.add_argument("--private", action="store_true", help="force private (default)")
    p.add_argument("--public", action="store_true", help="make the Hub dataset public")
    p.add_argument(
        "--replace",
        action="store_true",
        help="overwrite Hub dataset instead of pull+append (default append=true)",
    )
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Synthetic SFT data (template or grounded).")
    sub = p.add_subparsers(dest="mode", required=True)

    tp = sub.add_parser("template", help="generate answers from a question/answer dataset")
    _add_shared_flags(tp)
    tp.add_argument("--domain", default="physics")
    tp.add_argument("--student-tokenizer", default=None, help="target student tokenizer for complete-answer length checks")
    tp.add_argument("--max-training-tokens", type=int, default=None, help="maximum full conversation tokens; requires --student-tokenizer")
    tp.add_argument(
        "--dataset",
        default=None,
        help="Hugging Face dataset id; defaults to the domain's taxonomy template_source",
    )
    tp.add_argument("--dataset-config", default=None, help="dataset configuration name")
    tp.add_argument(
        "--split", default="train", help="source training split; evaluation names are refused"
    )
    tp.add_argument("--revision", default=None, help="Hub branch, tag, or commit")
    tp.add_argument("--question-field", default="question", help="source column for the question")
    tp.add_argument("--answer-field", default="answer", help="source column for the reference answer")
    tp.add_argument("--category-field", default=None, help="optional source column to filter")
    tp.add_argument(
        "--category", default=None, help="keep rows whose category field equals this value"
    )
    tp.add_argument(
        "--source-license", default=None, help="source licence label recorded in provenance"
    )
    tp.add_argument(
        "--seeds",
        type=Path,
        default=None,
        help="JSONL of instruction-only seeds (e.g. datasets/out/<entry>.seeds.jsonl); skips Hub stream",
    )

    gp = sub.add_parser("grounded", help="grounded open-book (insurance manuals)")
    _add_shared_flags(gp)
    gp.add_argument("--domain", default="insurance")
    gp.add_argument("--doc", default="conditions_generales", help="train doc stem")
    gp.add_argument("--web", default=None, help="optional Tavily query for allowlisted pages")
    gp.add_argument(
        "--web-coverage",
        action="store_true",
        help="fill under-covered taxonomy leaves via allowlisted web search",
    )

    cp = sub.add_parser("code", help="output prediction: sandbox-executed gold, blind solver")
    _add_shared_flags(cp)
    cp.add_argument("--domain", default="code")

    wp = sub.add_parser(
        "tool_trace",
        help="workplace tool traces: program-checked mail/chat/calendar/wait/refuse",
    )
    _add_shared_flags(wp)
    wp.add_argument("--domain", default="general_worker")

    template_parsers = [tp]
    for command in seed_commands().values():
        dp = sub.add_parser(command.name, help=command.help)
        template_parsers.append(dp)
        _add_shared_flags(dp)
        if command.default_domain:
            dp.add_argument("--domain", default=command.default_domain)
        else:
            dp.add_argument("--domain", required=True)
        command.add_arguments(dp)
    for parser in template_parsers:
        parser.add_argument(
            "--independent-teacher", help="require a second blind reference match instead of fallback"
        )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    cfg = apply_cli_overrides(
        cfg,
        model=args.model,
        question_model=args.question_model,
        reasoning_model=args.reasoning_model,
        answer_model=args.answer_model,
        judge_model=args.judge_model,
        label_model=args.label_model,
        n=args.n,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_pages=args.max_pages,
        no_publish=args.no_publish,
        private=True if args.private else None,
        public=args.public,
        replace=args.replace,
        seed=args.seed,
        offset=args.offset,
        sample_all=True if args.sample_all else None,
        no_judge=args.no_judge,
        teacher_pool=(
            [x.strip() for x in args.teacher_pool.split(",") if x.strip()]
            if getattr(args, "teacher_pool", None)
            else None
        ),
        no_teacher_fallback=bool(getattr(args, "no_teacher_fallback", False)),
        teacher_fanout=True if args.teacher_fanout else None,
        rerun_known=True if args.rerun_known else None,
        no_critic_revise=bool(getattr(args, "no_critic_revise", False)),
        student_model=getattr(args, "student_model", None),
        score_student=getattr(args, "score_student", None),
    )
    if getattr(args, "independent_teacher", None):
        if args.teacher_pool or args.no_teacher_fallback:
            raise ValueError("--independent-teacher replaces fallback; omit fallback flags")
        cfg = replace(cfg, limits=replace(cfg.limits, independent_teacher=args.independent_teacher))
        resolve_independent_teacher(cfg)
    if (cfg.limits.teacher_fanout or cfg.limits.rerun_known) and args.mode not in ("template", *seed_commands()):
        raise ValueError(f"--teacher-fanout and --rerun-known run in template modes, not {args.mode!r}")
    if cfg.limits.teacher_fanout:
        resolve_fanout_teachers(cfg)
    template_source = None
    template_seeds: list[dict[str, Any]] | None = None
    corpus = None
    token_budget = None
    if args.mode == "template":
        if bool(args.student_tokenizer) != (args.max_training_tokens is not None):
            raise ValueError("give both --student-tokenizer and --max-training-tokens")
        if args.student_tokenizer:
            from transformers import AutoTokenizer  # noqa: PLC0415 — optional target-tokenizer audit

            token_budget = TrainingTokenBudget(
                AutoTokenizer.from_pretrained(args.student_tokenizer), args.student_tokenizer, args.max_training_tokens
            )
        seeds_path = getattr(args, "seeds", None)
        if seeds_path is not None:
            if args.dataset is not None:
                raise ValueError("--seeds cannot be combined with --dataset")
            path = Path(seeds_path)
            if not path.is_file():
                raise ValueError(f"--seeds file not found: {path}")
            loaded = list(read_jsonl(path))
            if not loaded:
                raise ValueError(f"--seeds file is empty: {path}")
            limit = int(cfg.limits.n)
            offset = int(cfg.limits.offset or 0)
            template_seeds = loaded[offset : offset + limit]
            if not template_seeds:
                raise ValueError(
                    f"--seeds has {len(loaded)} rows but offset={offset} n={limit} leaves none"
                )
            log(
                f"template seeds: using {len(template_seeds)} of {len(loaded)} "
                f"from {path} (offset={offset})"
            )
        elif args.dataset is None:
            template_source = resolve_template_source(args.domain)
        else:
            split_name = args.split.casefold().replace("-", "_").split("_")
            if {"test", "eval", "evaluation", "validation", "valid"} & set(split_name):
                raise ValueError("template generation refuses evaluation splits; use training data")
            if args.category is not None and not args.category_field:
                raise ValueError("--category requires --category-field")
            require_publishable_license(args.dataset, args.source_license)
            template_source = {
                "dataset": args.dataset,
                "config": args.dataset_config,
                "split": args.split,
                "revision": args.revision,
                "question_field": args.question_field,
                "answer_field": args.answer_field,
                "category_field": args.category_field,
                "category": args.category,
                "source_license": args.source_license,
            }
    commands = seed_commands()
    template_like = ("template", *commands)
    if args.mode in template_like and cfg.publish.enabled:
        if not cfg.limits.judge:
            raise ValueError("template publication requires a reasoning judge; use --no-publish for unchecked experiments")
        corpus = build_eval_corpus(args.domain)
    injected_seeds, injected_note = None, ""
    if args.mode in commands:
        injected_seeds, injected_note = commands[args.mode].fetch_seeds(args, cfg)
    if args.mode == "code":
        verify_sandbox(cfg.sandbox)
    # Workplace bank needs no teacher API; skip role clients.
    roles = None if args.mode == "tool_trace" else open_roles(cfg)
    domain = args.domain
    out_dir = Path(args.out_root) / domain
    known_paths = snapshot_known_paths(out_dir)
    web_coverage = bool(getattr(args, "web_coverage", False))
    web_query = getattr(args, "web", None)
    if args.mode == "template" and (web_coverage or web_query):
        mode = str(domain_spec(domain).get("mode") or "template")
        raise ValueError(
            f"web search flags require a grounded domain; {domain!r} has mode {mode!r}"
        )
    if args.mode == "grounded" and (web_coverage or web_query):
        require_grounded_web(domain)
    if args.mode in template_like and cfg.publish.enabled and cfg.publish.append:
        # Pull Hub fingerprints so a fresh local dir still skips published seeds.
        try:
            token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            api = HfApi(token=token)
            layout = resolve_hub_layout(domain, repo=cfg.publish.repo, api=api)
            repo_id = layout.repo_id
            if repo_exists(api, repo_id):
                download = default_hub_downloader(token)
                out_dir.mkdir(parents=True, exist_ok=True)
                for hub_path, local_name in (
                    (layout.sidecar, ".hub_sidecar.jsonl"),
                    (layout.train, ".hub_train.jsonl"),
                ):
                    rows = pull_hub_jsonl(repo_id, hub_path, download=download)
                    if not rows:
                        continue
                    dest = out_dir / local_name
                    write_jsonl(dest, rows)
                    known_paths.append(dest)
                    log(f"skip_known: loaded {len(rows)} rows from hub {repo_id}/{hub_path}")
        except Exception as exc:  # noqa: BLE001 — Hub probe is best-effort before generate
            log(f"skip_known: hub probe skipped ({exc})")
    # Count coverage before RunWriter truncates the local sidecar.
    coverage = None
    if args.mode == "grounded" and web_coverage:
        count_paths = [out_dir / "sidecar.jsonl", out_dir / ".hub_sidecar.jsonl"]
        if cfg.publish.enabled and cfg.publish.append:
            try:
                token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                api = HfApi(token=token)
                layout = resolve_hub_layout(domain, repo=cfg.publish.repo, api=api)
                repo_id = layout.repo_id
                if repo_exists(api, repo_id):
                    download = default_hub_downloader(token)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    rows = pull_hub_jsonl(repo_id, layout.sidecar, download=download)
                    if rows:
                        dest = out_dir / ".hub_sidecar.jsonl"
                        write_jsonl(dest, rows)
                        log(f"web_coverage: loaded {len(rows)} hub sidecar rows from {repo_id}")
            except Exception as exc:  # noqa: BLE001 — Hub probe is best-effort
                log(f"web_coverage: hub sidecar probe skipped ({exc})")
        coverage = coverage_counts(count_paths)
        log(f"web_coverage: {sum(coverage.values())} kept rows across {len(coverage)} leaves")
    with RunWriter.open(domain, root=args.out_root) as writer:
        if args.mode == "template":
            summary = generate_template(
                domain=domain,
                cfg=cfg,
                roles=roles,
                writer=writer,
                source=template_source,
                seeds=template_seeds,
                known_paths=known_paths or None,
                corpus=corpus,
                token_budget=token_budget,
            )
        elif args.mode in commands:
            summary = generate_template(
                domain=domain,
                cfg=cfg,
                roles=roles,
                writer=writer,
                seeds=injected_seeds,
                known_paths=known_paths or None,
                corpus=corpus,
            )
            summary["source_note"] = injected_note
        elif args.mode == "code":
            summary = generate_code(
                domain=domain, cfg=cfg, roles=roles, writer=writer, known_paths=known_paths
            )
        elif args.mode == "tool_trace":
            # At least two completions so export can build offline GRPO groups.
            samples = max(2, int(cfg.limits.samples or 2))
            summary = generate_workplace(
                domain=domain,
                writer=writer,
                n=cfg.limits.n,
                samples=samples,
            )
        else:
            summary = generate_grounded(
                domain=domain,
                doc_id=args.doc,
                cfg=cfg,
                roles=roles,
                writer=writer,
                web_query=web_query,
                web_coverage=web_coverage,
                coverage=coverage,
                known_paths=known_paths if cfg.publish.append else (),
            )
    summary["train_path"] = str(writer.train_path)
    summary["sidecar_path"] = str(writer.sidecar_path)
    export_summary = write_exports(writer.out_dir, sidecar_path=writer.sidecar_path)
    summary["exports"] = export_summary.get("exports") or {}
    try:
        pub = publish_domain(
            domain=domain,
            mode=summary["mode"],
            train_path=writer.train_path,
            sidecar_path=writer.sidecar_path,
            settings=cfg.publish,
            teachers=summary.get("teachers") or [],
            source_note=summary.get("source_note") or "",
            n_kept=summary.get("kept") or 0,
        )
    except RuntimeError as exc:
        summary["publish"] = {"status": "error", "detail": str(exc)}
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        sys.stderr.write(f"error: {exc}\n")
        return 1
    summary["publish"] = pub
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 — CLI surface
        sys.stderr.write(f"error: {exc}\n")
        raise SystemExit(1) from exc
