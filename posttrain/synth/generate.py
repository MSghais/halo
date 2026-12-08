"""CLI: ``python -m posttrain.synth.generate template|grounded ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from posttrain.synth.config import apply_cli_overrides, load_config
from posttrain.synth.export import write_exports
from posttrain.synth.grounded import generate_grounded
from posttrain.synth.publish import publish_domain
from posttrain.synth.teachers import open_roles
from posttrain.synth.template import generate_template
from posttrain.synth.writer import OUT_ROOT, RunWriter


def _add_shared_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="synth config YAML")
    p.add_argument("--model", default=None, help="sets roles.all")
    p.add_argument("--question-model", default=None)
    p.add_argument("--reasoning-model", default=None)
    p.add_argument("--answer-model", default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--max-pages", type=int, default=None)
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

    tp = sub.add_parser("template", help="template-answer (physics WebInstruct)")
    _add_shared_flags(tp)
    tp.add_argument("--domain", default="physics")

    gp = sub.add_parser("grounded", help="grounded open-book (insurance manuals)")
    _add_shared_flags(gp)
    gp.add_argument("--domain", default="insurance")
    gp.add_argument("--doc", default="conditions_generales", help="train doc stem")
    gp.add_argument("--web", default=None, help="optional Tavily query for allowlisted pages")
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
        n=args.n,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_pages=args.max_pages,
        no_publish=args.no_publish,
        private=True if args.private else None,
        public=args.public,
        replace=args.replace,
    )
    roles = open_roles(cfg)
    domain = args.domain
    with RunWriter.open(domain, root=args.out_root) as writer:
        if args.mode == "template":
            summary = generate_template(domain=domain, cfg=cfg, roles=roles, writer=writer)
        else:
            summary = generate_grounded(
                domain=domain,
                doc_id=args.doc,
                cfg=cfg,
                roles=roles,
                writer=writer,
                web_query=args.web,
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
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary["publish"] = pub
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 — CLI surface
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
