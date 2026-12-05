#!/usr/bin/env python3
"""Compose Halo YAMLs from catalog domains + student/teacher registry.

Usage (repo root):

    python scripts/compose_config.py list domains
    python scripts/compose_config.py list students
    python scripts/compose_config.py show domain math
    python scripts/compose_config.py compose \\
      --method sft --domain math --student ministral3-3b-base
    python scripts/compose_config.py compose \\
      --method teacher-distill --domain general --student ministral3-3b-base \\
      --teacher ministral3-8b-base
    python scripts/compose_config.py matrix \\
      --method sft

Does not launch Modal. Refuses domains with halo_ready: false. Distill refuses
tokenizer_family mismatch.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    print("PyYAML required: pip install pyyaml", file=sys.stderr)
    raise SystemExit(2) from None

_SCRIPTS = Path(__file__).resolve().parent
_WORKSHOP = _SCRIPTS.parent
_REPO_ROOT = _WORKSHOP.parent
_DATASETS = _WORKSHOP / "datasets"
_CONFIGS = _WORKSHOP / "configs"
_GENERATED = _CONFIGS / "generated"
_TEMPLATES = _CONFIGS / "templates"
_MODELS = _WORKSHOP / "models.yaml"
# Checkout-relative prefix for Halo launches from the Halo repo root.
_CHECKOUT_CONFIGS = "mistral-ft/configs"

if str(_DATASETS) not in sys.path:
    sys.path.insert(0, str(_DATASETS))

from catalog_lib import (  # noqa: E402
    domain_eval_benchmarks,
    load_catalog,
    resolve_domain_halo_dataset,
)

METHODS = ("sft", "teacher-distill")


def load_models(path: Path | None = None) -> dict:
    target = path or _MODELS
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def _method_slug(method: str) -> str:
    return method.replace("/", "-")


def stem_for(
    student_id: str,
    domain: str,
    method: str,
    teacher_id: str | None = None,
) -> str:
    parts = [student_id, domain, _method_slug(method)]
    if teacher_id:
        parts.append(teacher_id)
    return "__".join(parts)


def load_template(method: str) -> dict:
    name = "sft_base.yaml" if method == "sft" else "distill_base.yaml"
    path = _TEMPLATES / name
    if not path.is_file():
        raise FileNotFoundError(f"missing template: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"template must be a mapping: {path}")
    return data


def resolve_checkout_path(raw: str | None) -> str | None:
    """Map a template/data path to a Halo-repo-root-relative path.

    Accepts null, absolute paths, Modal `/configs/...`, paths under configs/, or
    already-prefixed `mistral-ft/configs/...` values.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith(_CHECKOUT_CONFIGS + "/"):
        return text
    if text.startswith("/configs/"):
        return f"{_CHECKOUT_CONFIGS}/{text[len('/configs/') :]}"
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            rel = candidate.resolve().relative_to(_CONFIGS.resolve()).as_posix()
        except ValueError as e:
            raise ValueError(
                f"path outside mistral-ft/configs/: {text}"
            ) from e
        return f"{_CHECKOUT_CONFIGS}/{rel}"
    # Relative to configs/ (e.g. templates/foo.jinja or data/fr_regulated/x.jsonl).
    under_configs = (_CONFIGS / text).resolve()
    if under_configs.is_file() or text.startswith(("templates/", "data/", "generated/")):
        return f"{_CHECKOUT_CONFIGS}/{Path(text).as_posix()}"
    # Already repo-root relative (mistral-ft/...).
    if text.startswith("mistral-ft/"):
        return text
    return f"{_CHECKOUT_CONFIGS}/{Path(text).as_posix()}"


def rewrite_dataset_paths(dataset: list | str) -> list | str:
    """Rewrite local JSONL dataset entries to checkout-relative paths."""

    def _one(item: str) -> str:
        if item.startswith(("/", "mistral-ft/", "configs/")) or item.endswith(".jsonl"):
            if item.startswith(("http://", "https://")):
                return item
            # Hub ids look like org/name or org/name@split — leave them alone.
            if "/" in item and not item.endswith(".jsonl") and not item.startswith(
                ("/", "mistral-ft/", "configs/", "./")
            ):
                return item
            resolved = resolve_checkout_path(item)
            return resolved if resolved is not None else item
        return item

    if isinstance(dataset, list):
        return [_one(str(x)) for x in dataset]
    return _one(str(dataset))


def _require_student(models: dict, student_id: str) -> dict:
    students = models.get("students") or {}
    if student_id not in students:
        known = ", ".join(sorted(students)) or "(none)"
        raise ValueError(f"unknown student: {student_id}; known: {known}")
    return dict(students[student_id])


def _require_teacher(models: dict, teacher_id: str) -> dict:
    teachers = models.get("teachers") or {}
    if teacher_id not in teachers:
        known = ", ".join(sorted(teachers)) or "(none)"
        raise ValueError(f"unknown teacher: {teacher_id}; known: {known}")
    return dict(teachers[teacher_id])


def _require_domain(catalog: dict, domain_id: str) -> dict:
    domains = catalog.get("domains") or {}
    if domain_id not in domains:
        known = ", ".join(sorted(domains)) or "(none)"
        raise ValueError(f"unknown domain: {domain_id}; known: {known}")
    return dict(domains[domain_id])


def compose_payload(
    *,
    method: str,
    domain_id: str,
    student_id: str,
    teacher_id: str | None,
    catalog: dict,
    models: dict,
) -> tuple[dict, dict, str]:
    if method not in METHODS:
        raise ValueError(f"unsupported method: {method}; expected {METHODS}")

    dom = _require_domain(catalog, domain_id)
    if not dom.get("halo_ready"):
        raise ValueError(
            f"domain {domain_id!r} is not halo_ready; "
            "convert train sources to messages before compose"
        )
    halo_dataset = resolve_domain_halo_dataset(catalog, domain_id)
    if not halo_dataset:
        raise ValueError(f"domain {domain_id!r} has empty resolved halo_dataset")

    student = _require_student(models, student_id)
    teacher = None
    if method == "teacher-distill":
        if not teacher_id:
            raise ValueError("--teacher is required for method teacher-distill")
        teacher = _require_teacher(models, teacher_id)
        sf = student.get("tokenizer_family")
        tf = teacher.get("tokenizer_family")
        if sf != tf:
            raise ValueError(
                f"tokenizer_family mismatch: student {student_id}={sf!r} "
                f"vs teacher {teacher_id}={tf!r}"
            )
    elif teacher_id:
        raise ValueError("--teacher is only valid with --method teacher-distill")

    stem = stem_for(student_id, domain_id, method, teacher_id)
    cfg = load_template(method)
    cfg["model_name_or_path"] = student["model_name_or_path"]
    cfg["dataset"] = rewrite_dataset_paths(halo_dataset)
    cfg["conversation_field"] = cfg.get("conversation_field") or "messages"
    cfg["output_dir"] = f"checkpoints/{stem}"
    cfg["run_name"] = stem
    cfg["report_to"] = "none"

    chat_template = student.get("chat_template")
    if chat_template:
        cfg["chat_template"] = resolve_checkout_path(chat_template)
    else:
        cfg.pop("chat_template", None)
    assistant = student.get("assistant_message_template")
    if assistant:
        cfg["assistant_message_template"] = assistant

    if teacher is not None:
        cfg["teacher_model"] = teacher["model_name_or_path"]

    evals = domain_eval_benchmarks(catalog, domain_id)
    meta = {
        "student_id": student_id,
        "teacher_id": teacher_id,
        "domain": domain_id,
        "method": method,
        "halo_dataset": cfg["dataset"],
        "eval_benchmarks": evals,
        "tokenizer_family": student.get("tokenizer_family"),
        "model_name_or_path": student["model_name_or_path"],
        "teacher_model": (teacher or {}).get("model_name_or_path"),
        "stem": stem,
        "claim": False,
        "checkout_root": str(_REPO_ROOT),
        "note": (
            "Generated by compose_config.py. Paths are relative to the Halo "
            "checkout root. Never put eval_benchmarks into dataset: "
            "(train_policy: never). report_to is none."
        ),
    }
    return cfg, meta, stem


def _header_comment(meta: dict) -> str:
    primary = [
        e.get("ref")
        for e in (meta.get("eval_benchmarks") or [])
        if e.get("role") == "primary"
    ]
    lines = [
        f"# Generated by compose_config.py — not a claim.",
        f"# student={meta['student_id']} domain={meta['domain']} method={meta['method']}",
    ]
    if meta.get("teacher_id"):
        lines.append(f"# teacher={meta['teacher_id']}")
    lines.append(f"# primary_eval={','.join(primary) or '(none)'}")
    lines.append(
        "# WARNING: never put catalog eval_benchmarks into dataset: "
        "(train_policy: never)."
    )
    lines.append("")
    return "\n".join(lines)


def write_composed(cfg: dict, meta: dict, stem: str) -> tuple[Path, Path]:
    _GENERATED.mkdir(parents=True, exist_ok=True)
    yaml_path = _GENERATED / f"{stem}.yaml"
    meta_path = _GENERATED / f"{stem}.meta.json"
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    yaml_path.write_text(_header_comment(meta) + body, encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return yaml_path, meta_path


def _rel_config(path: Path) -> str:
    return path.relative_to(_CONFIGS).as_posix()


def _print_next(method: str, rel: str) -> None:
    checkout_cfg = f"mistral-ft/configs/{rel}"
    dry = (
        "python mistral-ft/scripts/launch_halo.py "
        f"--method {method} --config {rel} --dry-run"
    )
    halo = (
        f"halo launch {method} {checkout_cfg} -n 1 -- "
        "--max_steps=10 --report_to=none"
    )
    modal = (
        "HALO_HF_PUSH=0 modal run mistral-ft/modal/halo_app.py::dry_run "
        f"--method {method} --config {rel}"
    )
    print(f"# next: {dry}")
    print(f"# checkout: {halo}")
    print(f"# modal: {modal}")


def cmd_list(args: argparse.Namespace) -> int:
    what = args.what
    catalog = load_catalog()
    models = load_models()

    if what == "domains":
        domains = catalog.get("domains") or {}
        print(f"{'domain':12} {'ready':5} {'#train':6} {'#eval':5} sector")
        print("-" * 56)
        for name, dom in sorted(domains.items()):
            n_train = len(dom.get("train_sources") or [])
            n_eval = len(dom.get("eval_benchmarks") or [])
            print(
                f"{name:12} {str(bool(dom.get('halo_ready'))):5} "
                f"{n_train:<6} {n_eval:<5} {dom.get('sector') or ''}"
            )
        return 0

    if what == "students":
        students = models.get("students") or {}
        print(f"{'id':22} {'role':10} {'tokenizer_family':24} model")
        print("-" * 88)
        for sid, row in sorted(students.items()):
            print(
                f"{sid:22} {str(row.get('role') or ''):10} "
                f"{str(row.get('tokenizer_family') or ''):24} "
                f"{row.get('model_name_or_path')}"
            )
        return 0

    if what == "teachers":
        teachers = models.get("teachers") or {}
        print(f"{'id':22} {'tokenizer_family':24} model")
        print("-" * 72)
        for tid, row in sorted(teachers.items()):
            print(
                f"{tid:22} {str(row.get('tokenizer_family') or ''):24} "
                f"{row.get('model_name_or_path')}"
            )
        return 0

    print(f"unknown list target: {what}", file=sys.stderr)
    return 2


def cmd_show(args: argparse.Namespace) -> int:
    if args.kind != "domain":
        print(f"unknown show kind: {args.kind}", file=sys.stderr)
        return 2
    catalog = load_catalog()
    domain_id = args.name
    try:
        dom = _require_domain(catalog, domain_id)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    payload = {
        "id": domain_id,
        "sector": dom.get("sector"),
        "halo_ready": dom.get("halo_ready"),
        "train_sources": dom.get("train_sources") or [],
        "eval_benchmarks": domain_eval_benchmarks(catalog, domain_id),
        "resolved_halo_dataset": resolve_domain_halo_dataset(catalog, domain_id),
        "notes": dom.get("notes"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    models = load_models()
    try:
        cfg, meta, stem = compose_payload(
            method=args.method,
            domain_id=args.domain,
            student_id=args.student,
            teacher_id=args.teacher,
            catalog=catalog,
            models=models,
        )
    except (ValueError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2

    yaml_path, meta_path = write_composed(cfg, meta, stem)
    rel = _rel_config(yaml_path)
    print(f"wrote {yaml_path}")
    print(f"wrote {meta_path}")
    print(f"config={rel}")
    _print_next(args.method, rel)
    return 0


def cmd_matrix(args: argparse.Namespace) -> int:
    catalog = load_catalog()
    models = load_models()
    method = args.method
    domains = {
        name: dom
        for name, dom in (catalog.get("domains") or {}).items()
        if dom.get("halo_ready")
    }
    students = models.get("students") or {}
    teachers = models.get("teachers") or {}

    cells: list[tuple[str, str, str | None]] = []
    for domain_id in sorted(domains):
        for student_id, student in sorted(students.items()):
            if method == "sft":
                cells.append((domain_id, student_id, None))
                continue
            sf = student.get("tokenizer_family")
            for teacher_id, teacher in sorted(teachers.items()):
                if teacher.get("tokenizer_family") != sf:
                    continue
                cells.append((domain_id, student_id, teacher_id))

    if not cells:
        print("no matrix cells (no halo_ready domains or no compatible pairs)", file=sys.stderr)
        return 2

    print(f"# matrix method={method} cells={len(cells)} (write YAML + argv; no Modal)\n")
    for domain_id, student_id, teacher_id in cells:
        try:
            cfg, meta, stem = compose_payload(
                method=method,
                domain_id=domain_id,
                student_id=student_id,
                teacher_id=teacher_id,
                catalog=catalog,
                models=models,
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"# skip {student_id}/{domain_id}/{teacher_id}: {e}", file=sys.stderr)
            continue
        yaml_path, _meta_path = write_composed(cfg, meta, stem)
        rel = _rel_config(yaml_path)
        argv = [
            "python",
            "scripts/launch_halo.py",
            "--method",
            method,
            "--config",
            rel,
            "--dry-run",
        ]
        print(f"# {stem}")
        print(" ".join(shlex.quote(a) for a in argv))
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    list_p = sub.add_parser("list", help="list domains / students / teachers")
    list_p.add_argument(
        "what",
        choices=("domains", "students", "teachers"),
        help="what to list",
    )

    show_p = sub.add_parser("show", help="show one domain mix (JSON)")
    show_p.add_argument("kind", choices=("domain",))
    show_p.add_argument("name", help="domain id")

    compose_p = sub.add_parser("compose", help="write one generated Halo YAML")
    compose_p.add_argument("--method", required=True, choices=METHODS)
    compose_p.add_argument("--domain", required=True)
    compose_p.add_argument("--student", required=True)
    compose_p.add_argument("--teacher", default=None)

    matrix_p = sub.add_parser(
        "matrix",
        help="write halo_ready × student [× teacher] YAMLs and print dry-run argv",
    )
    matrix_p.add_argument("--method", required=True, choices=METHODS)

    args = p.parse_args(argv)
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "show":
        return cmd_show(args)
    if args.cmd == "compose":
        return cmd_compose(args)
    if args.cmd == "matrix":
        return cmd_matrix(args)
    print(f"unknown command: {args.cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
