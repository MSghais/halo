"""Push a synth domain dataset to the Hugging Face Hub: its own repo, or one subset folder of a
family repo (``halo-synth-<family>/<subset>/``) whose card lists every subset. A held-out eval file
rides beside the train file as its own ``test`` config, never in ``default``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from huggingface_hub.utils import RepositoryNotFoundError

from posttrain.hub.cyber_suite import MANIFEST, check_training, evaluation_card
from posttrain.synth.config import PublishSettings, apply_cli_overrides, load_config
from posttrain.synth.domains.admin import validate_admin_release
from posttrain.synth.code import validate_code_release
from posttrain.synth.domains.insurance.release import validate_insurance_release
from posttrain.synth.export import EXPORT_NAMES, read_jsonl, write_exports, write_jsonl
from posttrain.synth.log import log
from posttrain.synth.merge import merge_train_and_sidecar, user_fingerprint, write_merged_domain
from posttrain.synth.meta import domain_spec
from posttrain.synth.release import validate_template_release
from posttrain.synth.writer import OUT_ROOT

# Licences that may keep the Hub card as apache-2.0 (or be listed alongside it).
_PERMISSIVE_LICENSES = frozenset(
    {
        "apache-2.0",
        "Apache-2.0",
        "us-gov-public-domain",
        "etalab-open-licence-2.0",
        "ogl-v3.0",
        "eu-reuse-cc-by-4.0",
    }
)
_SHARE_ALIKE = frozenset({"cc-by-sa-4.0", "cc-by-nc-sa-4.0", "CC-BY-SA-4.0"})

# Card ``license`` values the Hub accepts. Spellings that are only a change of case
# resolve by casefold; anything else needs an alias.
_HUB_LICENSE_IDS = frozenset(
    {
        "apache-2.0",
        "mit",
        "openrail",
        "bigscience-openrail-m",
        "creativeml-openrail-m",
        "bigscience-bloom-rail-1.0",
        "bigcode-openrail-m",
        "afl-3.0",
        "artistic-2.0",
        "bsl-1.0",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "c-uda",
        "cc",
        "cc0-1.0",
        "cc-by-2.0",
        "cc-by-2.5",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "cc-by-nc-2.0",
        "cc-by-nc-3.0",
        "cc-by-nc-4.0",
        "cc-by-nd-4.0",
        "cc-by-nc-nd-3.0",
        "cc-by-nc-nd-4.0",
        "cc-by-nc-sa-2.0",
        "cc-by-nc-sa-3.0",
        "cc-by-nc-sa-4.0",
        "cdla-sharing-1.0",
        "cdla-permissive-1.0",
        "cdla-permissive-2.0",
        "wtfpl",
        "ecl-2.0",
        "epl-1.0",
        "epl-2.0",
        "etalab-2.0",
        "eupl-1.1",
        "eupl-1.2",
        "agpl-3.0",
        "gfdl",
        "gpl",
        "gpl-2.0",
        "gpl-3.0",
        "lgpl",
        "lgpl-2.1",
        "lgpl-3.0",
        "isc",
        "h-research",
        "intel-research",
        "lppl-1.3c",
        "ms-pl",
        "apple-ascl",
        "apple-amlr",
        "mpl-2.0",
        "odc-by",
        "odbl",
        "openmdw-1.0",
        "openmdw-1.1",
        "openrail++",
        "osl-3.0",
        "postgresql",
        "ofl-1.1",
        "ncsa",
        "unlicense",
        "zlib",
        "pddl",
        "lgpl-lr",
        "deepfloyd-if-license",
        "fair-noncommercial-research-license",
        "llama2",
        "llama3",
        "llama3.1",
        "llama3.2",
        "llama3.3",
        "llama4",
        "grok2-community",
        "gemma",
        "unknown",
        "other",
    }
)
_HUB_LICENSE_ALIASES = {"odc-by-1.0": "odc-by"}

# Hub config_name → local filename under the domain out dir (train is special-cased).
EXPORT_HUB_FILES: tuple[tuple[str, str], ...] = tuple(
    (name, f"{name}.jsonl") for name in EXPORT_NAMES
)

HUB_TRAIN = "data/train.jsonl"
HUB_SIDECAR = "sidecar.jsonl"
SUBSET_META = "meta.json"
# Notices a licence requires to travel with copies of the data.
_LICENSE_NOTICES = {
    "mitre-attack-terms-of-use": (
        "MITRE ATT&CK content: (c) The MITRE Corporation. This work is reproduced and distributed "
        "with the permission of The MITRE Corporation (https://attack.mitre.org/resources/legal-and-branding/terms-of-use/)."
    ),
}


class HubApi(Protocol):
    def whoami(self) -> dict: ...

    def create_repo(self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool) -> Any: ...

    def upload_file(
        self,
        *,
        path_or_fileobj: str | Path,
        path_in_repo: str,
        repo_id: str,
        repo_type: str,
        commit_message: str,
    ) -> Any: ...


Downloader = Callable[[str, str], Path | None]


@dataclass(frozen=True)
class HubLayout:
    """Where one synth domain lives on the Hub. ``subset`` None: the repo is the domain's own;
    otherwise the domain's files sit under ``<subset>/`` of a shared family repo."""

    repo_id: str
    subset: str | None = None

    @property
    def train(self) -> str:
        return f"{self.subset}/train.jsonl" if self.subset else HUB_TRAIN

    @property
    def sidecar(self) -> str:
        return f"{self.subset}/{HUB_SIDECAR}" if self.subset else HUB_SIDECAR

    @property
    def meta(self) -> str:
        if not self.subset:
            raise ValueError("only a family subset carries a meta.json")
        return f"{self.subset}/{SUBSET_META}"

    @property
    def eval(self) -> str:
        return self.export("eval.jsonl")

    def export(self, filename: str) -> str:
        return f"{self.subset}/{filename}" if self.subset else f"data/{filename}"


def resolve_hub_layout(domain: str, *, repo: str, api: HubApi) -> HubLayout:
    """The domain's repo and subset. A taxonomy ``hub_family`` + ``hub_subset`` pair puts it in
    ``<owner>/halo-synth-<family>``; ``repo`` (publish.repo) overrides the repo id only."""
    spec = domain_spec(domain)
    family, subset = spec.get("hub_family"), spec.get("hub_subset")
    if bool(family) != bool(subset):
        raise ValueError(f"domain {domain!r} must set both hub_family and hub_subset, or neither")
    if repo:
        return HubLayout(repo, subset or None)
    owner = api.whoami()["name"]
    return HubLayout(f"{owner}/halo-synth-{family or domain}", subset or None)


def repo_exists(api: Any, repo_id: str) -> bool:
    """True when the dataset repo is already on the Hub."""
    exists = getattr(api, "repo_exists", None)
    if callable(exists):
        try:
            return bool(exists(repo_id, repo_type="dataset"))
        except TypeError:
            return bool(exists(repo_id))
    info = getattr(api, "dataset_info", None)
    if callable(info):
        try:
            info(repo_id)
            return True
        except RepositoryNotFoundError:
            return False
    return False


def default_hub_downloader(token: str | None) -> Downloader:
    """Download one path from a dataset repo; return None when the file is missing."""

    def _download(repo_id: str, path_in_repo: str) -> Path | None:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
        from huggingface_hub.utils import EntryNotFoundError  # noqa: PLC0415

        try:
            return Path(
                hf_hub_download(
                    repo_id,
                    path_in_repo,
                    repo_type="dataset",
                    token=token,
                )
            )
        except EntryNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001
            # Older hub / 404 variants
            msg = str(exc).lower()
            if "404" in msg or "not found" in msg or "entrynotfound" in msg:
                return None
            raise

    return _download


def pull_hub_jsonl(
    repo_id: str,
    path_in_repo: str,
    *,
    download: Downloader,
) -> list[dict[str, Any]]:
    path = download(repo_id, path_in_repo)
    if path is None:
        return []
    return read_jsonl(path)


def append_local_with_hub(
    *,
    out_dir: Path,
    train_path: Path,
    sidecar_path: Path,
    layout: HubLayout,
    download: Downloader,
    template_domain: str | None = None,
) -> dict[str, Any]:
    """Pull Hub train/sidecar if present, merge with local run, rewrite local files, rebuild exports."""
    repo_id = layout.repo_id
    hub_train = pull_hub_jsonl(repo_id, layout.train, download=download)
    hub_side = pull_hub_jsonl(repo_id, layout.sidecar, download=download)
    local_train = read_jsonl(train_path)
    local_side = read_jsonl(sidecar_path)
    if not hub_train and not hub_side:
        log(f"hub {repo_id}: no train/sidecar yet — publishing local run only")
        return {
            "merged": False,
            "hub_train": 0,
            "hub_sidecar": 0,
            "train_total": len(local_train),
            "sidecar_total": len(local_side),
        }
    merged = merge_train_and_sidecar(
        existing_train=hub_train,
        existing_sidecar=hub_side,
        new_train=local_train,
        new_sidecar=local_side,
    )
    if template_domain is None and any(row.get("mode") == "template" for row in merged["sidecar"]):
        raise ValueError("existing template rows require template release validation; use --mode template")
    if template_domain is not None:
        merged["sidecar"] = validate_template_release(template_domain, merged["train"], merged["sidecar"])
    write_merged_domain(out_dir, train=merged["train"], sidecar=merged["sidecar"])
    export_summary = write_exports(
        out_dir,
        sidecar_path=out_dir / "sidecar.jsonl",
        train_path=out_dir / "train.jsonl",
    )
    log(
        f"hub {repo_id}: merged train "
        f"{merged['train_stats']['kept_existing']}+{merged['train_stats']['appended']} "
        f"(skipped {merged['train_stats']['skipped_dupes']} dupes); "
        f"sidecar {merged['sidecar_stats']['kept_existing']}+{merged['sidecar_stats']['appended']}"
    )
    return {
        "merged": True,
        "hub_train": len(hub_train),
        "hub_sidecar": len(hub_side),
        "train_total": len(merged["train"]),
        "sidecar_total": len(merged["sidecar"]),
        "train_stats": merged["train_stats"],
        "sidecar_stats": merged["sidecar_stats"],
        "exports": export_summary.get("exports") or {},
    }


def merge_eval_rows(
    existing: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]], train: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Published eval rows plus the new ones whose id and prompt are not there yet. Raises when a row
    lacks ``train_policy: never`` or its prompt is a training prompt."""
    merged = [dict(row) for row in existing]
    ids, prints = {str(row["id"]) for row in merged}, {user_fingerprint(row) for row in merged}
    skipped = 0
    for row in new:
        if str(row["id"]) in ids or user_fingerprint(row) in prints:
            skipped += 1
            continue
        merged.append(dict(row))
        ids.add(str(row["id"]))
        prints.add(user_fingerprint(row))
    if any(row.get("train_policy") != "never" for row in merged):
        raise ValueError("every eval row must carry train_policy: never; score it with `splits score`")
    leaked = prints & {user_fingerprint(row) for row in train}
    if leaked:
        raise ValueError(f"{len(leaked)} eval prompts are also training prompts; isolate them with `splits publish-domains`")
    return merged, {"kept_existing": len(existing), "appended": len(merged) - len(existing), "skipped_dupes": skipped}


def list_export_configs(out_dir: Path, layout: HubLayout | None = None) -> list[dict[str, Any]]:
    """Non-empty method exports as Hub dataset configs (skip empties to protect the viewer)."""
    layout = layout or HubLayout("")
    configs: list[dict[str, Any]] = []
    for name, filename in EXPORT_HUB_FILES:
        path = out_dir / filename
        n = count_jsonl_rows(path)
        if n < 1:
            continue
        configs.append(
            {
                "name": name,
                "filename": filename,
                "path": path,
                "rows": n,
                "bytes": path.stat().st_size,
                "hub_path": layout.export(filename),
            }
        )
    return configs


def list_hub_configs(
    out_dir: Path, *, include_sidecar: bool = True, layout: HubLayout | None = None
) -> list[dict[str, Any]]:
    """Viewer configs: method exports plus optional sidecar (full attempt history)."""
    layout = layout or HubLayout("")
    configs = list_export_configs(out_dir, layout)
    if not include_sidecar:
        return configs
    path = out_dir / "sidecar.jsonl"
    n = count_jsonl_rows(path)
    if n < 1:
        return configs
    configs.append(
        {
            "name": "sidecar",
            "filename": "sidecar.jsonl",
            "path": path,
            "rows": n,
            "bytes": path.stat().st_size,
            "hub_path": layout.sidecar,
            "upload": False,  # uploaded via the dedicated sidecar path in publish_domain
        }
    )
    return configs


def _yaml_configs_block(export_configs: Sequence[Mapping[str, Any]], *, eval_rows: int = 0) -> str:
    lines = [
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: data/train.jsonl",
    ]
    for cfg in export_configs:
        lines.extend(
            [
                f"- config_name: {cfg['name']}",
                "  data_files:",
                "  - split: train",
                f"    path: {cfg['hub_path']}",
            ]
        )
    if eval_rows:
        lines.extend(["- config_name: eval", "  data_files:", "  - split: test", f"    path: {HubLayout('').eval}"])
    return "\n".join(lines) + "\n"


def _files_section(export_configs: Sequence[Mapping[str, Any]], *, eval_rows: int = 0) -> str:
    lines = [
        "## Files\n",
        "- `data/train.jsonl` — SFT kept rows only (`id`, `messages`). Config `default`, split `train`.",
    ]
    if eval_rows:
        lines.append(
            f"- `{HubLayout('').eval}` — held-out prompts with a program-checkable `gold` ({eval_rows} rows). "
            "Config `eval`, split `test`. **Never train on these rows** (`train_policy: never`)."
        )
    blurb = {
        "dpo": "offline preference (ODP) pairs for DPO/SMPO",
        "grpo_offline": "offline GRPO groups (`completions` + `rewards`)",
        "prompts": "online RL prompts (`prompt` + gold `answer`)",
        "traces": "structured tool/agent traces",
        "enriched": (
            "kept SFT rows plus flat analysis columns "
            "(`gold`, `difficulty_seed`, `difficulty_student`, `topic`, `tags`, judge, …)"
        ),
        "sidecar": (
            "every attempt (kept and rejected), with teacher texts, checks, meta, "
            "and source provenance"
        ),
    }
    for cfg in export_configs:
        name = str(cfg["name"])
        hub = str(cfg["hub_path"])
        lines.append(
            f"- `{hub}` — {blurb.get(name, name)} "
            f"({cfg['rows']} rows). Config `{name}`."
        )
    return "\n".join(lines) + "\n"


def collect_source_licenses(sidecar_path: Path) -> list[str]:
    """Distinct ``source.license`` values from kept sidecar rows, sorted."""
    if not sidecar_path.is_file():
        return []
    found: set[str] = set()
    for row in read_jsonl(sidecar_path):
        if not row.get("kept"):
            continue
        source = row.get("source") if isinstance(row.get("source"), dict) else {}
        license_label = source.get("license")
        if license_label:
            found.add(str(license_label))
    return sorted(found)


def _hub_license_id(label: str) -> str | None:
    """Hub card id for one source label, or None when the Hub has no such id."""
    key = label.strip().casefold()
    aliased = _HUB_LICENSE_ALIASES.get(key, key)
    if aliased in _HUB_LICENSE_IDS:
        return aliased
    return None


def resolve_card_license(
    licenses: Sequence[str],
    *,
    allow_share_alike: bool = False,
) -> str:
    """Hub card licence id. Raises when share-alike appears without permission.

    A recognised label is returned as its Hub id (``MIT`` → ``mit``). Mixed or
    unrecognised labels return ``other``, which the publisher pairs with a LICENSE file.
    """
    labels = [str(x) for x in licenses if x]
    share = [x for x in labels if x in _SHARE_ALIKE or "by-sa" in x.casefold() or "by-nc-sa" in x.casefold()]
    if share and not allow_share_alike:
        raise ValueError(
            "sidecar holds share-alike licence "
            f"{sorted(set(share))}; set publish.allow_share_alike: true to publish, "
            "or drop those rows"
        )
    if not labels:
        return "apache-2.0"
    if all(x in _PERMISSIVE_LICENSES for x in labels) and not share:
        return "apache-2.0"
    hub_ids = {_hub_license_id(label) for label in labels}
    if None not in hub_ids and len(hub_ids) == 1:
        return next(iter(hub_ids))
    return "other"


def resolve_license_name(licenses: Sequence[str], card_license: str) -> str | None:
    """``license_name`` for a card whose licence is ``other``; None otherwise."""
    if card_license != "other":
        return None
    labels = sorted({str(x).strip() for x in licenses if str(x).strip()})
    if len(labels) == 1:
        return " ".join(labels[0].split())[:120]
    return "mixed"


def build_license_notice(licenses: Sequence[str]) -> str:
    """LICENSE body for a card that uses ``license: other``."""
    labels = sorted({str(x).strip() for x in licenses if str(x).strip()})
    lines = [
        "The rows in this dataset do not share one Hugging Face licence identifier.",
        "Each kept row records its source licence at source.license in sidecar.jsonl.",
        "",
    ]
    if labels:
        lines.append("Source licences:")
        lines.extend(f"- {label}" for label in labels)
    else:
        lines.append("No source licence was recorded.")
    notices = [_LICENSE_NOTICES[label] for label in labels if label in _LICENSE_NOTICES]
    if notices:
        lines.extend(["", "Required notices:", *(f"- {notice}" for notice in notices)])
    lines.append("")
    return "\n".join(lines)


def _license_name_line(license_name: str | None) -> str:
    if not license_name:
        return ""
    escaped = " ".join(license_name.split()).replace("\\", "\\\\").replace('"', '\\"')
    return f'license_name: "{escaped}"\n'


def dataset_card(
    *,
    domain: str,
    mode: str,
    teachers: Sequence[str],
    source_note: str,
    n_kept: int,
    train_bytes: int = 0,
    export_configs: Sequence[Mapping[str, Any]] | None = None,
    licenses: Sequence[str] | None = None,
    card_license: str | None = None,
    license_name: str | None = None,
    eval_rows: int = 0,
) -> str:
    teacher_list = ", ".join(f"`{t}`" for t in teachers) if teachers else "(none)"
    lang_block = "- en\n- fr\n" if domain in {"insurance", "banking", "health_docs", "admin", "utilities", "fr_regulated"} else "- en\n"
    pretty = f"Halo Synth {domain.replace('_', ' ').title()}"
    exports = list(export_configs or ())
    configs_yaml = _yaml_configs_block(exports, eval_rows=eval_rows)
    license_line = card_license or "apache-2.0"
    license_name_line = _license_name_line(license_name)
    present = list(licenses or [])
    license_note = (
        f"| Source licences | {', '.join(f'`{x}`' for x in present)} |\n"
        if present
        else ""
    )
    return (
        "---\n"
        f"pretty_name: {pretty}\n"
        f"license: {license_line}\n"
        f"{license_name_line}"
        "task_categories:\n"
        "- text-generation\n"
        "language:\n"
        f"{lang_block}"
        "tags:\n"
        "- halo-competition\n"
        "- synthetic\n"
        "- sft\n"
        f"- {domain}\n"
        "size_categories:\n"
        f"- {size_category(n_kept)}\n"
        f"{configs_yaml}"
        "dataset_info:\n"
        "  features:\n"
        "  - name: id\n"
        "    dtype: string\n"
        "  - name: messages\n"
        "    list:\n"
        "    - name: content\n"
        "      dtype: string\n"
        "    - name: role\n"
        "      dtype: string\n"
        "  splits:\n"
        "  - name: train\n"
        f"    num_bytes: {max(0, int(train_bytes))}\n"
        f"    num_examples: {n_kept}\n"
        "---\n\n"
        f"# {pretty}\n\n"
        "Synthetic data for the "
        "[White Circle Halo Competition](https://whitecircle.com/halo/competition).\n\n"
        "The default config is slim SFT chat (`messages`) for Halo SFT loaders. "
        "Assistant text keeps teacher reasoning inside `content` "
        "(no separate `reasoning_content` field).\n\n"
        "- **`enriched`**: same kept rows plus flat columns for curriculum / filtering "
        "(`gold`, `difficulty_seed` heuristic prior, `difficulty_student` / `student_pass_rate` "
        "from pass@k after `synth filter`, `topic`, `tags`, judge, teacher, source).\n"
        "- **`sidecar`**: every attempt (kept and rejected) with full provenance.\n\n"
        "Publishing **appends** by default: if this repo already exists, new runs pull Hub rows, "
        "dedupe by user/question text, and republish the union. Pass `--replace` to overwrite.\n\n"
        "## Generation\n\n"
        f"| Field | Value |\n"
        f"| --- | --- |\n"
        f"| Domain | `{domain}` |\n"
        f"| Mode | `{mode}` |\n"
        f"| Kept SFT rows | {n_kept} |\n"
        f"| Teachers | {teacher_list} |\n"
        f"| Sources | {source_note} |\n"
        f"{license_note}\n"
        f"{_files_section(exports, eval_rows=eval_rows)}\n"
        "## Load\n\n"
        "```python\n"
        "from datasets import load_dataset\n\n"
        f'ds = load_dataset("<org>/halo-synth-{domain}", split="train")  # SFT\n'
        f'# rich = load_dataset("<org>/halo-synth-{domain}", name="enriched", split="train")\n'
        f'# side = load_dataset("<org>/halo-synth-{domain}", name="sidecar", split="train")\n'
        "print(ds[0][\"messages\"])\n"
        "```\n\n"
        "Replace `<org>` with your Hub namespace. "
        "Repos are **private by default**; use `--public` only when you intend to open them.\n"
    )


def size_category(n: int) -> str:
    if n < 1_000:
        return "n<1K"
    if n < 10_000:
        return "1K<n<10K"
    if n < 100_000:
        return "10K<n<100K"
    return "100K<n<1M"


def count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def family_card(
    *,
    family: str,
    subsets: Sequence[Mapping[str, Any]],
    card_license: str,
    license_name: str | None = None,
    evaluation: dict | None = None,
) -> str:
    """Card for a family repo: config ``default`` joins every subset's SFT rows, ``<subset>`` is one
    subset's SFT rows and ``<subset>_<export>`` each of its exports."""
    ordered = sorted(subsets, key=lambda m: str(m["subset"]))
    # An explicit list, not a glob: a file left at the repo root must not join the default config.
    lines = ["configs:", "- config_name: default", "  data_files:", "  - split: train", "    path:"]
    lines += [f"    - {m['subset']}/train.jsonl" for m in ordered]
    for meta in ordered:
        name = str(meta["subset"])
        entries = [(name, f"{name}/train.jsonl")]
        entries += [(f"{name}_{c['name']}", str(c["hub_path"])) for c in meta.get("configs") or []]
        for config_name, path in entries:
            lines += [f"- config_name: {config_name}", "  data_files:", "  - split: train", f"    path: {path}"]
        if meta.get("eval_rows"):
            lines += [f"- config_name: {name}_eval", "  data_files:", "  - split: test", f"    path: {name}/eval.jsonl"]
    eval_lines, notes = evaluation_card(evaluation) if evaluation is not None else ([], "")
    lines.extend(eval_lines)
    total = sum(int(m.get("rows") or 0) for m in ordered)
    licenses = sorted({x for m in ordered for x in m.get("licenses") or []})
    pretty = f"Halo Synth {family.replace('_', ' ').title()}"
    license_name_line = _license_name_line(license_name)
    table: list[str] = []
    for meta in ordered:
        name = str(meta["subset"])
        configs = [name, *(f"{name}_{c['name']}" for c in meta.get("configs") or [])]
        configs += [f"{name}_eval"] if meta.get("eval_rows") else []
        table.append(
            f"| `{name}` | `{meta['domain']}` | {meta.get('rows', 0)} | {meta.get('eval_rows', 0)} | "
            + ", ".join(f"`{c}`" for c in configs)
            + f" | {meta.get('source_note') or ''} | "
            + ", ".join(f"`{x}`" for x in meta.get("licenses") or [])
            + " |"
        )
    teachers = sorted({t for m in ordered for t in m.get("teachers") or []})
    return (
        "---\n"
        f"pretty_name: {pretty}\n"
        f"license: {card_license}\n"
        f"{license_name_line}"
        "task_categories:\n- text-generation\n"
        "language:\n- en\n"
        f"tags:\n- halo-competition\n- synthetic\n- sft\n- {family}\n"
        f"size_categories:\n- {size_category(total)}\n"
        + "\n".join(lines) + "\n"
        "---\n\n"
        f"# {pretty}\n\n"
        "Synthetic data for the "
        "[White Circle Halo Competition](https://whitecircle.com/halo/competition), one subset per source. "
        "Config `default` joins every subset's SFT rows (`id`, `messages`); `<subset>` is one subset's SFT rows "
        "and `<subset>_<export>` its other formats (`prompts` for online RL, `grpo_offline`, `enriched`, `sidecar`). "
        "Each row's `topic`, `task_type`, `difficulty` and `answer_type` are in `enriched` and `sidecar`.\n\n"
        "`<subset>_eval` (split `test`) holds held-out prompts with a program-checkable `gold`: **never train on "
        "them** (`train_policy: never`); no eval prompt shares a source or a near-duplicate prompt with a training row.\n\n"
        "Each subset publishes on its own and **appends**: a run pulls that subset's rows, dedupes and republishes it.\n\n"
        "## Subsets\n\n"
        "| Subset | Domain | Kept SFT rows | Eval rows | Configs | Sources | Licences |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        + "\n".join(table) + "\n\n"
        f"Teachers: {', '.join(f'`{t}`' for t in teachers) or '(none)'}. "
        f"Source licences: {', '.join(f'`{x}`' for x in licenses) or '(none)'}; each row records its own at `source.license`.\n\n"
        + notes
        + "## Load\n\n"
        "```python\n"
        "from datasets import load_dataset\n\n"
        f'ds = load_dataset("<org>/halo-synth-{family}", split="train")  # every subset, SFT\n'
        f'# one = load_dataset("<org>/halo-synth-{family}", "{ordered[0]["subset"] if ordered else "<subset>"}", split="train")\n'
        "```\n"
    )


def _gather_subset_metas(api: Any, layout: HubLayout, own: Mapping[str, Any], download: Downloader) -> list[dict[str, Any]]:
    """``own`` plus every other subset's meta.json already in the family repo."""
    metas = [dict(own)]
    try:
        files = api.list_repo_files(layout.repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        files = []
    for path in files:
        parts = path.split("/")
        if len(parts) == 2 and parts[1] == SUBSET_META and parts[0] != layout.subset:
            local = download(layout.repo_id, path)
            if local is not None:
                metas.append(json.loads(Path(local).read_text(encoding="utf-8")))
    return metas


def _upload(api: Any, layout: HubLayout, local: Path, path_in_repo: str, message: str) -> None:
    api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=path_in_repo,
        repo_id=layout.repo_id,
        repo_type="dataset",
        commit_message=message,
    )


def publish_domain(
    *,
    domain: str,
    mode: str,
    train_path: Path,
    sidecar_path: Path,
    settings: PublishSettings,
    teachers: Sequence[str],
    source_note: str,
    n_kept: int,
    token: str | None = None,
    api: HubApi | None = None,
    env: Mapping[str, str] | None = None,
    download: Downloader | None = None,
    eval_path: Path | None = None,
) -> dict[str, Any]:
    """Upload train, non-empty method exports, sidecar, an optional eval file (appended like train
    and refused if a prompt is also a training prompt), and a multi-config dataset card.

    When ``settings.append`` is true and the domain already has rows on the Hub, pulls its train
    and sidecar, dedupe-appends the local run, rebuilds exports, then uploads the union. A family
    subset writes only under its own folder plus ``meta.json``, then rewrites the shared card
    from every subset's meta.

    Skips the Hub push when there are no kept rows after merge: an empty train file breaks the
    Dataset Viewer. Empty method exports are skipped the same way.
    """
    if not settings.enabled:
        return {"status": "skipped", "reason": "publish.enabled is false"}
    expected_mode = domain_spec(domain).get("mode")
    if domain in {"insurance", "general_worker", "math", "cyber_controls"} and mode != expected_mode:
        raise ValueError(f"{domain} requires --mode {expected_mode}")
    if mode != "template" and any(row.get("mode") == "template" for row in read_jsonl(sidecar_path)):
        raise ValueError("template sidecar rows require --mode template")
    env = env if env is not None else os.environ
    key = token or env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
    if not key:
        raise RuntimeError(
            "publish is enabled but HF_TOKEN is unset; "
            "files are on disk — set HF_TOKEN or pass --no-publish"
        )
    if api is None:
        from huggingface_hub import HfApi  # noqa: PLC0415 — optional until publish

        api = HfApi(token=key)
    layout = resolve_hub_layout(domain, repo=settings.repo, api=api)
    repo_id = layout.repo_id
    out_dir = train_path.parent
    dl = download or default_hub_downloader(key)
    merge_info: dict[str, Any] = {"merged": False, "append": settings.append}
    if settings.append and repo_exists(api, repo_id):
        merge_info = append_local_with_hub(
            out_dir=out_dir,
            train_path=train_path,
            sidecar_path=sidecar_path,
            layout=layout,
            download=dl,
            template_domain=domain if mode == "template" else None,
        )
        merge_info["append"] = True
    elif settings.append:
        log(f"hub {repo_id}: does not exist yet — creating on first publish")
        merge_info = {"merged": False, "append": True, "created": True}

    rows = count_jsonl_rows(train_path)
    eval_rows, eval_stats = 0, None
    if eval_path is not None:
        published = settings.append and repo_exists(api, repo_id)
        hub_eval = pull_hub_jsonl(repo_id, layout.eval, download=dl) if published else []
        merged_eval, eval_stats = merge_eval_rows(hub_eval, read_jsonl(eval_path), read_jsonl(train_path))
        eval_rows = write_jsonl(eval_path, merged_eval)
    if rows < 1:
        return {
            "status": "skipped",
            "reason": "no kept rows — refusing to upload an empty train split (breaks the Hub viewer)",
            "merge": merge_info,
        }
    source_licenses = collect_source_licenses(sidecar_path)
    resolve_card_license(source_licenses, allow_share_alike=settings.allow_share_alike)
    cyber = domain_spec(domain).get("hub_family") == "cyber"
    if cyber:
        check_training(read_jsonl(train_path))
    if domain == "insurance":
        validate_insurance_release(read_jsonl(train_path), read_jsonl(sidecar_path))
    elif domain == "general_worker":
        validate_admin_release(read_jsonl(train_path), read_jsonl(sidecar_path))
    if mode == "code":
        validate_code_release(read_jsonl(train_path), read_jsonl(sidecar_path))
    if mode == "template" and not merge_info.get("merged"):
        checked = validate_template_release(domain, read_jsonl(train_path), read_jsonl(sidecar_path))
        write_jsonl(sidecar_path, checked)
    api.create_repo(repo_id, repo_type="dataset", private=settings.private, exist_ok=True)
    _ensure_visibility(api, repo_id, private=settings.private)
    # Rebuild enriched (+ other exports) so Hub always sees join of current train/sidecar.
    write_exports(out_dir, sidecar_path=sidecar_path, train_path=train_path)
    hub_configs = list_hub_configs(out_dir, include_sidecar=bool(settings.sidecar), layout=layout)

    if layout.subset:
        # Data before the card, so the card never names a file the repo lacks.
        _upload(api, layout, train_path, layout.train, f"halo-synth {domain} train ({rows} rows)")
        uploaded_exports = _upload_exports(api, layout, domain, hub_configs, settings, sidecar_path)
        if eval_rows:
            _upload(api, layout, eval_path, layout.eval, f"halo-synth {domain} eval ({eval_rows} rows)")
        own = {
            "subset": layout.subset,
            "domain": domain,
            "mode": mode,
            "rows": rows,
            "eval_rows": eval_rows,
            "teachers": sorted(teachers),
            "source_note": source_note,
            "licenses": source_licenses,
            "configs": [{"name": c["name"], "hub_path": c["hub_path"], "rows": c["rows"]} for c in hub_configs],
        }
        meta_path = out_dir / SUBSET_META
        meta_path.write_text(json.dumps(own, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _upload(api, layout, meta_path, layout.meta, f"halo-synth {domain} meta")
        metas = _gather_subset_metas(api, layout, own, dl)
        all_licenses = sorted({x for m in metas for x in m.get("licenses") or []})
        card_license = resolve_card_license(all_licenses, allow_share_alike=settings.allow_share_alike)
        family = repo_id.split("/")[-1].removeprefix("halo-synth-")
        evaluation = None
        if cyber and MANIFEST in api.list_repo_files(repo_id, repo_type="dataset"):
            local = dl(repo_id, MANIFEST)
            if local is None:
                raise RuntimeError("Cannot preserve the cyber evaluation manifest")
            evaluation = json.loads(Path(local).read_text(encoding="utf-8"))
        card = family_card(
            evaluation=evaluation,
            family=family,
            subsets=metas,
            card_license=card_license,
            license_name=resolve_license_name(all_licenses, card_license),
        )
        _publish_card(api, layout, out_dir, card, card_license, all_licenses, domain)
    else:
        card_license = resolve_card_license(source_licenses, allow_share_alike=settings.allow_share_alike)
        card = dataset_card(
            domain=domain,
            mode=mode,
            teachers=teachers,
            source_note=source_note,
            n_kept=rows,
            train_bytes=train_path.stat().st_size if train_path.is_file() else 0,
            export_configs=hub_configs,
            licenses=source_licenses,
            card_license=card_license,
            license_name=resolve_license_name(source_licenses, card_license),
            eval_rows=eval_rows,
        )
        if eval_rows:
            _upload(api, layout, eval_path, layout.eval, f"halo-synth {domain} eval ({eval_rows} rows)")
        _publish_card(api, layout, out_dir, card, card_license, source_licenses, domain)
        _upload(api, layout, train_path, layout.train, f"halo-synth {domain} train ({rows} rows)")
        uploaded_exports = _upload_exports(api, layout, domain, hub_configs, settings, sidecar_path)
    return {
        "status": "pushed",
        "repo_id": repo_id,
        "subset": layout.subset,
        "private": str(settings.private).lower(),
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "exports": uploaded_exports,
        "n_kept": rows,
        "eval_rows": eval_rows,
        "eval_merge": eval_stats,
        "merge": merge_info,
    }


def _publish_card(
    api: Any, layout: HubLayout, out_dir: Path, card: str, card_license: str, licenses: Sequence[str], domain: str
) -> None:
    readme = out_dir / "README.md"
    readme.write_text(card, encoding="utf-8")
    if card_license == "other":
        # The Hub accepts license: other only when LICENSE is already in the repo.
        notice = out_dir / "LICENSE"
        notice.write_text(build_license_notice(licenses), encoding="utf-8")
        _upload(api, layout, notice, "LICENSE", f"halo-synth {domain} license")
    _upload(api, layout, readme, "README.md", f"halo-synth {domain} card")


def _upload_exports(
    api: Any,
    layout: HubLayout,
    domain: str,
    hub_configs: Sequence[Mapping[str, Any]],
    settings: PublishSettings,
    sidecar_path: Path,
) -> list[str]:
    uploaded: list[str] = []
    for cfg in hub_configs:
        if cfg.get("upload") is False:
            continue
        _upload(api, layout, Path(cfg["path"]), str(cfg["hub_path"]), f"halo-synth {domain} {cfg['name']} ({cfg['rows']} rows)")
        uploaded.append(str(cfg["name"]))
    if settings.sidecar and sidecar_path.is_file() and count_jsonl_rows(sidecar_path) > 0:
        _upload(api, layout, sidecar_path, layout.sidecar, f"halo-synth {domain} sidecar")
        if "sidecar" not in uploaded:
            uploaded.append("sidecar")
    return uploaded


def _ensure_visibility(api: Any, repo_id: str, *, private: bool) -> None:
    """``create_repo(exist_ok=True)`` does not flip an existing repo; set visibility explicitly."""
    update = getattr(api, "update_repo_settings", None) or getattr(api, "update_repo_visibility", None)
    if update is None:
        return
    try:
        update(repo_id, private=private, repo_type="dataset")
    except TypeError:
        # Older huggingface_hub: update_repo_visibility(repo_id, private, repo_type=...)
        update(repo_id, private, repo_type="dataset")


def main(argv: list[str] | None = None) -> int:
    """Publish reviewed local files without generating a different set of examples."""
    parser = argparse.ArgumentParser(description="Validate and publish an existing synthetic dataset.")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--mode", choices=("template", "grounded", "code", "tool_trace"), default="template")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--replace", action="store_true", help="publish the reviewed replacement instead of appending")
    parser.add_argument("--public", action="store_true", help="make the dataset public")
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()
    cfg = apply_cli_overrides(cfg, replace=args.replace, public=args.public)
    out_dir = args.out_root / args.domain
    train_path, sidecar_path = out_dir / "train.jsonl", out_dir / "sidecar.jsonl"
    if not train_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError("reviewed train.jsonl and sidecar.jsonl must both exist under out-root/domain")
    sidecar = read_jsonl(sidecar_path)
    teachers = sorted({
        str(teacher["name"]) for row in sidecar for teacher in (row.get("teachers") or {}).values()
        if isinstance(teacher, Mapping) and teacher.get("name")
    })
    sources = sorted({str((row.get("source") or {}).get("hub") or "") for row in sidecar} - {""})
    result = publish_domain(
        domain=args.domain, mode=args.mode, train_path=train_path, sidecar_path=sidecar_path,
        settings=cfg.publish, teachers=teachers, source_note=", ".join(sources),
        n_kept=count_jsonl_rows(train_path),
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
