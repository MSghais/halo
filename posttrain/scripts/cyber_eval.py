"""Audit local and Hub training rows before adding a frozen cyber evaluation."""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from posttrain.hub.cyber_suite import MANIFEST, check_training, suite_files
from posttrain.synth.publish import family_card, resolve_card_license, resolve_license_name

OUT = Path(__file__).resolve().parents[1] / "datasets/out"


def audit(paths):
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            print(path.name, check_training(json.loads(line) for line in handle if line.strip()), flush=True)


def publish(repo, files, apply):
    api = HfApi()
    info = api.dataset_info(repo)
    if info.private is not True:
        raise ValueError("Expected a private dataset")
    paths = {f.rfilename for f in info.siblings}

    def download(name, revision=info.sha):
        return Path(hf_hub_download(repo, name, revision=revision, repo_type="dataset"))

    metas = [json.loads(download(p).read_bytes()) for p in sorted(paths) if p.endswith("/meta.json") and p.count("/") == 1]
    if not metas or any(f"{m['subset']}/train.jsonl" not in paths for m in metas):
        raise ValueError("Incomplete cyber training subsets")
    audit(download(p) for p in sorted(paths) if p.endswith("/train.jsonl"))
    licenses = sorted({x for m in metas for x in m.get("licenses") or []})
    license_id = resolve_card_license(licenses, allow_share_alike=True)

    def card(evaluation=None):
        return family_card(family="cyber", subsets=metas, card_license=license_id,
                           license_name=resolve_license_name(licenses, license_id), evaluation=evaluation).encode()

    old = download("README.md").read_bytes()
    new = card(json.loads(files[MANIFEST]))
    existing = {p for p in paths if p.startswith("cyber_eval/")}
    if existing:
        if existing != set(files) or any(download(p).read_bytes() != files[p] for p in existing):
            raise ValueError("Existing evaluation differs. Freeze a new version separately.")
        if old == new:
            print("Already verified", info.sha)
            return
    if old != card():
        raise ValueError("Unexpected card changes. Review before publishing.")
    payload = {**files, "README.md": new}
    print(repo, info.sha, len(payload), "files", flush=True)
    if apply:
        result = api.create_commit(repo_id=repo, repo_type="dataset", parent_commit=info.sha,
                                   operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=b)
                                               for p, b in payload.items()],
                                   commit_message="Add isolated cyber evaluation questions and workflow splits")
        for path, data in payload.items():
            if download(path, result.oid).read_bytes() != data:
                raise RuntimeError(f"Upload verification failed for {path}")
        print("Verified", result.oid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="Also audit the specified private cyber dataset")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--train", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.publish and not args.repo:
        parser.error("--publish requires --repo")
    files = suite_files()
    audit(sorted(set(OUT.glob("cyber*.messages.jsonl")) | set(args.train)))
    for path, data in files.items():
        dest = OUT / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    print(json.loads(files[MANIFEST])["rows"])
    if args.repo:
        publish(args.repo, files, args.publish)


if __name__ == "__main__":
    main()
