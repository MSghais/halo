"""Write train.jsonl and sidecar.jsonl under datasets/out/synth/<domain>/."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from posttrain.layout import DATASETS_DIR

OUT_ROOT = DATASETS_DIR / "out" / "synth"


@dataclass
class RunWriter:
    domain: str
    out_dir: Path
    train_path: Path
    sidecar_path: Path
    kept: int = 0
    attempted: int = 0
    _train: Any = field(default=None, repr=False)
    _side: Any = field(default=None, repr=False)

    @classmethod
    def open(cls, domain: str, *, root: Path = OUT_ROOT) -> RunWriter:
        out_dir = root / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / "train.jsonl"
        sidecar_path = out_dir / "sidecar.jsonl"
        writer = cls(domain=domain, out_dir=out_dir, train_path=train_path, sidecar_path=sidecar_path)
        writer._train = train_path.open("w", encoding="utf-8")
        writer._side = sidecar_path.open("w", encoding="utf-8")
        return writer

    def write(self, *, train_row: dict[str, Any] | None, sidecar: dict[str, Any]) -> None:
        self.attempted += 1
        self._side.write(json.dumps(sidecar, ensure_ascii=False) + "\n")
        if train_row is not None and sidecar.get("kept"):
            self._train.write(json.dumps(train_row, ensure_ascii=False) + "\n")
            self.kept += 1

    def close(self) -> None:
        if self._train is not None:
            self._train.close()
            self._train = None
        if self._side is not None:
            self._side.close()
            self._side = None

    def __enter__(self) -> RunWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
