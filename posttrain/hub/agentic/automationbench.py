"""AutomationBench 1.0.6 (zapier/AutomationBench) on its public 600 tasks.

Builds the `auto-bench` command with Artificial Analysis's 50-step cap and reads the export:
`pass_rate` (every scored assertion passed) and `avg_score` (mean partial credit). AA zeroes
a task that breaks a guardrail; the export does not mark which failed assertion was one.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_URL = "https://github.com/zapier/AutomationBench.git"
COMMIT = "4a8e1061254004d9dac807054eed33fad7d1ff14"  # 1.0.6 release + README update
MAX_STEPS = 50


def build_argv(
    *, served_model: str, base_url: str, export_json: Path, max_concurrent: int, num_examples: int = -1
) -> list[str]:
    """`auto-bench` over the six public domains; the key is read from OPENAI_API_KEY."""
    return [
        "uv", "run", "--frozen", "auto-bench",
        "--model", served_model,
        "--base-url", base_url,
        "--api-key-var", "OPENAI_API_KEY",
        "--max-steps", str(MAX_STEPS),
        "--domains", "all",
        "--max-concurrent", str(max_concurrent),
        "--num-examples", str(num_examples),
        "--export-json", str(export_json),
    ]


def score_export(path: Path) -> dict:
    doc = json.loads(path.read_text())
    summary = doc["summary"]
    return {
        "metrics": {
            "pass_rate,automationbench": summary["pass_rate"],
            "avg_score,automationbench": summary["avg_score"],
        },
        "n": doc["meta"]["total_tasks"],
        "n_errored": len(summary.get("aborted_tasks") or []),
    }
