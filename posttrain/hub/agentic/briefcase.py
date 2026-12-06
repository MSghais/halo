"""AA-Briefcase-Lite: task prompts, rubric checks and their LLM-judge grading.

The dataset's own prompts (eval_system, eval_submission, judge_system, judge_user) render
each task and grade the 55 binary rubric checks (accuracy A, critical insight C). The 8
pairwise checks feed AA's private Elo and are not scored: the result is a rubric pass rate.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

DATASET = "ArtificialAnalysis/AA-Briefcase-Lite"
REVISION = "4dec557b47d43867a1648c0974db1d8208c8b677"
STIRRUP_VERSION = "0.2.2"
MAX_TURNS = 500
SHELL_TIMEOUT_SEC = 1200  # AA's prompt: commands stop after 20 minutes
FINISH_TOOL = "finish"
ABANDON_TOOL = "abandon_task_finish"
HOME = "/home/user"
SUBMISSION_MARKER = "<<<SUBMISSION CONTENT MESSAGES>>>"
JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "rubric_judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"passed": {"type": "boolean"}, "reasoning": {"type": "string"}},
            "required": ["passed", "reasoning"],
            "additionalProperties": False,
        },
    },
}

_JUDGE_UTILS = Path(__file__).resolve().parent.parent / "tasks" / "aa_intelligence" / "utils.py"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_tasks(root: Path) -> list[dict]:
    return _jsonl(root / "tasks.jsonl")


def binary_checks(root: Path) -> list[dict]:
    return [c for c in _jsonl(root / "checks.jsonl") if c["scoring_type"] == "binary"]


def system_prompt(root: Path) -> str:
    return (root / "prompts" / "eval_system.txt").read_text().format(
        max_turns=MAX_TURNS, finish_tool_name=FINISH_TOOL, abandon_task_finish=ABANDON_TOOL
    )


def task_prompt(root: Path, task: dict) -> str:
    return (root / "prompts" / "eval_submission.txt").read_text().format(
        finish_tool_name=FINISH_TOOL,
        abandon_task_finish=ABANDON_TOOL,
        scenario_overview=(root / task["scenario_overview_path"]).read_text(),
        week_overview=(root / task["week_overview_path"]).read_text(),
        task=(root / task["task_md_path"]).read_text(),
        expected_output_filenames="\n".join(f"- {name}" for name in task["deliverable_filenames"]),
    )


def check_files(check: dict) -> list[str]:
    """The deliverable filenames a check reads (``taskdoer_output_file`` is comma-separated)."""
    return [name.strip() for name in check["taskdoer_output_file"].split(",") if name.strip()]


def judge_conversation(root: Path, task: dict, check: dict, blocks: list[dict]) -> list[dict]:
    """judge_system + judge_user with the submission's content blocks at the marker."""
    user = (root / "prompts" / "judge_user.txt").read_text().format(
        task_markdown=(root / task["task_md_path"]).read_text(),
        check_description=check["check_description"],
        score_1_criteria=check["score_1_criteria"],
        score_0_criteria=check["score_0_criteria"],
    )
    before, after = user.split(SUBMISSION_MARKER)
    content = [{"type": "text", "text": before}, *blocks, {"type": "text", "text": after}]
    return [
        {"role": "system", "content": (root / "prompts" / "judge_system.txt").read_text()},
        {"role": "user", "content": content},
    ]


def _judge_messages():
    spec = importlib.util.spec_from_file_location("aa_judge_utils", _JUDGE_UTILS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.judge_messages


def grade(root: Path, submissions: dict[str, dict[str, list[dict]]], task_ids: list[str]) -> dict:
    """Judge the binary checks of ``task_ids`` against each task's submitted files.

    ``submissions`` maps task id -> deliverable filename -> content blocks. A check whose
    files were all left unsubmitted fails without a judge call.
    """
    tasks = {t["task_id"]: t for t in load_tasks(root)}
    checks = [c for c in binary_checks(root) if c["task_id"] in task_ids]
    if not checks:
        raise ValueError(f"no binary rubric checks for tasks {task_ids}")
    judged, conversations, verdicts = [], [], {}
    for check in checks:
        files = submissions.get(check["task_id"], {})
        blocks = [b for name in check_files(check) for b in files.get(name, [])]
        if not blocks:
            verdicts[check["check_id"]] = {"passed": False, "reasoning": "deliverable not submitted"}
            continue
        judged.append(check)
        conversations.append(judge_conversation(root, tasks[check["task_id"]], check, blocks))
    if conversations:
        for check, reply in zip(judged, _judge_messages()(conversations, JUDGE_RESPONSE_FORMAT), strict=True):
            verdicts[check["check_id"]] = json.loads(reply)
    return score(checks, verdicts)


def score(checks: list[dict], verdicts: dict[str, dict]) -> dict:
    def rate(kind: str | None) -> float:
        rows = [c for c in checks if kind is None or c["check_type"] == kind]
        return sum(bool(verdicts[c["check_id"]]["passed"]) for c in rows) / len(rows)

    return {
        "metrics": {
            "rubric_pass_rate,judge": rate(None),
            "accuracy_pass_rate,judge": rate("A"),
            "critical_insight_pass_rate,judge": rate("C"),
        },
        "n": len(checks),
        "verdicts": verdicts,
    }
