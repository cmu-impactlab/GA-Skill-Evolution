"""Checkpoint and results logging for a GA run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_state(output_path: Path, state: dict[str, Any]) -> None:
    (output_path / "state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )


def load_state(output_path: Path) -> dict[str, Any]:
    return json.loads((output_path / "state.json").read_text(encoding="utf-8"))


def load_results_log(output_path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    results: dict[tuple[int, int], dict[str, Any]] = {}
    path = output_path / "results.jsonl"
    if not path.exists():
        return results
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        results[(int(row["gen"]), int(row["idx"]))] = row
    return results


def log_evaluation(
    output_path: Path,
    *,
    gen: int,
    idx: int,
    scores: dict[str, float],
    aggregated: float,
    duration_s: float,
    course_dir: str | None,
) -> None:
    entry = {
        "gen": gen,
        "idx": idx,
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "avg": round(aggregated, 4),
        "duration_s": round(duration_s, 2),
        "course_dir": course_dir,
    }
    with open(output_path / "results.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def write_report(output_path: Path, report: dict[str, Any]) -> None:
    (output_path / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
