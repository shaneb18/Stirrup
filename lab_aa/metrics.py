"""Aggregate task results into the two headline Harvey LAB-AA metrics.

- all-pass rate: share of tasks where every criterion passes (no partial credit).
- criterion pass rate: share of atomic pass/fail criteria satisfied (mean over
  all criteria, pooled across tasks).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lab_aa.models import TaskResult


@dataclass
class BenchmarkMetrics:
    """Headline metrics over a set of task results."""

    num_tasks: int
    num_all_pass: int
    total_criteria: int
    total_passed: int

    @property
    def all_pass_rate(self) -> float:
        """Share of tasks where every criterion passed."""
        return self.num_all_pass / self.num_tasks if self.num_tasks else 0.0

    @property
    def criterion_pass_rate(self) -> float:
        """Share of all criteria that passed (pooled over criteria)."""
        return self.total_passed / self.total_criteria if self.total_criteria else 0.0


def compute_metrics(results: list[TaskResult]) -> BenchmarkMetrics:
    """Compute headline metrics from a list of task results."""
    total_criteria = sum(r.num_criteria for r in results)
    total_passed = sum(r.num_passed for r in results)
    num_all_pass = sum(1 for r in results if r.all_pass)
    return BenchmarkMetrics(
        num_tasks=len(results),
        num_all_pass=num_all_pass,
        total_criteria=total_criteria,
        total_passed=total_passed,
    )


def format_report(results: list[TaskResult], metrics: BenchmarkMetrics) -> str:
    """Render a plain-text summary report."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("Harvey LAB-AA (Stirrup harness) - Results")
    lines.append("=" * 78)

    # Per-task table.
    header = f"{'Task':<28} {'Status':<10} {'Criteria':>10} {'Pass':>6} {'All-pass':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        all_pass = "yes" if r.all_pass else "no"
        crit = f"{r.num_passed}/{r.num_criteria}"
        rate = f"{r.criterion_pass_rate:.0%}"
        lines.append(f"{r.task_id[:27]:<28} {r.status:<10} {crit:>10} {rate:>6} {all_pass:>9}")

    lines.append("-" * len(header))
    lines.append("")
    lines.append("Headline metrics")
    lines.append(f"  Tasks run:            {metrics.num_tasks}")
    lines.append(f"  All-pass rate:        {metrics.all_pass_rate:.1%} ({metrics.num_all_pass}/{metrics.num_tasks})")
    lines.append(
        f"  Criterion pass rate:  {metrics.criterion_pass_rate:.1%} "
        f"({metrics.total_passed}/{metrics.total_criteria})"
    )
    lines.append("=" * 78)
    return "\n".join(lines)


def save_results(results: list[TaskResult], metrics: BenchmarkMetrics, output_dir: Path) -> Path:
    """Write a machine-readable results.json and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": {
            "num_tasks": metrics.num_tasks,
            "all_pass_rate": metrics.all_pass_rate,
            "num_all_pass": metrics.num_all_pass,
            "criterion_pass_rate": metrics.criterion_pass_rate,
            "total_criteria": metrics.total_criteria,
            "total_passed": metrics.total_passed,
        },
        "results": [r.model_dump() for r in results],
    }
    out_path = output_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
