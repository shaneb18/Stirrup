"""Command-line interface for the Harvey LAB-AA harness.

Examples:
    # List available tasks
    python -m lab_aa list

    # Build the sandbox image ahead of time (optional; built on first run otherwise)
    python -m lab_aa build-image

    # Run every bundled task
    python -m lab_aa run --all

    # Run one task with specific models
    python -m lab_aa run --task nda-review --agent-model anthropic/claude-sonnet-4.5 \
        --judge-model google/gemini-2.5-pro
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from lab_aa.constants import (
    COMMAND_TIMEOUT_MINUTES,
    DEFAULT_AGENT_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TURNS,
    OPENROUTER_BASE_URL,
)
from lab_aa.judge import Judge
from lab_aa.loader import discover_tasks, load_tasks_by_id
from lab_aa.metrics import compute_metrics, format_report, save_results
from lab_aa.models import Task
from lab_aa.runner import RunConfig, run_task


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab_aa",
        description="Harvey LAB-AA style legal-agent benchmark harness (Stirrup).",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List available tasks.")
    p_list.add_argument("--tasks-dir", type=Path, default=None, help="Directory of tasks (default: bundled tasks/).")

    # build-image
    sub.add_parser("build-image", help="Build the sandbox Docker image.")

    # run
    p_run = sub.add_parser("run", help="Run and grade one or more tasks.")
    p_run.add_argument("--task", action="append", default=[], help="Task id to run (repeatable).")
    p_run.add_argument("--all", action="store_true", help="Run all discovered tasks.")
    p_run.add_argument("--tasks-dir", type=Path, default=None, help="Directory of tasks (default: bundled tasks/).")
    p_run.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL, help="Agent model slug (OpenRouter).")
    p_run.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Judge model slug (OpenRouter).")
    p_run.add_argument("--base-url", default=OPENROUTER_BASE_URL, help="OpenAI-compatible base URL.")
    p_run.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS, help="Max agent turns per task.")
    p_run.add_argument(
        "--command-timeout",
        type=int,
        default=COMMAND_TIMEOUT_MINUTES,
        help="Per-command timeout inside the sandbox, in minutes.",
    )
    p_run.add_argument("--output", type=Path, default=Path("lab_aa/output"), help="Output directory for run artifacts.")
    return parser


def _select_tasks(args: argparse.Namespace) -> list[Task]:
    if args.all and args.task:
        raise SystemExit("Use either --all or --task, not both.")
    if not args.all and not args.task:
        raise SystemExit("Specify tasks with --task <id> (repeatable) or --all.")
    if args.all:
        tasks = discover_tasks(args.tasks_dir)
        if not tasks:
            raise SystemExit("No tasks found.")
        return tasks
    return load_tasks_by_id(args.task, args.tasks_dir)


def _cmd_list(args: argparse.Namespace) -> int:
    tasks = discover_tasks(args.tasks_dir)
    if not tasks:
        print("No tasks found.")
        return 0
    print(f"{'ID':<24} {'Practice area':<26} {'Criteria':>8} {'Deliverables':>13}  Title")
    print("-" * 100)
    for t in tasks:
        area = (t.practice_area or "-")[:25]
        print(f"{t.id:<24} {area:<26} {len(t.rubric):>8} {len(t.deliverables):>13}  {t.title}")
    return 0


def _cmd_build_image(_args: argparse.Namespace) -> int:
    from lab_aa.sandbox import build_sandbox_image

    print("Building sandbox image (this can take several minutes on first build)...")
    tag = build_sandbox_image()
    print(f"Built sandbox image: {tag}")
    return 0


async def _run_async(args: argparse.Namespace) -> int:
    tasks = _select_tasks(args)
    config = RunConfig(
        agent_model=args.agent_model,
        judge_model=args.judge_model,
        max_turns=args.max_turns,
        command_timeout_minutes=args.command_timeout,
        base_url=args.base_url,
        output_dir=args.output,
    )

    # One shared judge instance (validates OPENROUTER_API_KEY up front).
    judge = Judge(model=config.judge_model, base_url=config.base_url)

    results = []
    for i, task in enumerate(tasks, start=1):
        print(f"\n[{i}/{len(tasks)}] Running task: {task.id} - {task.title}")
        result = await run_task(task, config, judge=judge)
        status_note = f"status={result.status}, criteria={result.num_passed}/{result.num_criteria}"
        if result.error:
            status_note += f", error={result.error}"
        print(f"    done: {status_note}")
        results.append(result)

    metrics = compute_metrics(results)
    report = format_report(results, metrics)
    print("\n" + report)

    out_path = save_results(results, metrics, config.output_dir)
    print(f"\nDetailed results written to: {out_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    return asyncio.run(_run_async(args))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "list":
        return _cmd_list(args)
    if args.command == "build-image":
        return _cmd_build_image(args)
    if args.command == "run":
        return _cmd_run(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
