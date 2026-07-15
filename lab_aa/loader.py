"""Load benchmark tasks from a dataset directory.

A dataset directory contains one subdirectory per task. Each task directory has:

    <task-id>/
        task.json        # Task definition (title, instructions, deliverables, rubric)
        documents/       # Read-only input documents staged into the sandbox

See ``tasks/`` for the bundled example(s).
"""

from __future__ import annotations

import json
from pathlib import Path

from lab_aa.models import Task

TASKS_DIRNAME = "tasks"
TASK_FILE = "task.json"
DOCUMENTS_DIRNAME = "documents"


def default_tasks_dir() -> Path:
    """Return the bundled tasks directory shipped with the harness."""
    return Path(__file__).resolve().parent / TASKS_DIRNAME


def load_task(task_dir: Path) -> Task:
    """Load a single task from its directory."""
    task_json = task_dir / TASK_FILE
    if not task_json.is_file():
        raise FileNotFoundError(f"No {TASK_FILE} found in {task_dir}")

    data = json.loads(task_json.read_text(encoding="utf-8"))
    data.setdefault("id", task_dir.name)
    task = Task.model_validate(data)

    task.dir = task_dir
    docs_dir = task_dir / DOCUMENTS_DIRNAME
    task.documents_dir = docs_dir if docs_dir.is_dir() else None
    return task


def discover_tasks(tasks_dir: Path | None = None) -> list[Task]:
    """Load all tasks under ``tasks_dir`` (defaults to the bundled tasks)."""
    base = tasks_dir or default_tasks_dir()
    if not base.is_dir():
        raise FileNotFoundError(f"Tasks directory does not exist: {base}")

    tasks: list[Task] = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / TASK_FILE).is_file():
            tasks.append(load_task(child))
    return tasks


def load_tasks_by_id(task_ids: list[str], tasks_dir: Path | None = None) -> list[Task]:
    """Load a specific set of tasks by id, preserving the requested order."""
    all_tasks = {t.id: t for t in discover_tasks(tasks_dir)}
    missing = [tid for tid in task_ids if tid not in all_tasks]
    if missing:
        available = ", ".join(sorted(all_tasks)) or "(none)"
        raise KeyError(f"Unknown task id(s): {', '.join(missing)}. Available: {available}")
    return [all_tasks[tid] for tid in task_ids]
