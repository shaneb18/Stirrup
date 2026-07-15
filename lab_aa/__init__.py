"""Harvey LAB-AA style benchmark harness built on Stirrup.

A standalone CLI that mimics Artificial Analysis' implementation of Harvey's
Legal Agent Benchmark (LAB): each task is a self-contained legal-work assignment
run by a Stirrup agent inside an offline Linux sandbox with a document-processing
toolchain. Deliverables are graded criterion-by-criterion against a task-specific
rubric of atomic, binary pass/fail criteria by a single LLM judge.

See ``README.md`` for usage.
"""

from lab_aa.constants import (
    ABANDON_TOOL_NAME,
    COMMAND_TIMEOUT_MINUTES,
    DEFAULT_AGENT_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TURNS,
    FINISH_TOOL_NAME,
)
from lab_aa.models import Criterion, CriterionGrade, Task, TaskResult

__all__ = [
    "ABANDON_TOOL_NAME",
    "COMMAND_TIMEOUT_MINUTES",
    "DEFAULT_AGENT_MODEL",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_MAX_TURNS",
    "FINISH_TOOL_NAME",
    "Criterion",
    "CriterionGrade",
    "Task",
    "TaskResult",
]
