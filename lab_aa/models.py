"""Pydantic models for tasks, rubrics, and run/grade results."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class Criterion(BaseModel):
    """A single atomic, binary pass/fail rubric criterion.

    Each criterion is graded against the text extracted from its declared
    deliverable files. If none of those files are produced, the criterion fails
    outright without being shown to the judge.
    """

    id: str = Field(description="Stable identifier for the criterion.")
    title: str = Field(description="Short human-readable criterion title.")
    match_criteria: str = Field(description="Exact description of what the work product must satisfy to pass.")
    deliverable_files: list[str] = Field(
        default_factory=list,
        description=(
            "Exact filenames whose extracted text this criterion is graded against. "
            "If empty, the criterion is graded against all produced deliverables."
        ),
    )


class Task(BaseModel):
    """A self-contained legal-work assignment."""

    id: str = Field(description="Task identifier (matches the task directory name).")
    title: str = Field(description="Task title shown to the agent and judge.")
    practice_area: str | None = Field(default=None, description="Legal practice area, e.g. 'Commercial Contracts'.")
    instructions: str = Field(description="Full task instructions for the agent.")
    deliverables: list[str] = Field(description="Exact filenames the agent must produce, saved in /home/user.")
    rubric: list[Criterion] = Field(description="Rubric of atomic pass/fail criteria.")

    # Populated by the loader; excluded from serialized task.json.
    dir: Path | None = Field(default=None, exclude=True)
    documents_dir: Path | None = Field(default=None, exclude=True)


class CriterionGrade(BaseModel):
    """Judge result for a single criterion."""

    criterion_id: str
    title: str
    result: str  # "pass" | "fail"
    reasoning: str
    graded: bool  # False when auto-failed (no declared deliverables produced)
    files_present: list[str] = Field(default_factory=list)
    files_absent: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True if the criterion passed."""
        return self.result == "pass"


class TaskResult(BaseModel):
    """Outcome of running and grading a single task."""

    task_id: str
    title: str
    practice_area: str | None = None
    status: str  # "finished" | "abandoned" | "max_turns" | "error"
    summary: str = ""
    submitted_paths: list[str] = Field(default_factory=list)
    produced_deliverables: list[str] = Field(default_factory=list)
    missing_deliverables: list[str] = Field(default_factory=list)
    grades: list[CriterionGrade] = Field(default_factory=list)
    agent_model: str | None = None
    judge_model: str | None = None
    error: str | None = None

    @property
    def num_criteria(self) -> int:
        """Total number of rubric criteria."""
        return len(self.grades)

    @property
    def num_passed(self) -> int:
        """Number of criteria that passed."""
        return sum(1 for g in self.grades if g.passed)

    @property
    def criterion_pass_rate(self) -> float:
        """Share of this task's criteria that passed."""
        if not self.grades:
            return 0.0
        return self.num_passed / len(self.grades)

    @property
    def all_pass(self) -> bool:
        """True if every criterion passed (no partial credit)."""
        return self.num_criteria > 0 and self.num_passed == self.num_criteria
