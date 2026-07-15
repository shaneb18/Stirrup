"""Finish tools for the Harvey LAB-AA harness.

Two tools are exposed to the agent:

- ``finish``: submit a summary plus the absolute paths of the deliverables. Paths
  are validated to be actual files (not directories or missing paths) before the
  submission is accepted.
- ``abandon_task_finish``: give up with a reason, used only when the task is
  concluded to be genuinely impossible.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field

from lab_aa.constants import ABANDON_TOOL_NAME, FINISH_TOOL_NAME
from stirrup.core.models import Tool, ToolResult, ToolUseCountMetadata


class FinishParams(BaseModel):
    """Submission payload for a completed task."""

    summary: Annotated[str, Field(description="Brief summary of what you accomplished.")]
    paths: Annotated[
        list[str],
        Field(description="Absolute paths to every deliverable file. Files only, not directories."),
    ]


class AbandonParams(BaseModel):
    """Payload for abandoning a task deemed impossible."""

    reason: Annotated[str, Field(description="Brief reason why the task genuinely cannot be completed.")]


async def _finish_executor(params: FinishParams) -> ToolResult[ToolUseCountMetadata]:
    """Validate that every submitted path is an existing, absolute file."""
    from stirrup.core.agent import _SESSION_STATE

    try:
        state = _SESSION_STATE.get(None)
        exec_env = state.exec_env if state else None
    except LookupError:
        exec_env = None

    if not params.paths:
        return ToolResult(
            content="ERROR: No deliverable paths were submitted. Provide the absolute path to every deliverable file.",
            metadata=ToolUseCountMetadata(),
            success=False,
        )

    if exec_env is not None:
        problems: list[str] = []
        for path in params.paths:
            if not path.startswith("/"):
                problems.append(f"{path}: not an absolute path")
                continue
            if await exec_env.file_exists(path):
                continue
            if await exec_env.is_directory(path):
                problems.append(f"{path}: is a directory, not a file")
            else:
                problems.append(f"{path}: does not exist")

        if problems:
            details = "\n".join(problems)
            return ToolResult(
                content=(
                    "ERROR: Invalid deliverable paths - fix these and call the finish tool again:\n"
                    f"{details}"
                ),
                metadata=ToolUseCountMetadata(),
                success=False,
            )

    return ToolResult(content=params.summary, metadata=ToolUseCountMetadata(), success=True)


async def _abandon_executor(params: AbandonParams) -> ToolResult[ToolUseCountMetadata]:
    """Accept a give-up submission with a reason."""
    return ToolResult(
        content=f"Task abandoned: {params.reason}",
        metadata=ToolUseCountMetadata(),
        success=True,
    )


FINISH_TOOL: Tool[FinishParams, ToolUseCountMetadata] = Tool[FinishParams, ToolUseCountMetadata](
    name=FINISH_TOOL_NAME,
    description=(
        "Submit your completed work. Provide a brief summary and the absolute paths of every "
        "deliverable file (files only, not directories). Paths are validated before acceptance. "
        "Call this as your final step."
    ),
    parameters=FinishParams,
    executor=_finish_executor,  # ty: ignore[invalid-argument-type]
)


ABANDON_TOOL: Tool[AbandonParams, ToolUseCountMetadata] = Tool[AbandonParams, ToolUseCountMetadata](
    name=ABANDON_TOOL_NAME,
    description=(
        "Abandon the task with a brief reason. Use only when you have genuinely concluded the task "
        "is impossible (e.g. required inputs are missing or a hard dependency is unavailable) - "
        "not to escape a difficult task."
    ),
    parameters=AbandonParams,
    executor=_abandon_executor,  # ty: ignore[invalid-argument-type]
)


def finish_tools() -> list[Tool]:
    """Return the finish tools to register with the agent."""
    return [FINISH_TOOL, ABANDON_TOOL]
