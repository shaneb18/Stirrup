"""Run a single benchmark task end-to-end: agent generation + grading."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from lab_aa.constants import (
    ABANDON_TOOL_NAME,
    COMMAND_TIMEOUT_MINUTES,
    DEFAULT_AGENT_MODEL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MAX_TURNS,
    FINISH_TOOL_NAME,
    OPENROUTER_BASE_URL,
)
from lab_aa.extract import extract_all
from lab_aa.finish_tools import AbandonParams, FinishParams, finish_tools
from lab_aa.judge import Judge
from lab_aa.models import Task, TaskResult
from lab_aa.prompts import render_agent_system_prompt, render_agent_task_prompt
from lab_aa.sandbox import LegalSandboxToolProvider
from stirrup import Agent
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools.view_image import ViewImageToolProvider

logger = logging.getLogger(__name__)


@dataclass
class RunConfig:
    """Configuration for a benchmark run."""

    agent_model: str = DEFAULT_AGENT_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    max_turns: int = DEFAULT_MAX_TURNS
    command_timeout_minutes: int = COMMAND_TIMEOUT_MINUTES
    base_url: str = OPENROUTER_BASE_URL
    output_dir: Path = field(default_factory=lambda: Path("lab_aa/output"))


class BenchmarkAgent(Agent):
    """Agent that uses the exact Harvey LAB-AA system prompt verbatim.

    Stirrup normally prepends its own base system prompt; here we override the
    builder so the agent sees precisely the benchmark's agent system prompt.
    """

    def __init__(self, *, agent_system_prompt: str, **kwargs: object) -> None:
        super().__init__(**kwargs)  # ty: ignore[missing-argument]
        self._agent_system_prompt = agent_system_prompt

    def _build_system_prompt(self) -> str:
        return self._agent_system_prompt


async def run_task(task: Task, config: RunConfig, judge: Judge | None = None) -> TaskResult:
    """Run one task through generation and grading, returning a TaskResult."""
    logger.info("Running task '%s' (%s)", task.id, task.title)

    system_prompt = render_agent_system_prompt(
        max_turns=config.max_turns,
        finish_tool_name=FINISH_TOOL_NAME,
        abandon_tool_name=ABANDON_TOOL_NAME,
    )
    task_prompt = render_agent_task_prompt(
        title=task.title,
        instructions=task.instructions,
        expected_deliverables="\n".join(f"- {name}" for name in task.deliverables),
        command_timeout_minutes=config.command_timeout_minutes,
        finish_tool_name=FINISH_TOOL_NAME,
        abandon_tool_name=ABANDON_TOOL_NAME,
    )

    client = ChatCompletionsClient(base_url=config.base_url, model=config.agent_model)
    provider = LegalSandboxToolProvider(
        documents_dir=task.documents_dir,
        command_timeout_minutes=config.command_timeout_minutes,
    )
    agent = BenchmarkAgent(
        agent_system_prompt=system_prompt,
        client=client,
        name="agent",
        max_turns=config.max_turns,
        tools=[provider, ViewImageToolProvider()],
        finish_tool=finish_tools(),
    )

    task_out_dir = config.output_dir / task.id
    status = "error"
    summary = ""
    submitted_paths: list[str] = []
    produced_texts: dict[str, str] = {}
    path_by_basename: dict[str, str] = {}
    error: str | None = None

    try:
        async with agent.session(output_dir=str(task_out_dir)) as session:
            finish_params, _history, _metadata = await session.run(task_prompt)

            if isinstance(finish_params, FinishParams):
                status = "finished"
                summary = finish_params.summary
                submitted_paths = list(finish_params.paths)
            elif isinstance(finish_params, AbandonParams):
                status = "abandoned"
                summary = finish_params.reason
            else:
                status = "max_turns"
                summary = "Agent did not call a finish tool within the turn budget."

            # Identify produced deliverables (exact filename match, must be a file)
            # and extract their text while the container is still alive.
            for path in submitted_paths:
                basename = path.rsplit("/", 1)[-1]
                if basename in task.deliverables and await provider.file_exists(path):
                    path_by_basename[basename] = path

            if path_by_basename:
                produced_texts = await extract_all(provider, path_by_basename)
    except Exception as exc:  # noqa: BLE001 - a crashed run is a graded outcome
        logger.exception("Task '%s' failed during execution", task.id)
        status = "error"
        error = str(exc)

    produced_deliverables = sorted(path_by_basename.keys())
    missing_deliverables = [d for d in task.deliverables if d not in path_by_basename]

    judge = judge or Judge(model=config.judge_model, base_url=config.base_url)
    grades = await judge.grade_task(task, produced_texts)

    return TaskResult(
        task_id=task.id,
        title=task.title,
        practice_area=task.practice_area,
        status=status,
        summary=summary,
        submitted_paths=submitted_paths,
        produced_deliverables=produced_deliverables,
        missing_deliverables=missing_deliverables,
        grades=grades,
        agent_model=config.agent_model,
        judge_model=config.judge_model,
        error=error,
    )
