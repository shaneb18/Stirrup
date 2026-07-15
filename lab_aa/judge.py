"""LLM judge: grade each rubric criterion pass/fail.

Grading follows the Harvey LAB-AA rules:

- A criterion is graded against the text extracted from its declared deliverable
  files. If none of those files were produced, it fails outright without being
  shown to the judge.
- A partial submission (some declared files present) is still judged, with any
  missing file marked absent in the work product shown to the judge.
- The judge returns a strict pass/fail with no partial credit.
"""

from __future__ import annotations

import logging
import os

from openai import AsyncOpenAI

from lab_aa.constants import DEFAULT_JUDGE_MODEL, OPENROUTER_BASE_URL
from lab_aa.models import Criterion, CriterionGrade, Task
from lab_aa.prompts import render_judge_criterion_prompt, render_judge_system_prompt

logger = logging.getLogger(__name__)


class Judge:
    """Grades rubric criteria with a single LLM judge over OpenRouter."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        base_url: str = OPENROUTER_BASE_URL,
        api_key: str | None = None,
    ) -> None:
        """Create the judge client.

        Args:
            model: Judge model slug (OpenRouter).
            base_url: OpenAI-compatible endpoint.
            api_key: API key. Defaults to ``OPENROUTER_API_KEY``.
        """
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set; the judge needs it to call the grading model.")
        self._model = model
        self._client = AsyncOpenAI(base_url=base_url, api_key=key)

    async def grade_task(
        self,
        task: Task,
        produced_texts: dict[str, str],
    ) -> list[CriterionGrade]:
        """Grade every criterion in the task's rubric.

        Args:
            task: The task being graded.
            produced_texts: Extracted text keyed by produced deliverable basename.
        """
        grades: list[CriterionGrade] = []
        for criterion in task.rubric:
            grades.append(await self._grade_criterion(task, criterion, produced_texts))
        return grades

    async def _grade_criterion(
        self,
        task: Task,
        criterion: Criterion,
        produced_texts: dict[str, str],
    ) -> CriterionGrade:
        # Determine which of the criterion's declared files were produced.
        declared = criterion.deliverable_files or list(produced_texts.keys())
        present = [f for f in declared if f in produced_texts]
        absent = [f for f in declared if f not in produced_texts]

        # Auto-fail without judging when no declared deliverable was produced.
        if not present:
            return CriterionGrade(
                criterion_id=criterion.id,
                title=criterion.title,
                result="fail",
                reasoning="Auto-fail: none of the criterion's declared deliverable files were produced.",
                graded=False,
                files_present=[],
                files_absent=absent,
            )

        work_product = self._assemble_work_product(present, absent, produced_texts)
        system_prompt = render_judge_system_prompt(
            task_title=task.title,
            task_instructions=task.instructions,
            agent_output=work_product,
        )
        criterion_prompt = render_judge_criterion_prompt(
            criterion_title=criterion.title,
            match_criteria=criterion.match_criteria,
        )

        result, reasoning = await self._call_judge(system_prompt, criterion_prompt)
        return CriterionGrade(
            criterion_id=criterion.id,
            title=criterion.title,
            result=result,
            reasoning=reasoning,
            graded=True,
            files_present=present,
            files_absent=absent,
        )

    @staticmethod
    def _assemble_work_product(
        present: list[str],
        absent: list[str],
        produced_texts: dict[str, str],
    ) -> str:
        parts: list[str] = []
        for name in present:
            parts.append(f"=== FILE: {name} ===\n{produced_texts[name]}")
        for name in absent:
            parts.append(f"=== FILE: {name} ===\n[This deliverable file was NOT produced.]")
        return "\n\n".join(parts)

    async def _call_judge(self, system_prompt: str, criterion_prompt: str) -> tuple[str, str]:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": criterion_prompt},
                ],
                temperature=0,
            )
        except Exception as exc:  # noqa: BLE001 - surface judge failures as a fail
            logger.warning("Judge call failed: %s", exc)
            return "fail", f"Judge error: {exc}"

        content = (response.choices[0].message.content or "").strip()
        return _parse_verdict(content), content


def _parse_verdict(content: str) -> str:
    """Parse a strict pass/fail verdict from the judge's response."""
    lowered = content.strip().lower()
    if not lowered:
        return "fail"
    # Prefer an explicit leading token, then fall back to a scan.
    first = lowered.replace("`", "").replace("*", "").lstrip()
    if first.startswith("pass"):
        return "pass"
    if first.startswith("fail"):
        return "fail"
    # Scan the whole response as a fallback.
    has_pass = "pass" in lowered
    has_fail = "fail" in lowered
    if has_pass and not has_fail:
        return "pass"
    return "fail"
