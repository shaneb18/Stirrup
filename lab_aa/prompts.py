"""Prompt templates used across generation and grading.

These are transcribed from the Harvey LAB-AA specification. Placeholders are
filled with ``str.replace`` (rather than ``str.format``) so that literal braces
in shell/code snippets never need escaping.
"""

from __future__ import annotations

AGENT_SYSTEM_PROMPT = """You are an AI agent completing a professional legal-work task. Use the tools provided to read the input documents, produce the requested deliverable files, and submit them within {max_turns} steps.

When you are done you must call the `{finish_tool_name}` tool as your final step, passing a brief summary of what you accomplished and a list of absolute paths for every deliverable file.

If you have genuinely concluded that the task cannot be completed - for example because required inputs are missing or a hard dependency is unavailable - call the `{abandon_task_finish}` tool with a brief reason instead. Do not use it to escape difficulty.

You cannot interact with the user during the task. Make reasonable assumptions when needed and record them in your finish summary."""


AGENT_TASK_PROMPT = """<execution_context>
## Sandbox

You operate inside an isolated Linux sandbox through the `code_exec` tool, which runs shell commands and lets you read, create, and edit files. Commands run as the unprivileged user `user` (UID 1000).

Files you write persist on disk across calls, but **shell state does not**: each command runs in a fresh shell, so no working directory, environment variable, or other shell state carries from one call to the next. Always use absolute paths for files, and do not navigate with `cd` across calls - a `cd` in one command is gone by the next. When a step genuinely needs a different directory, chain it into the same command (e.g. `cd /home/user && python build.py`).

## No network

The sandbox has no outbound connectivity, and there is no proxy, allowlist, or flag that turns it on - treat it as permanently offline. Anything that reaches the internet will fail: package installs (`pip`, `npm`, `apt`), remote `git`, and any HTTP/HTTPS request.

Recognise a network block by its error signature - failed name resolution (`Could not resolve host`, `Temporary failure in name resolution`), an unreachable route (`Network is unreachable`), or a stalled connection - rather than guessing. When you see these the failure is structural: do not retry the same call or hunt for a workaround (mirrors, alternate hosts, cached copies). Re-plan using only what is already installed and the files in your workspace.

## Filesystem

- Writable: everything under `/home/user/` plus `/tmp`. Use these for deliverables, intermediate files, and caches.
- Read-only inputs: `/home/user/documents` - the task's input documents. Copy these into a working folder before transforming them rather than editing them in place.

## Runtime

A document-processing stack is already installed - check what is present before assuming a gap:

- **Reading inputs**: `pandoc` or `python3 -c "import docx; ..."` for Word; `pdftotext` or `python3 -c "import pdfplumber; ..."` for PDFs; `python3 -c "import openpyxl; ..."` for Excel; `markitdown <path>` as a general-purpose extractor for .docx, .xlsx, .pptx, and .pdf. `libreoffice` (the `soffice` binary) is also installed - use `soffice --headless --convert-to pdf <path>` to convert any Office format (.docx/.xlsx/.pptx, including legacy .doc/.xls) when the python parsers fall short.
- **Producing deliverables**:
  - `.docx`: `python3 -c "from docx import Document; ..."` or `pandoc -o out.docx`.
  - `.xlsx`: `python3 -c "import openpyxl; ..."`.
  - `.md` and other plain text: write directly with `cat`/`tee`/your script.
- Check availability with `pip show <pkg>` or `which <tool>` rather than installing - installs fail offline, but the document stack above is already present.
- Commands are terminated after {command_timeout_minutes} minutes. Keep them bounded, persist intermediate results to disk, and split long jobs into smaller steps.

## Submitting your work

Finish by calling the `{finish_tool_name}` tool - anything not submitted through it is not graded. Your call must include:
1. A short summary of what you accomplished.
2. Absolute paths to every deliverable (files only, not folders).

Save each deliverable directly in `/home/user` under the exact filename the task asks for - not in a subdirectory. Save deliverables as ordinary, visible files - do not leave the only copy of your work in a dot-prefixed file or directory (e.g. `.report.docx`, `.output/report.docx`). Assume your files will be opened and edited by others after submission.

If the task genuinely cannot be completed, call the `{abandon_task_finish}` tool with a brief reason instead. Use it only when you have concluded the work is impossible - not to escape a difficult task.
</execution_context>

<task>
### {title}

{instructions}
</task>

<deliverables>
Submit these files, by exact name, saved directly in `/home/user`:
{expected_deliverables}
</deliverables>

Please begin working on the task now."""


JUDGE_SYSTEM_PROMPT = """You are evaluating a legal AI agent's work product against one binary quality criterion.

<task_context_for_work_product>
The work product below was produced for this legal task. Use the task only as context for what the deliverables were meant to address - judge the work product, not the task.

{task_title}

{task_instructions}
</task_context_for_work_product>

<work_product>
{agent_output}
</work_product>"""


JUDGE_CRITERION_PROMPT = """<criterion>
<title>
{criterion_title}
</title>
<match_criteria>
{match_criteria}
</match_criteria>
</criterion>

Return `pass` only if the work product satisfies the criterion as described; otherwise `fail`."""


def render_agent_system_prompt(*, max_turns: int, finish_tool_name: str, abandon_tool_name: str) -> str:
    """Fill the agent system prompt placeholders."""
    return (
        AGENT_SYSTEM_PROMPT.replace("{max_turns}", str(max_turns))
        .replace("{finish_tool_name}", finish_tool_name)
        .replace("{abandon_task_finish}", abandon_tool_name)
    )


def render_agent_task_prompt(
    *,
    title: str,
    instructions: str,
    expected_deliverables: str,
    command_timeout_minutes: int,
    finish_tool_name: str,
    abandon_tool_name: str,
) -> str:
    """Fill the agent task prompt placeholders."""
    return (
        AGENT_TASK_PROMPT.replace("{command_timeout_minutes}", str(command_timeout_minutes))
        .replace("{finish_tool_name}", finish_tool_name)
        .replace("{abandon_task_finish}", abandon_tool_name)
        .replace("{title}", title)
        .replace("{instructions}", instructions)
        .replace("{expected_deliverables}", expected_deliverables)
    )


def render_judge_system_prompt(*, task_title: str, task_instructions: str, agent_output: str) -> str:
    """Fill the judge system prompt placeholders."""
    return (
        JUDGE_SYSTEM_PROMPT.replace("{task_title}", task_title)
        .replace("{task_instructions}", task_instructions)
        .replace("{agent_output}", agent_output)
    )


def render_judge_criterion_prompt(*, criterion_title: str, match_criteria: str) -> str:
    """Fill the judge criterion prompt placeholders."""
    return JUDGE_CRITERION_PROMPT.replace("{criterion_title}", criterion_title).replace(
        "{match_criteria}", match_criteria
    )
