"""Shared constants for the Harvey LAB-AA harness."""

from __future__ import annotations

# Agent budget (Harvey LAB-AA: up to 200 turns per task).
DEFAULT_MAX_TURNS = 200

# Per-command wall-clock timeout inside the sandbox (Harvey LAB-AA: 20 minutes).
COMMAND_TIMEOUT_MINUTES = 20

# Finish tool names, referenced verbatim inside the agent prompts.
FINISH_TOOL_NAME = "finish"
ABANDON_TOOL_NAME = "abandon_task_finish"

# Sandbox layout (mirrors the benchmark's E2B image).
SANDBOX_WORKING_DIR = "/home/user"
SANDBOX_DOCUMENTS_DIR = "/home/user/documents"

# Default OpenRouter endpoint + models. Everything is overridable via the CLI.
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_AGENT_MODEL = "anthropic/claude-sonnet-4.5"
# Harvey LAB-AA grades with Gemini; pick a broadly-available OpenRouter Gemini as
# the default and let the user point at a newer grader via --judge-model.
DEFAULT_JUDGE_MODEL = "google/gemini-2.5-pro"
