"""Shared behavioral test doubles for agent test suites."""

from typing import Self

from pydantic import BaseModel

from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    LLMClient,
    Tool,
    ToolMessage,
    UserMessage,
)
from stirrup.utils.logging import AgentLoggerBase


class MockLLMClient(LLMClient):
    """Return a scripted response sequence while recording visible tools."""

    def __init__(self, responses: list[AssistantMessage | Exception], max_tokens: int = 100_000) -> None:
        self.responses = responses
        self.call_count = 0
        self._max_tokens = max_tokens
        self.messages_seen: list[list[ChatMessage]] = []
        self.tools_seen: list[dict[str, Tool]] = []

    @property
    def model_slug(self) -> str:
        return "mock-model"

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        self.messages_seen.append(list(messages))
        self.tools_seen.append(tools)
        response = self.responses[self.call_count]
        self.call_count += 1
        if isinstance(response, Exception):
            raise response
        return response


class RecordingLogger(AgentLoggerBase):
    """Collect visible task and finish events in a caller-owned sink."""

    def __init__(self, events: list[tuple[str, str]] | None = None) -> None:
        self.name = "agent"
        self.model: str | None = None
        self.max_turns: int | None = None
        self.depth = 0
        self.finish_params: BaseModel | None = None
        self.run_metadata: dict[str, list[object]] | None = None
        self.output_dir: str | None = None
        self.events = events if events is not None else []
        self._task = ""

    def fork_for_session(self) -> Self:
        """Isolate task context while retaining the observation sink."""
        return type(self)(events=self.events)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        del exc_type, exc_val, exc_tb
        reason = str(getattr(self.finish_params, "reason", ""))
        self.events.append((f"finish:{self._task}", reason))

    def on_step(
        self,
        step: int,
        tool_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        del step, tool_calls, input_tokens, output_tokens

    def assistant_message(
        self,
        turn: int,
        max_turns: int,
        assistant_message: AssistantMessage,
    ) -> None:
        del turn, max_turns, assistant_message

    def user_message(self, user_message: UserMessage) -> None:
        del user_message

    def task_message(self, task: str | list[object]) -> None:
        self._task = str(task)
        self.events.append((f"task:{self._task}", self._task))

    def tool_result(self, tool_message: ToolMessage) -> None:
        del tool_message

    def context_summarization_start(self, pct_used: float, cutoff: float) -> None:
        del pct_used, cutoff

    def context_summarization_complete(self, summary: str, bridge: str) -> None:
        del summary, bridge

    def debug(self, message: str, *args: object) -> None:
        del message, args

    def info(self, message: str, *args: object) -> None:
        del message, args

    def warning(self, message: str, *args: object) -> None:
        del message, args

    def error(self, message: str, *args: object) -> None:
        del message, args
