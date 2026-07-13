"""Shared behavioral test doubles for agent test suites."""

import json
from collections.abc import Iterable
from io import BytesIO
from typing import Self

from PIL import Image
from pydantic import BaseModel
from pytest import MonkeyPatch

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core import agent as agent_module
from stirrup.core.cache import CacheFileIdentity
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    ImageContentBlock,
    LLMClient,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from stirrup.utils.logging import AgentLoggerBase


class MockLLMClient(LLMClient):
    """Return a scripted response sequence while recording visible tools."""

    def __init__(
        self,
        responses: list[AssistantMessage | Exception],
        max_tokens: int = 100_000,
        *,
        context_window_tokens: int = 100_000,
    ) -> None:
        self.responses = responses
        self.call_count = 0
        self._max_tokens = max_tokens
        self._context_window_tokens = context_window_tokens
        self.messages_seen: list[list[ChatMessage]] = []
        self.tools_seen: list[dict[str, Tool]] = []

    @property
    def model_slug(self) -> str:
        return "mock-model"

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def context_window_tokens(self) -> int:
        return self._context_window_tokens

    def _record_request(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> None:
        """Record one request before returning or raising its scripted response."""
        self.messages_seen.append(list(messages))
        self.tools_seen.append(tools)
        self.call_count += 1

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        response = self.responses[self.call_count]
        self._record_request(messages, tools)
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


class MarkerParams(BaseModel):
    value: str


class MarkerMetadata(BaseModel):
    value: str


class ImageParams(BaseModel):
    label: str


class TerminalParams(BaseModel):
    reason: str
    paths: list[str]


def _sample_png_block() -> ImageContentBlock:
    img = Image.new("RGB", (1, 1), color=(255, 0, 0))
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return ImageContentBlock(data=buffer.getvalue())


def _recording_marker_tool(executions: list[str]) -> Tool[MarkerParams, None]:
    def execute(params: MarkerParams) -> ToolResult:
        executions.append(params.value)
        return ToolResult(content=f"recorded {params.value}")

    return Tool(
        name="marker",
        description="Record a visible side effect",
        parameters=MarkerParams,
        executor=execute,
    )


def _metadata_marker_tool(executions: list[str] | None = None) -> Tool[MarkerParams, MarkerMetadata]:
    def execute(params: MarkerParams) -> ToolResult[MarkerMetadata]:
        if executions is not None:
            executions.append(params.value)
        return ToolResult(content=f"recorded {params.value}", metadata=MarkerMetadata(value=params.value))

    return Tool(
        name="marker",
        description="Record a visible side effect with metadata",
        parameters=MarkerParams,
        executor=execute,  # ty: ignore[invalid-argument-type]
    )


def _recording_image_tool(executions: list[str]) -> Tool[ImageParams, None]:
    def execute(params: ImageParams) -> ToolResult:
        executions.append(params.label)
        return ToolResult(content=["captured", _sample_png_block()])

    return Tool(
        name="capture_image",
        description="Capture one image",
        parameters=ImageParams,
        executor=execute,
    )


def _recording_terminal_tool(executions: list[str]) -> Tool[TerminalParams, None]:
    def execute(params: TerminalParams) -> ToolResult:
        executions.append(params.reason)
        return ToolResult(content=params.reason)

    return Tool(
        name="terminal_finish",
        description="Finish with exact durable parameters",
        parameters=TerminalParams,
        executor=execute,
    )


def _simple_finish_turn(
    reason: str,
    tool_call_id: str,
    *,
    content: str = "Done",
    token_usage: TokenUsage | None = None,
) -> AssistantMessage:
    return AssistantMessage(
        content=content,
        tool_calls=[
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments=json.dumps({"reason": reason, "paths": []}),
                tool_call_id=tool_call_id,
            )
        ],
        token_usage=token_usage if token_usage is not None else TokenUsage(input=10, answer=5),
    )


def _assert_text_only_image_messages(
    messages: list[ChatMessage],
    *,
    expected_tool_call_ids: list[str],
    image_tool_call_id: str,
) -> None:
    tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in tool_messages] == expected_tool_call_ids

    image_tool_message = next(message for message in tool_messages if message.tool_call_id == image_tool_call_id)
    assert isinstance(image_tool_message.content, list)
    assert not any(isinstance(block, ImageContentBlock) for block in image_tool_message.content)
    assert f"Done! The User will provide the image for tool call {image_tool_call_id}" in image_tool_message.content

    image_user_messages = [
        message
        for message in messages
        if isinstance(message, UserMessage)
        and isinstance(message.content, list)
        and any(isinstance(block, ImageContentBlock) for block in message.content)
    ]
    assert len(image_user_messages) == 1
    assert image_user_messages[0].content[0] == f"Here is the image for tool call {image_tool_call_id}"
    assert max(messages.index(message) for message in tool_messages) < messages.index(image_user_messages[0])


def _record_task_hashes(monkeypatch: MonkeyPatch, *, agent_name: str) -> list[str]:
    """Observe cache identities without reading mutable Agent state."""
    original_compute_task_hash = agent_module.compute_task_hash
    observed: list[str] = []

    def recording_compute_task_hash(
        init_msgs: str | list[ChatMessage],
        *,
        agent_name: str = "",
        model_slug: str = "",
        system_prompt: str | None = None,
        tool_names: Iterable[str] = (),
        finish_tool_names: Iterable[str] = (),
        input_files: Iterable[CacheFileIdentity] = (),
        skill_files: Iterable[CacheFileIdentity] = (),
    ) -> str:
        task_hash = original_compute_task_hash(
            init_msgs,
            agent_name=agent_name,
            model_slug=model_slug,
            system_prompt=system_prompt,
            tool_names=tool_names,
            finish_tool_names=finish_tool_names,
            input_files=input_files,
            skill_files=skill_files,
        )
        if agent_name == target_agent_name:
            observed.append(task_hash)
        return task_hash

    target_agent_name = agent_name
    monkeypatch.setattr(agent_module, "compute_task_hash", recording_compute_task_hash)
    return observed
