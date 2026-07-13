"""Context-overflow and summarization recovery behavior."""

from pathlib import Path
from typing import cast

import pytest
from pytest import MonkeyPatch

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core import cache as cache_module
from stirrup.core.agent import Agent
from stirrup.core.cache import CacheManager
from stirrup.core.exceptions import ContextOverflowError
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    ImageContentBlock,
    LLMClient,
    SummaryMessage,
    SystemMessage,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from stirrup.prompts import MESSAGE_SUMMARIZER
from stirrup.tools.finish import SIMPLE_FINISH_TOOL

from .agent_test_helpers import (
    MarkerMetadata,
    MockLLMClient,
    _metadata_marker_tool,
    _recording_image_tool,
    _recording_marker_tool,
    _simple_finish_turn,
)


def _weighted_context_size(messages: list[ChatMessage], weights: dict[str, int]) -> int:
    """Measure deterministic semantic payload size for context-overflow tests."""
    size = 0
    for message in messages:
        if isinstance(message, SummaryMessage):
            size += weights.get("summary", 0)
        elif isinstance(message, AssistantMessage) and isinstance(message.content, str):
            size += weights.get(message.content, 0)
        elif isinstance(message, ToolMessage):
            size += weights.get(f"tool:{message.tool_call_id}", 0)
        elif isinstance(message, UserMessage) and message.content == MESSAGE_SUMMARIZER:
            size += weights.get("summary-prompt", 0)
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            size += weights.get("image-user", 0)
    return size


class LegacyClient:
    """Exercise the LLM client interface from before context budgets were split."""

    def __init__(self, responses: list[AssistantMessage | Exception], *, max_tokens: int) -> None:
        self.responses = responses
        self._max_tokens = max_tokens
        self.call_count = 0
        self.messages_seen: list[list[ChatMessage]] = []

    @property
    def model_slug(self) -> str:
        return "legacy-model"

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        del tools
        response = self.responses[self.call_count]
        self.call_count += 1
        self.messages_seen.append(list(messages))
        if isinstance(response, Exception):
            raise response
        return response


async def test_legacy_client_uses_max_tokens_for_accepted_turn_budget() -> None:
    """Existing custom clients continue after a non-finishing response."""
    client = LegacyClient(
        [
            AssistantMessage(content="Working", tool_calls=[], token_usage=TokenUsage(input=10)),
            _simple_finish_turn("done", "legacy-finish"),
        ],
        max_tokens=100,
    )
    agent = Agent(
        client=cast(LLMClient, client),
        name="legacy-client-agent",
        max_turns=2,
        tools=[],
        context_summarization_cutoff=0.7,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, _history, _metadata = await session.run("complete the task")

    assert finish_params is not None
    assert finish_params.reason == "done"
    assert client.call_count == 2


async def test_legacy_client_uses_max_tokens_when_bounding_overflow_summary() -> None:
    """Overflow recovery can bound a summary using the legacy context budget."""
    client = LegacyClient(
        [
            AssistantMessage(content="First step", tool_calls=[], token_usage=TokenUsage(input=10)),
            AssistantMessage(content="Second step", tool_calls=[], token_usage=TokenUsage(input=50)),
            ContextOverflowError("too much context"),
            AssistantMessage(content="Earlier work summarized", tool_calls=[], token_usage=TokenUsage()),
            _simple_finish_turn("recovered", "legacy-recovered"),
        ],
        max_tokens=100,
    )
    agent = Agent(
        client=cast(LLMClient, client),
        name="legacy-overflow-agent",
        max_turns=4,
        tools=[],
        context_summarization_cutoff=1.0,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, _history, _metadata = await session.run("recover from overflow")

    assert finish_params is not None
    assert finish_params.reason == "recovered"
    assert client.call_count == 5
    assert isinstance(client.messages_seen[3][-1], UserMessage)
    assert client.messages_seen[3][-1].content == MESSAGE_SUMMARIZER


async def test_context_overflow_summarizes_accepted_turns_and_retries() -> None:
    responses = [
        AssistantMessage(
            content="First step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            content="Second step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            content="First and second steps completed",
            tool_calls=[],
            token_usage=TokenUsage(),
        ),
        AssistantMessage(
            content="Recovered",
            tool_calls=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Recovered", "paths": []}',
                    tool_call_id="call_1",
                )
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assert finish_params is not None
    assert finish_params.reason == "Recovered"
    assert client.call_count == 5
    assistant_contents = [msg.content for group in history for msg in group if isinstance(msg, AssistantMessage)]
    assert "First step" in assistant_contents
    assert "Second step" in assistant_contents


async def test_context_overflow_summarizes_only_older_prefix_then_retries_with_latest_turn() -> None:
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    older_turn = AssistantMessage(content="older-prefix", tool_calls=[], token_usage=TokenUsage())
    marker_turn = AssistantMessage(
        content="latest-marker",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="bounded-marker")],
        token_usage=TokenUsage(input=60),
    )
    summary_response = AssistantMessage(content="older work summarized", tool_calls=[], token_usage=TokenUsage())
    finish_turn = _simple_finish_turn(
        "bounded recovery",
        "bounded-finish",
        content="bounded-finish",
        token_usage=TokenUsage(),
    )

    class SizeLimitedClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([], max_tokens=10, context_window_tokens=100)
            self.summary_requests: list[list[ChatMessage]] = []

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            is_summary = isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER
            size = _weighted_context_size(
                messages,
                {
                    "older-prefix": 60,
                    "latest-marker": 30,
                    "tool:bounded-marker": 25,
                    "summary": 5,
                    "summary-prompt": 5,
                },
            )
            if size > self.context_window_tokens:
                raise ContextOverflowError(f"context size {size} exceeds {self.context_window_tokens}")
            if is_summary:
                self.summary_requests.append(list(messages))
                return summary_response
            if any(isinstance(message, SummaryMessage) for message in messages):
                return finish_turn
            if not any(
                isinstance(message, AssistantMessage) and message.content == "older-prefix" for message in messages
            ):
                return older_turn
            if not any(
                isinstance(message, ToolMessage) and message.tool_call_id == "bounded-marker" for message in messages
            ):
                return marker_turn
            raise AssertionError("the unsummarized full context should have overflowed")

    client = SizeLimitedClient()
    agent = Agent(
        client=client,
        name="bounded-overflow-agent",
        max_turns=4,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, history, _ = await session.run("recover without replaying the latest turn")

    assert finish_params is not None
    assert finish_params.reason == "bounded recovery"
    assert executions == ["once"]
    assert len(client.summary_requests) == 1
    summary_request = client.summary_requests[0]
    assert any(
        isinstance(message, AssistantMessage) and message.content == "older-prefix" for message in summary_request
    )
    assert not any(
        isinstance(message, ToolMessage) and message.tool_call_id == "bounded-marker" for message in summary_request
    )
    all_messages = [message for group in history for message in group]
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "bounded-marker" for message in all_messages)
        == 1
    )


async def test_context_overflow_latest_turn_too_large_surfaces_without_replaying_marker(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    marker_turn = AssistantMessage(
        content="oversized-latest-marker",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="oversized-marker")],
        token_usage=TokenUsage(),
    )

    class LatestTurnTooLargeClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([], max_tokens=50_000, context_window_tokens=100)
            self.summary_requests = 0

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER:
                self.summary_requests += 1
            size = _weighted_context_size(
                messages,
                {
                    "oversized-latest-marker": 70,
                    "tool:oversized-marker": 40,
                    "summary-prompt": 5,
                },
            )
            if size > self.context_window_tokens:
                raise ContextOverflowError(f"context size {size} exceeds {self.context_window_tokens}")
            return marker_turn

    cache_dir = tmp_path / "oversized-latest-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    client = LatestTurnTooLargeClient()
    agent = Agent(
        client=client,
        name="oversized-latest-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    with pytest.raises(ContextOverflowError, match="original prompt"):
        async with agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("retain an oversized accepted turn")

    assert executions == ["once"]
    assert client.summary_requests == 0
    task_hash = CacheManager(cache_base_dir=cache_dir).list_caches()[0]
    cached = CacheManager(cache_base_dir=cache_dir).load_state(task_hash)
    assert cached is not None
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "oversized-marker" for message in cached.msgs)
        == 1
    )


async def test_context_overflow_repeated_prefix_summary_overflow_preserves_all_accepted_turns(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    first_turn = AssistantMessage(content="overflow-prefix-one", tool_calls=[], token_usage=TokenUsage())
    second_turn = AssistantMessage(content="overflow-prefix-two", tool_calls=[], token_usage=TokenUsage(input=45))
    marker_turn = AssistantMessage(
        content="overflow-latest-marker",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="repeated-marker")],
        token_usage=TokenUsage(input=90),
    )

    class RepeatedSummaryOverflowClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([], max_tokens=50_000, context_window_tokens=100)
            self.summary_requests: list[list[ChatMessage]] = []

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER:
                self.summary_requests.append(list(messages))
                raise ContextOverflowError("summarizer rejected bounded prefix")
            size = _weighted_context_size(
                messages,
                {
                    "overflow-prefix-one": 45,
                    "overflow-prefix-two": 45,
                    "overflow-latest-marker": 15,
                    "tool:repeated-marker": 15,
                },
            )
            if size > self.context_window_tokens:
                raise ContextOverflowError(f"context size {size} exceeds {self.context_window_tokens}")
            if not any(isinstance(message, AssistantMessage) for message in messages):
                return first_turn
            if not any(
                isinstance(message, AssistantMessage) and message.content == "overflow-prefix-two"
                for message in messages
            ):
                return second_turn
            return marker_turn

    cache_dir = tmp_path / "repeated-summary-overflow-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    client = RepeatedSummaryOverflowClient()
    agent = Agent(
        client=client,
        name="repeated-summary-overflow-agent",
        max_turns=4,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=1.0,
    )

    with pytest.raises(ContextOverflowError, match="original prompt"):
        async with agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("preserve every accepted turn")

    assert executions == ["once"]
    assert len(client.summary_requests) == 2
    task_hash = CacheManager(cache_base_dir=cache_dir).list_caches()[0]
    cached = CacheManager(cache_base_dir=cache_dir).load_state(task_hash)
    assert cached is not None
    cached_assistants = [message.content for message in cached.msgs if isinstance(message, AssistantMessage)]
    assert cached_assistants == ["overflow-prefix-one", "overflow-prefix-two", "overflow-latest-marker"]


async def test_context_overflow_bounded_summary_retains_atomic_text_only_image_turn() -> None:
    executions: list[str] = []
    image_tool = _recording_image_tool(executions)
    older_turn = AssistantMessage(content="image-older-prefix", tool_calls=[], token_usage=TokenUsage())
    image_turn = AssistantMessage(
        content="image-latest-turn",
        tool_calls=[ToolCall(name="capture_image", arguments='{"label": "once"}', tool_call_id="bounded-image")],
        token_usage=TokenUsage(input=60),
    )
    summary_response = AssistantMessage(
        content="older image context summarized", tool_calls=[], token_usage=TokenUsage()
    )
    finish_turn = _simple_finish_turn(
        "retained bounded image",
        "bounded-image-finish",
        content="image-bounded-finish",
        token_usage=TokenUsage(),
    )

    class SizeLimitedImageClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([], max_tokens=50_000, context_window_tokens=100)
            self.summary_requests: list[list[ChatMessage]] = []

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            is_summary = isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER
            size = _weighted_context_size(
                messages,
                {
                    "image-older-prefix": 60,
                    "image-latest-turn": 20,
                    "tool:bounded-image": 20,
                    "image-user": 15,
                    "summary": 5,
                    "summary-prompt": 5,
                },
            )
            if size > self.context_window_tokens:
                raise ContextOverflowError(f"context size {size} exceeds {self.context_window_tokens}")
            if is_summary:
                self.summary_requests.append(list(messages))
                return summary_response
            if any(isinstance(message, SummaryMessage) for message in messages):
                return finish_turn
            if not any(
                isinstance(message, AssistantMessage) and message.content == "image-older-prefix"
                for message in messages
            ):
                return older_turn
            if not any(
                isinstance(message, ToolMessage) and message.tool_call_id == "bounded-image" for message in messages
            ):
                return image_turn
            raise AssertionError("the unsummarized image context should have overflowed")

    client = SizeLimitedImageClient()
    agent = Agent(
        client=client,
        name="bounded-image-overflow-agent",
        max_turns=4,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        text_only_tool_responses=True,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, history, _ = await session.run("retain the latest image turn")

    assert finish_params is not None
    assert finish_params.reason == "retained bounded image"
    assert executions == ["once"]
    assert len(client.summary_requests) == 1
    assert not any(
        isinstance(message, UserMessage)
        and isinstance(message.content, list)
        and any(isinstance(block, ImageContentBlock) for block in message.content)
        for message in client.summary_requests[0]
    )
    all_messages = [message for group in history for message in group]
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "bounded-image" for message in all_messages)
        == 1
    )
    assert (
        sum(
            isinstance(message, UserMessage)
            and isinstance(message.content, list)
            and any(isinstance(block, ImageContentBlock) for block in message.content)
            for message in all_messages
        )
        == 1
    )


async def test_context_overflow_compresses_accepted_tool_turn_without_replaying_side_effect(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    older_turn = AssistantMessage(content="Prepare durable work", tool_calls=[], token_usage=TokenUsage())
    marker_turn = AssistantMessage(
        content="Record durable progress",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="overflow-marker")],
        token_usage=TokenUsage(input=10, answer=5),
    )
    summary = AssistantMessage(content="Marker completed once", tool_calls=[], token_usage=TokenUsage())
    finish_turn = _simple_finish_turn("retained accepted progress", "overflow-finish", token_usage=TokenUsage())

    class OverflowAfterAcceptedTurnClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([])
            self.overflow_raised = False

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER:
                return summary
            if any(isinstance(message, SummaryMessage) for message in messages):
                return finish_turn
            if not any(
                isinstance(message, AssistantMessage) and message.content == "Prepare durable work"
                for message in messages
            ):
                return older_turn
            if not any(isinstance(message, ToolMessage) and message.name == "marker" for message in messages):
                return marker_turn
            if not self.overflow_raised:
                self.overflow_raised = True
                raise ContextOverflowError("accepted marker no longer fits")
            return finish_turn

    cache_dir = tmp_path / "same-run-overflow-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    client = OverflowAfterAcceptedTurnClient()
    agent = Agent(
        client=client,
        name="accepted-overflow-agent",
        max_turns=4,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(resume=True, clear_cache_on_success=False) as session:
        finish_params, history, _ = await session.run("record once despite context overflow")

    assert finish_params is not None
    assert finish_params.reason == "retained accepted progress"
    assert executions == ["once"]
    all_messages = [message for group in history for message in group]
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "overflow-marker" for message in all_messages)
        == 1
    )
    cache_hashes = CacheManager(cache_base_dir=cache_dir).list_caches()
    assert len(cache_hashes) == 1
    cached = CacheManager(cache_base_dir=cache_dir).load_state(cache_hashes[0])
    assert cached is not None
    cached_messages = [*cached.msgs, *(message for group in cached.full_msg_history for message in group)]
    assert (
        sum(
            isinstance(message, ToolMessage) and message.tool_call_id == "overflow-marker"
            for message in cached_messages
        )
        == 1
    )


async def test_context_overflow_resume_retains_accepted_tool_without_replay(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    marker_turn = AssistantMessage(
        content="Record durable progress",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="resume-overflow-marker")],
        token_usage=TokenUsage(),
    )
    finish_turn = _simple_finish_turn(
        "resumed accepted progress",
        "resume-overflow-finish",
        token_usage=TokenUsage(),
    )

    class UnrecoverableOverflowClient(MockLLMClient):
        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER:
                raise ContextOverflowError("accepted turn cannot be summarized")
            if any(isinstance(message, ToolMessage) and message.name == "marker" for message in messages):
                raise ContextOverflowError("accepted marker no longer fits")
            return marker_turn

    class ResumeAwareClient(MockLLMClient):
        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if any(isinstance(message, ToolMessage) and message.name == "marker" for message in messages):
                return finish_turn
            return marker_turn

    cache_dir = tmp_path / "resume-overflow-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=UnrecoverableOverflowClient([]),
        name="resume-overflow-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    with pytest.raises(ContextOverflowError):
        async with first_agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("retain accepted work for resume")

    cache_hashes = CacheManager(cache_base_dir=cache_dir).list_caches()
    assert len(cache_hashes) == 1
    cached = CacheManager(cache_base_dir=cache_dir).load_state(cache_hashes[0])
    assert cached is not None
    assert any(
        isinstance(message, ToolMessage) and message.tool_call_id == "resume-overflow-marker" for message in cached.msgs
    )

    resume_client = ResumeAwareClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="resume-overflow-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    async with resumed_agent.session(resume=True, clear_cache_on_success=False) as session:
        finish_params, history, _ = await session.run("retain accepted work for resume")

    assert finish_params is not None
    assert finish_params.reason == "resumed accepted progress"
    assert executions == ["once"]
    assert resume_client.call_count == 1
    all_messages = [message for group in history for message in group]
    assert (
        sum(
            isinstance(message, ToolMessage) and message.tool_call_id == "resume-overflow-marker"
            for message in all_messages
        )
        == 1
    )


async def test_context_overflow_compresses_atomic_text_only_image_turn_without_replay() -> None:
    executions: list[str] = []
    image_tool = _recording_image_tool(executions)
    older_turn = AssistantMessage(content="Prepare image work", tool_calls=[], token_usage=TokenUsage())
    image_turn = AssistantMessage(
        content="Capture durable image",
        tool_calls=[ToolCall(name="capture_image", arguments='{"label": "once"}', tool_call_id="overflow-image")],
        token_usage=TokenUsage(),
    )
    summary = AssistantMessage(content="Image was captured once", tool_calls=[], token_usage=TokenUsage())
    finish_turn = _simple_finish_turn("retained image", "overflow-image-finish", token_usage=TokenUsage())

    class ImageOverflowClient(MockLLMClient):
        def __init__(self) -> None:
            super().__init__([])
            self.overflow_raised = False

        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            if isinstance(messages[-1], UserMessage) and messages[-1].content == MESSAGE_SUMMARIZER:
                return summary
            if any(isinstance(message, SummaryMessage) for message in messages):
                return finish_turn
            if not any(
                isinstance(message, AssistantMessage) and message.content == "Prepare image work"
                for message in messages
            ):
                return older_turn
            if not any(isinstance(message, ToolMessage) and message.name == "capture_image" for message in messages):
                return image_turn
            if not self.overflow_raised:
                self.overflow_raised = True
                raise ContextOverflowError("accepted image no longer fits")
            return finish_turn

    client = ImageOverflowClient()
    agent = Agent(
        client=client,
        name="image-overflow-agent",
        max_turns=4,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, history, _ = await session.run("capture one image despite context overflow")

    assert finish_params is not None
    assert finish_params.reason == "retained image"
    assert executions == ["once"]
    all_messages = [message for group in history for message in group]
    image_tool_messages = [
        message
        for message in all_messages
        if isinstance(message, ToolMessage) and message.tool_call_id == "overflow-image"
    ]
    assert len(image_tool_messages) == 1
    assert isinstance(image_tool_messages[0].content, list)
    assert not any(isinstance(block, ImageContentBlock) for block in image_tool_messages[0].content)
    image_user_messages = [
        message
        for message in all_messages
        if isinstance(message, UserMessage)
        and isinstance(message.content, list)
        and any(isinstance(block, ImageContentBlock) for block in message.content)
    ]
    assert len(image_user_messages) == 1


async def test_summary_context_overflow_checkpoints_all_accepted_turns(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A failed summary keeps every accepted turn resumable."""
    cache_dir = tmp_path / "context-overflow-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    retained_turn = AssistantMessage(
        content="Retained progress",
        tool_calls=[],
        token_usage=TokenUsage(input=100, answer=50),
    )
    latest_accepted_turn = AssistantMessage(
        content="Latest accepted progress",
        tool_calls=[],
        token_usage=TokenUsage(input=700, answer=100),
    )
    client = MockLLMClient(
        [
            retained_turn,
            latest_accepted_turn,
            ContextOverflowError("summary overflow"),
            ContextOverflowError("still too large"),
        ],
    )
    agent = Agent(
        client=client,
        name="context-checkpoint-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.007,
    )

    with pytest.raises(ContextOverflowError, match="original prompt"):
        async with agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("perform the context-heavy task")

    cache_manager = CacheManager(cache_base_dir=cache_dir)
    cache_hashes = cache_manager.list_caches()
    assert len(cache_hashes) == 1
    cached = cache_manager.load_state(cache_hashes[0])
    assert cached is not None
    cached_assistant_ids = [message.id for message in cached.msgs if isinstance(message, AssistantMessage)]
    assert cached_assistant_ids == [retained_turn.id, latest_accepted_turn.id]
    assert retained_turn.id in cached.run_metadata_by_turn
    assert latest_accepted_turn.id in cached.run_metadata_by_turn


async def test_context_overflow_retains_accepted_turn_metadata() -> None:
    marker_tool = _metadata_marker_tool()

    responses = [
        AssistantMessage(
            content="First step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            content="Second step",
            tool_calls=[ToolCall(name="marker", arguments='{"value": "dropped"}', tool_call_id="call_marker")],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            content="Both steps completed",
            tool_calls=[],
            token_usage=TokenUsage(),
        ),
        AssistantMessage(
            content="Recovered",
            tool_calls=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Recovered", "paths": []}',
                    tool_call_id="call_finish",
                )
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, run_metadata = await session.run([UserMessage(content="Test task")])

    assert finish_params is not None
    assert run_metadata["marker"] == [MarkerMetadata(value="dropped")]
    assert any(msg.name == "marker" for group in history for msg in group if isinstance(msg, ToolMessage))


async def test_context_overflow_turn_count_uses_surviving_progress() -> None:
    responses = [
        AssistantMessage(
            content="First step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            content="Second step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
        AssistantMessage(
            content="First and second steps completed",
            tool_calls=[],
            token_usage=TokenUsage(),
        ),
        AssistantMessage(
            content="Done",
            tool_calls=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments='{"reason": "Finished after recovery", "paths": []}',
                    tool_call_id="call_finish",
                )
            ],
            token_usage=TokenUsage(input=100, answer=50),
        ),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=3,
        turns_remaining_warning_threshold=0,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session() as session:
        finish_params, history, _ = await session.run([UserMessage(content="Test task")])

    assistant_contents = [msg.content for group in history for msg in group if isinstance(msg, AssistantMessage)]

    assert finish_params is not None
    assert finish_params.reason == "Finished after recovery"
    assert assistant_contents == ["First step", "Second step", "Done"]


async def test_context_overflow_at_original_prompt_raises() -> None:
    client = MockLLMClient([ContextOverflowError("too much context")])
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="original prompt"):
            await session.run([UserMessage(content="Test task")])


async def test_context_overflow_does_not_unwind_first_turn_after_initial_prompt() -> None:
    responses = [
        AssistantMessage(
            content="First step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="original prompt"):
            await session.run([UserMessage(content="Test task")])

    assert client.call_count == 2


async def test_context_overflow_does_not_unwind_existing_summary() -> None:
    responses = [
        ContextOverflowError("first overflow"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="summarized context"):
            await session.run(
                [
                    UserMessage(content="Test task"),
                    SummaryMessage(content="Summary already accepted by the model"),
                    UserMessage(content="Got it, thanks!"),
                    AssistantMessage(
                        content="Post-summary work",
                        tool_calls=[],
                        token_usage=TokenUsage(input=100, answer=50),
                    ),
                ]
            )

    assert client.call_count == 1


async def test_context_overflow_recovery_can_be_disabled() -> None:
    responses = [
        AssistantMessage(
            content="Working",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        ContextOverflowError("too much context"),
    ]

    client = MockLLMClient(responses)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        recover_from_context_overflow=False,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="recovery is disabled"):
            await session.run([UserMessage(content="Test task")])


async def test_summarization_context_overflow_surfaces_without_discarding_turns() -> None:
    responses = [
        AssistantMessage(
            content="First step",
            tool_calls=[],
            token_usage=TokenUsage(input=100, answer=50),
        ),
        AssistantMessage(
            content="Second step",
            tool_calls=[],
            token_usage=TokenUsage(input=250, answer=100),
        ),
        ContextOverflowError("summary context overflow"),
    ]

    client = MockLLMClient(responses, max_tokens=50_000, context_window_tokens=1000)
    agent = Agent(
        client=client,
        name="test-agent",
        max_turns=5,
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.3,
    )

    async with agent.session(cache_on_interrupt=False) as session:
        with pytest.raises(ContextOverflowError, match="original prompt"):
            await session.run([SystemMessage(content="System prompt"), UserMessage(content="Do the task")])

    assert client.call_count == 3
