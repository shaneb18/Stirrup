"""Interrupted-run checkpoints, cache identity, and exact resume behavior."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel
from pytest import MonkeyPatch

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core import cache as cache_module
from stirrup.core.agent import Agent
from stirrup.core.cache import CacheManager
from stirrup.core.exceptions import OutputTokenLimitError
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    ImageContentBlock,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    ToolProvider,
    ToolResult,
    UserMessage,
)
from stirrup.tools.code_backends.base import (
    SHELL_TIMEOUT,
    CodeExecToolProvider,
    SaveOutputFilesResult,
    UploadFilesResult,
)
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider
from stirrup.tools.finish import SIMPLE_FINISH_TOOL

from .agent_test_helpers import (
    ImageParams,
    MockLLMClient,
    RecordingLogger,
    TerminalParams,
    _assert_text_only_image_messages,
    _metadata_marker_tool,
    _record_task_hashes,
    _recording_image_tool,
    _recording_marker_tool,
    _recording_terminal_tool,
    _sample_png_block,
    _simple_finish_turn,
)


def _validate_snapshot(root: Path) -> None:
    """Reject snapshot entries this local remote-provider stand-in cannot reproduce."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Managed snapshot root must be a real directory: {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Managed snapshots do not support symbolic links: {path.relative_to(root)}")
        if not path.is_dir() and not path.is_file():
            raise ValueError(f"Managed snapshots do not support this entry type: {path.relative_to(root)}")


class RemoteSnapshotLocalCodeExecToolProvider(LocalCodeExecToolProvider):
    """Exercise the remote snapshot API using a real local execution environment."""

    def __init__(
        self,
        *,
        allowed_commands: list[str] | None = None,
        temp_base_dir: Path | str | None = None,
        description: str | None = None,
        shell_timeout: int = SHELL_TIMEOUT,
    ) -> None:
        super().__init__(
            allowed_commands=allowed_commands,
            temp_base_dir=temp_base_dir,
            description=description,
            shell_timeout=shell_timeout,
        )
        self._managed_root: Path | None = None

    @property
    def temp_dir(self) -> None:
        return None

    async def __aenter__(self) -> Tool:
        tool = await super().__aenter__()
        self._managed_root = super().temp_dir
        return tool

    def _require_managed_root(self) -> Path:
        if self._managed_root is None:
            raise RuntimeError("Execution environment not started")
        return self._managed_root

    async def export_managed_snapshot(self, destination: Path) -> None:
        source = self._require_managed_root()
        _validate_snapshot(source)
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise ValueError(f"Managed snapshot destination must be empty: {destination}")
        shutil.copytree(source, destination, dirs_exist_ok=True)

    async def replace_managed_snapshot(self, source: Path) -> None:
        _validate_snapshot(source)
        destination = self._require_managed_root()
        for path in destination.iterdir():
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
        shutil.copytree(source, destination, dirs_exist_ok=True)


class FailOnceLogger(RecordingLogger):
    """Share one failure trigger across logger instances forked for a session."""

    def __init__(
        self,
        events: list[tuple[str, str]] | None = None,
        fail_next: list[bool] | None = None,
    ) -> None:
        super().__init__(events)
        self.fail_next = fail_next if fail_next is not None else [True]

    def fork_for_session(self) -> "FailOnceLogger":
        return type(self)(events=self.events, fail_next=self.fail_next)

    def fail_once(self, message: str) -> None:
        if self.fail_next[0]:
            self.fail_next[0] = False
            raise RuntimeError(message)


class FailingImageUserLogger(FailOnceLogger):
    """Fail once when a generated image-bearing user message is logged."""

    def user_message(self, user_message: UserMessage) -> None:
        content = user_message.content
        has_image = isinstance(content, list) and any(isinstance(block, ImageContentBlock) for block in content)
        if has_image:
            self.fail_once("image user-message logger failed")


class FailingSummaryLogger(FailOnceLogger):
    def context_summarization_start(self, pct_used: float, cutoff: float) -> None:
        del pct_used, cutoff
        self.fail_once("summary hook failed after completed tool")


class FailingToolResultLogger(FailOnceLogger):
    def tool_result(self, tool_message: ToolMessage) -> None:
        del tool_message
        self.fail_once("tool result logger failed")


class FailingStepLogger(FailOnceLogger):
    def on_step(
        self,
        step: int,
        tool_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        del step, tool_calls, input_tokens, output_tokens
        self.fail_once("step callback failed after finish")


class FailingExitLogger(FailOnceLogger):
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        super().__exit__(exc_type, exc_val, exc_tb)
        self.fail_once("logger exit failed after finish")


async def test_output_token_limit_is_not_retried_and_preserves_cached_work(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A response-budget failure leaves completed work resumable without replaying it."""
    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    completed_turn = AssistantMessage(
        content="Recording progress",
        tool_calls=[
            ToolCall(
                name="marker",
                arguments='{"value": "once"}',
                tool_call_id="output-marker",
            )
        ],
        token_usage=TokenUsage(input=100, answer=50),
    )
    client = MockLLMClient(
        [
            completed_turn,
            OutputTokenLimitError(
                model_slug="mock-model",
                max_tokens=500,
                provider_reason="length",
            ),
            AssistantMessage(
                content="This response should remain unused",
                tool_calls=[],
                token_usage=TokenUsage(),
            ),
        ],
        max_tokens=500,
        context_window_tokens=100_000,
    )
    cache_dir = tmp_path / "output-token-limit-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    agent = Agent(
        client=client,
        name="output-limit-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    with pytest.raises(OutputTokenLimitError, match=r"max_tokens=500.*Increase max_tokens"):
        async with agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("record durable progress")

    assert client.call_count == 2
    assert executions == ["once"]
    task_hash = CacheManager(cache_base_dir=cache_dir).list_caches()[0]
    cached = CacheManager(cache_base_dir=cache_dir).load_state(task_hash)
    assert cached is not None
    assert completed_turn in cached.msgs
    assert any(isinstance(message, ToolMessage) and message.tool_call_id == "output-marker" for message in cached.msgs)


async def test_summary_callback_failure_resumes_after_completed_tool(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A post-tool summary hook failure resumes after the durable side effect."""

    executions: list[str] = []
    marker_tool = _metadata_marker_tool(executions)
    completed_turn = AssistantMessage(
        content="Recording durable progress",
        tool_calls=[ToolCall(name="marker", arguments='{"value": "once"}', tool_call_id="durable-marker")],
        token_usage=TokenUsage(input=700, answer=100),
    )
    finish_turn = _simple_finish_turn(
        "resumed safely",
        "finish-resume",
        token_usage=TokenUsage(input=20, answer=10),
    )
    cache_dir = tmp_path / "summary-hook-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([completed_turn]),
        name="summary-checkpoint-agent",
        max_turns=2,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.007,
        logger=FailingSummaryLogger(),
    )

    with pytest.raises(RuntimeError, match="summary hook failed after completed tool"):
        async with first_agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("perform the durable task")

    resume_client = MockLLMClient([finish_turn])
    resumed_agent = Agent(
        client=resume_client,
        name="summary-checkpoint-agent",
        max_turns=2,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        context_summarization_cutoff=0.007,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True, clear_cache_on_success=False) as session:
        finish_params, history, run_metadata = await session.run("perform the durable task")

    assert finish_params is not None
    assert finish_params.reason == "resumed safely"
    assert executions == ["once"]
    assert resume_client.call_count == 1
    resumed_messages = [message for group in history for message in group]
    assert (
        sum(isinstance(message, AssistantMessage) and message.id == completed_turn.id for message in resumed_messages)
        == 1
    )
    assert (
        sum(
            isinstance(message, ToolMessage) and message.tool_call_id == "durable-marker"
            for message in resumed_messages
        )
        == 1
    )
    assert run_metadata["marker"] == [{"value": "once"}]


async def test_tool_result_logger_failure_resumes_after_completed_side_effect(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A failing logger cannot move the durable boundary before a completed tool."""

    executions: list[str] = []
    marker_tool = _recording_marker_tool(executions)
    marker_turn = AssistantMessage(
        content="Record progress",
        tool_calls=[
            ToolCall(name="marker", arguments='{"value": "first"}', tool_call_id="logged-marker-first"),
            ToolCall(name="marker", arguments='{"value": "second"}', tool_call_id="logged-marker-second"),
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    finish_turn = _simple_finish_turn("logger recovered", "finish-logger-resume")

    class ResumeAwareClient(MockLLMClient):
        async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
            self._record_request(messages, tools)
            completed_ids = {message.tool_call_id for message in messages if isinstance(message, ToolMessage)}
            if completed_ids >= {"logged-marker-first", "logged-marker-second"}:
                return finish_turn
            return marker_turn

    cache_dir = tmp_path / "logger-tool-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([marker_turn]),
        name="logger-checkpoint-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=FailingToolResultLogger(),
    )

    with pytest.raises(RuntimeError, match="tool result logger failed"):
        async with first_agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("perform the logged task")

    resume_client = ResumeAwareClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="logger-checkpoint-agent",
        max_turns=3,
        tools=[marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True, clear_cache_on_success=False) as session:
        finish_params, history, _ = await session.run("perform the logged task")

    assert finish_params is not None
    assert finish_params.reason == "logger recovered"
    assert executions == ["first", "second"]
    assert resume_client.call_count == 1
    restored = [message for group in history for message in group]
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "logged-marker-first" for message in restored)
        == 1
    )
    assert (
        sum(isinstance(message, ToolMessage) and message.tool_call_id == "logged-marker-second" for message in restored)
        == 1
    )


async def test_text_only_image_checkpoint_survives_user_message_logger_failure(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A placeholder and its generated image message resume as one accepted result."""

    class ImageMetadata(BaseModel):
        label: str

    image_executions: list[str] = []

    def image_executor(params: ImageParams) -> ToolResult[ImageMetadata]:
        image_executions.append(params.label)
        return ToolResult(
            content=["captured", _sample_png_block()],
            metadata=ImageMetadata(label=params.label),
        )

    image_tool = Tool[ImageParams, ImageMetadata](
        name="capture_image",
        description="Capture one image",
        parameters=ImageParams,
        executor=image_executor,  # ty: ignore[invalid-argument-type]
    )
    image_turn = AssistantMessage(
        content="Capture the image",
        tool_calls=[
            ToolCall(
                name="capture_image",
                arguments='{"label": "once"}',
                tool_call_id="image-once",
            )
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    finish_turn = _simple_finish_turn("image preserved", "finish-image-resume")
    cache_dir = tmp_path / "image-logger-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([image_turn]),
        name="image-checkpoint-agent",
        max_turns=2,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=FailingImageUserLogger(),
    )

    with pytest.raises(RuntimeError, match="image user-message logger failed"):
        async with first_agent.session(resume=True) as session:
            await session.run("capture and inspect one image")

    resume_client = MockLLMClient([finish_turn])
    resumed_agent = Agent(
        client=resume_client,
        name="image-checkpoint-agent",
        max_turns=2,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True) as session:
        finish_params, _, run_metadata = await session.run("capture and inspect one image")

    assert finish_params is not None
    assert finish_params.reason == "image preserved"
    assert image_executions == ["once"]
    assert resume_client.call_count == 1
    _assert_text_only_image_messages(
        resume_client.messages_seen[0],
        expected_tool_call_ids=["image-once"],
        image_tool_call_id="image-once",
    )
    assert run_metadata["capture_image"] == [{"label": "once"}]


async def test_text_only_pending_batch_resumes_after_atomic_image_result(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Pending later calls resume after the complete transformed image result."""

    class LabelMarkerParams(BaseModel):
        label: str

    image_executions: list[str] = []
    marker_executions: list[str] = []

    def marker_executor(params: LabelMarkerParams) -> ToolResult:
        marker_executions.append(params.label)
        return ToolResult(content=f"marked {params.label}")

    image_tool = _recording_image_tool(image_executions)
    marker_tool = Tool[LabelMarkerParams, None](
        name="marker",
        description="Record a later side effect",
        parameters=LabelMarkerParams,
        executor=marker_executor,
    )
    image_then_marker_turn = AssistantMessage(
        content="Capture then mark",
        tool_calls=[
            ToolCall(
                name="capture_image",
                arguments='{"label": "image-once"}',
                tool_call_id="pending-image",
            ),
            ToolCall(
                name="marker",
                arguments='{"label": "marker-once"}',
                tool_call_id="pending-marker",
            ),
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    finish_turn = _simple_finish_turn("pending image preserved", "finish-pending-image")
    cache_dir = tmp_path / "pending-image-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([image_then_marker_turn]),
        name="pending-image-agent",
        max_turns=2,
        tools=[image_tool, marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=FailingImageUserLogger(),
    )

    with pytest.raises(RuntimeError, match="image user-message logger failed"):
        async with first_agent.session(resume=True) as session:
            await session.run("capture an image before the marker")

    resume_client = MockLLMClient([finish_turn])
    resumed_agent = Agent(
        client=resume_client,
        name="pending-image-agent",
        max_turns=2,
        tools=[image_tool, marker_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True) as session:
        finish_params, _, _ = await session.run("capture an image before the marker")

    assert finish_params is not None
    assert finish_params.reason == "pending image preserved"
    assert image_executions == ["image-once"]
    assert marker_executions == ["marker-once"]
    assert resume_client.call_count == 1
    _assert_text_only_image_messages(
        resume_client.messages_seen[0],
        expected_tool_call_ids=["pending-image", "pending-marker"],
        image_tool_call_id="pending-image",
    )


async def test_multimodal_client_keeps_image_in_tool_result() -> None:
    """Disabling text-only adaptation preserves the original multimodal result."""

    image_executions: list[str] = []
    image_tool = _recording_image_tool(image_executions)
    client = MockLLMClient(
        [
            AssistantMessage(
                content="Capture",
                tool_calls=[
                    ToolCall(
                        name="capture_image",
                        arguments='{"label": "raw-image"}',
                        tool_call_id="multimodal-image",
                    )
                ],
                token_usage=TokenUsage(input=10, answer=5),
            ),
            _simple_finish_turn("raw image preserved", "finish-multimodal-image"),
        ]
    )
    agent = Agent(
        client=client,
        name="multimodal-image-agent",
        max_turns=2,
        tools=[image_tool],
        finish_tool=SIMPLE_FINISH_TOOL,
        text_only_tool_responses=False,
        logger=RecordingLogger(),
    )

    async with agent.session(cache_on_interrupt=False) as session:
        finish_params, _, _ = await session.run("keep the image in the tool result")

    assert finish_params is not None
    assert image_executions == ["raw-image"]
    second_request = client.messages_seen[1]
    raw_tool_message = next(
        message
        for message in second_request
        if isinstance(message, ToolMessage) and message.tool_call_id == "multimodal-image"
    )
    assert isinstance(raw_tool_message.content, list)
    assert any(isinstance(block, ImageContentBlock) for block in raw_tool_message.content)
    assert not any(
        isinstance(message, UserMessage)
        and isinstance(message.content, list)
        and any(isinstance(block, ImageContentBlock) for block in message.content)
        for message in second_request
    )


@pytest.mark.parametrize("max_turns", [3, 1])
async def test_terminal_checkpoint_resumes_without_repeating_finish(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    max_turns: int,
) -> None:
    """Accepted finish state returns directly even when no turns remain."""

    class TerminalMetadata(BaseModel):
        receipt: str

    finish_executions: list[str] = []

    def terminal_executor(params: TerminalParams) -> ToolResult[TerminalMetadata]:
        finish_executions.append(params.reason)
        return ToolResult(content=params.reason, metadata=TerminalMetadata(receipt="terminal-receipt"))

    terminal_tool = Tool[TerminalParams, TerminalMetadata](
        name="terminal_finish",
        description="Finish with a durable receipt",
        parameters=TerminalParams,
        executor=terminal_executor,  # ty: ignore[invalid-argument-type]
    )
    terminal_turn = AssistantMessage(
        content="Finished",
        tool_calls=[
            ToolCall(
                name="terminal_finish",
                arguments='{"reason": "exact terminal outcome", "paths": ["result.txt"]}',
                tool_call_id="terminal-call",
            )
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    cache_dir = tmp_path / f"cache-{max_turns}"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([terminal_turn]),
        name="terminal-checkpoint-agent",
        max_turns=max_turns,
        tools=[],
        finish_tool=terminal_tool,
        logger=FailingStepLogger(),
    )

    with pytest.raises(RuntimeError, match="step callback failed after finish"):
        async with first_agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("finish exactly once")

    resume_client = MockLLMClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="terminal-checkpoint-agent",
        max_turns=max_turns,
        tools=[],
        finish_tool=terminal_tool,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True, clear_cache_on_success=False) as session:
        finish_params, history, run_metadata = await session.run("finish exactly once")

    assert isinstance(finish_params, TerminalParams)
    assert finish_params.model_dump() == {
        "reason": "exact terminal outcome",
        "paths": ["result.txt"],
    }
    assert finish_executions == ["exact terminal outcome"]
    assert resume_client.call_count == 0
    terminal_messages = [message for group in history for message in group]
    assert (
        sum(isinstance(message, AssistantMessage) and message.id == terminal_turn.id for message in terminal_messages)
        == 1
    )
    assert (
        sum(
            isinstance(message, ToolMessage) and message.tool_call_id == "terminal-call"
            for message in terminal_messages
        )
        == 1
    )
    assert run_metadata["terminal_finish"] == [{"receipt": "terminal-receipt"}]


async def test_terminal_checkpoint_survives_logger_exit_failure(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A post-run logger failure cannot make an accepted finish replay."""

    finish_executions: list[str] = []
    terminal_tool = _recording_terminal_tool(finish_executions)
    terminal_turn = AssistantMessage(
        content="Finished",
        tool_calls=[
            ToolCall(
                name="terminal_finish",
                arguments='{"reason": "exact post-run outcome", "paths": []}',
                tool_call_id="terminal-logger-exit",
            )
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    cache_dir = tmp_path / "logger-exit-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([terminal_turn]),
        name="post-run-terminal-agent",
        max_turns=1,
        tools=[],
        finish_tool=terminal_tool,
        logger=FailingExitLogger(),
    )

    with pytest.raises(RuntimeError, match="logger exit failed after finish"):
        async with first_agent.session(resume=True) as session:
            await session.run("finish durably before logger teardown")

    resume_client = MockLLMClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="post-run-terminal-agent",
        max_turns=1,
        tools=[],
        finish_tool=terminal_tool,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True) as session:
        finish_params, history, _ = await session.run("finish durably before logger teardown")

    assert isinstance(finish_params, TerminalParams)
    assert finish_params.model_dump() == {"reason": "exact post-run outcome", "paths": []}
    assert finish_executions == ["exact post-run outcome"]
    assert resume_client.call_count == 0
    terminal_messages = [message for group in history for message in group]
    assert (
        sum(
            isinstance(message, ToolMessage) and message.tool_call_id == "terminal-logger-exit"
            for message in terminal_messages
        )
        == 1
    )
    assert not CacheManager(cache_base_dir=cache_dir).list_caches()


async def test_terminal_checkpoint_survives_output_export_failure(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A failed output export resumes the finish without repeating its side effect."""

    class FailingOutputProvider(LocalCodeExecToolProvider):
        def __init__(self, fail_next: list[bool] | None = None) -> None:
            super().__init__()
            self.fail_next = fail_next if fail_next is not None else [True]

        def fork_for_session(self, fork_provider: Callable[[ToolProvider], ToolProvider]) -> "FailingOutputProvider":
            del fork_provider
            return type(self)(fail_next=self.fail_next)

        async def save_output_files(
            self,
            paths: list[str],
            output_dir: Path | str,
            dest_env: CodeExecToolProvider | None = None,
        ) -> SaveOutputFilesResult:
            if self.fail_next[0]:
                self.fail_next[0] = False
                return SaveOutputFilesResult(failed={"report.txt": "output export failed after finish"})
            return await super().save_output_files(paths, output_dir, dest_env)

    finish_executions: list[str] = []
    terminal_tool = _recording_terminal_tool(finish_executions)
    terminal_turn = AssistantMessage(
        content="Create and finish",
        tool_calls=[
            ToolCall(
                name="code_exec",
                arguments='{"cmd": "printf DURABLE > report.txt"}',
                tool_call_id="write-before-export",
            ),
            ToolCall(
                name="terminal_finish",
                arguments='{"reason": "export exact result", "paths": ["report.txt"]}',
                tool_call_id="terminal-before-export",
            ),
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    cache_dir = tmp_path / "output-export-cache"
    output_dir = tmp_path / "output"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([terminal_turn]),
        name="output-export-terminal-agent",
        max_turns=1,
        tools=[FailingOutputProvider()],
        finish_tool=terminal_tool,
        logger=RecordingLogger(),
    )

    with pytest.raises(RuntimeError, match="output export failed after finish"):
        async with first_agent.session(output_dir=output_dir, resume=True) as session:
            await session.run("finish before exporting the report")

    resume_client = MockLLMClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="output-export-terminal-agent",
        max_turns=1,
        tools=[LocalCodeExecToolProvider()],
        finish_tool=terminal_tool,
    )
    async with resumed_agent.session(output_dir=output_dir, resume=True) as session:
        finish_params, _, _ = await session.run("finish before exporting the report")

    assert isinstance(finish_params, TerminalParams)
    assert finish_params.model_dump() == {
        "reason": "export exact result",
        "paths": ["report.txt"],
    }
    assert finish_executions == ["export exact result"]
    assert resume_client.call_count == 0
    assert (output_dir / "report.txt").read_text() == "DURABLE"
    assert not CacheManager(cache_base_dir=cache_dir).list_caches()


async def test_terminal_checkpoint_survives_provider_teardown_failure(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Provider teardown happens before a terminal success cache is cleared."""

    class FailingTeardownProvider(LocalCodeExecToolProvider):
        def __init__(self, fail_next: list[bool] | None = None) -> None:
            super().__init__()
            self.fail_next = fail_next if fail_next is not None else [True]

        def fork_for_session(self, fork_provider: Callable[[ToolProvider], ToolProvider]) -> "FailingTeardownProvider":
            del fork_provider
            return type(self)(fail_next=self.fail_next)

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: object,
        ) -> None:
            await super().__aexit__(exc_type, exc_val, exc_tb)
            if self.fail_next[0]:
                self.fail_next[0] = False
                raise RuntimeError("provider teardown failed after finish")

    finish_executions: list[str] = []
    terminal_tool = _recording_terminal_tool(finish_executions)
    terminal_turn = AssistantMessage(
        content="Finished",
        tool_calls=[
            ToolCall(
                name="terminal_finish",
                arguments='{"reason": "provider exact result", "paths": []}',
                tool_call_id="terminal-provider-exit",
            )
        ],
        token_usage=TokenUsage(input=10, answer=5),
    )
    cache_dir = tmp_path / "provider-exit-cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_agent = Agent(
        client=MockLLMClient([terminal_turn]),
        name="provider-terminal-agent",
        max_turns=1,
        tools=[FailingTeardownProvider()],
        finish_tool=terminal_tool,
        logger=RecordingLogger(),
    )

    with pytest.raises(RuntimeError, match="provider teardown failed after finish"):
        async with first_agent.session(resume=True) as session:
            await session.run("finish before provider teardown")

    resume_client = MockLLMClient([])
    resumed_agent = Agent(
        client=resume_client,
        name="provider-terminal-agent",
        max_turns=1,
        tools=[LocalCodeExecToolProvider()],
        finish_tool=terminal_tool,
        logger=RecordingLogger(),
    )
    async with resumed_agent.session(resume=True) as session:
        finish_params, _, _ = await session.run("finish before provider teardown")

    assert isinstance(finish_params, TerminalParams)
    assert finish_params.model_dump() == {"reason": "provider exact result", "paths": []}
    assert finish_executions == ["provider exact result"]
    assert resume_client.call_count == 0
    assert not CacheManager(cache_base_dir=cache_dir).list_caches()


async def test_agent_cache_identity_is_stable_for_input_order(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    first_input = tmp_path / "first.txt"
    second_input = tmp_path / "second.txt"
    first_input.write_text("first")
    second_input.write_text("second")

    first_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(content="cached turn", tool_calls=[], token_usage=TokenUsage()),
                RuntimeError("interrupt after the cached turn"),
            ]
        ),
        name="analyst",
        max_turns=2,
        tools=[LocalCodeExecToolProvider()],
    )
    with pytest.raises(RuntimeError, match="interrupt after the cached turn"):
        async with first_agent.session(
            input_files=[first_input, second_input],
            resume=True,
            clear_cache_on_success=False,
        ) as session:
            await session.run("analyze the inputs")

    finish_response = AssistantMessage(
        content="finish the resumed run",
        tool_calls=[
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments='{"reason": "done", "paths": []}',
                tool_call_id="finish",
            )
        ],
        token_usage=TokenUsage(),
    )
    second_client = MockLLMClient([finish_response])
    second_agent = Agent(
        client=second_client,
        name="analyst",
        max_turns=2,
        tools=[LocalCodeExecToolProvider()],
    )
    async with second_agent.session(
        input_files=[second_input, first_input],
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        finish_params, history, _ = await session.run("analyze the inputs")

    assistant_contents = [
        message.content for group in history for message in group if isinstance(message, AssistantMessage)
    ]
    assert finish_params is not None
    assert "cached turn" in assistant_contents
    assert second_client.call_count == 1


async def test_cache_identity_uses_uploaded_snapshot_when_source_changes(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    class MutateSourceAfterUploadProvider(LocalCodeExecToolProvider):
        async def upload_files(
            self,
            *paths: Path | str,
            source_env: CodeExecToolProvider | None = None,
            dest_dir: str | None = None,
        ) -> UploadFilesResult:
            result = await super().upload_files(*paths, source_env=source_env, dest_dir=dest_dir)
            input_file.write_text("SECOND-DATA")
            return result

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    input_file = tmp_path / "input.txt"
    input_file.write_text("FIRST-DATA")

    first_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(content="cached turn", tool_calls=[], token_usage=TokenUsage()),
                RuntimeError("interrupt after the cached turn"),
            ]
        ),
        name="reader",
        max_turns=2,
        tools=[MutateSourceAfterUploadProvider()],
    )
    with pytest.raises(RuntimeError, match="interrupt after the cached turn"):
        async with first_agent.session(
            input_files=input_file,
            resume=True,
            clear_cache_on_success=False,
        ) as session:
            await session.run("read the input")

    assert input_file.read_text() == "SECOND-DATA"
    input_file.write_text("FIRST-DATA")

    finish_response = AssistantMessage(
        content="finish the resumed run",
        tool_calls=[
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments='{"reason": "done", "paths": []}',
                tool_call_id="finish",
            )
        ],
        token_usage=TokenUsage(),
    )
    second_client = MockLLMClient([finish_response])
    second_agent = Agent(
        client=second_client,
        name="reader",
        max_turns=2,
        tools=[LocalCodeExecToolProvider()],
    )
    async with second_agent.session(
        input_files=input_file,
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        finish_params, history, _ = await session.run("read the input")

    assistant_contents = [
        message.content for group in history for message in group if isinstance(message, AssistantMessage)
    ]
    assert finish_params is not None
    assert "cached turn" in assistant_contents
    assert second_client.call_count == 1


async def test_cache_identity_includes_uploaded_skill_contents(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    skill_file = tmp_path / "skills" / "review" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)

    def write_skill(instruction: str) -> None:
        skill_file.write_text(
            f"---\nname: review\ndescription: Review an input carefully.\n---\n\n# Instructions\n\n{instruction}\n"
        )

    write_skill("V1-INSTRUCTION")
    first_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="read the skill",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments='{"cmd": "cat skills/review/SKILL.md"}',
                            tool_call_id="read-v1",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                RuntimeError("interrupt after reading V1"),
            ]
        ),
        name="skill-reader",
        max_turns=2,
        tools=[LocalCodeExecToolProvider()],
    )
    with pytest.raises(RuntimeError, match="interrupt after reading V1"):
        async with first_agent.session(
            skills_dir=skill_file.parents[1],
            resume=True,
            clear_cache_on_success=False,
        ) as session:
            await session.run("read the review skill")

    write_skill("V2-INSTRUCTION")
    second_client = MockLLMClient(
        [
            AssistantMessage(
                content="finish the run",
                tool_calls=[
                    ToolCall(
                        name=DEFAULT_FINISH_TOOL_NAME,
                        arguments='{"reason": "done", "paths": []}',
                        tool_call_id="finish",
                    ),
                ],
                token_usage=TokenUsage(),
            )
        ]
    )
    second_provider = LocalCodeExecToolProvider()
    second_agent = Agent(
        client=second_client,
        name="skill-reader",
        max_turns=2,
        tools=[second_provider],
    )
    async with second_agent.session(
        skills_dir=skill_file.parents[1],
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        finish_params, _history, _ = await session.run("read the review skill")
        observed_skill = await session.run_tool(
            ToolCall(
                name="code_exec",
                arguments='{"cmd": "cat skills/review/SKILL.md"}',
                tool_call_id="observe-v2",
            ),
            {},
        )

    assert finish_params is not None
    assert second_client.call_count == 1
    assert "V2-INSTRUCTION" in str(observed_skill.content)
    assert "V1-INSTRUCTION" not in str(observed_skill.content)


@pytest.mark.parametrize("share_parent_exec_env", [False, True])
async def test_subagent_cache_identity_includes_input_snapshot(
    tmp_path: Path,
    share_parent_exec_env: bool,
    monkeypatch: MonkeyPatch,
) -> None:
    input_file = tmp_path / "input.txt"
    worker_hashes = _record_task_hashes(monkeypatch, agent_name="worker")

    async def run_subagent(content: str) -> str:
        input_file.write_text(content)
        subagent = Agent(
            client=MockLLMClient(
                [AssistantMessage(content="input inspected", tool_calls=[], token_usage=TokenUsage())]
            ),
            name="worker",
            max_turns=1,
            tools=[LocalCodeExecToolProvider()],
            share_parent_exec_env=share_parent_exec_env,
        )
        parent = Agent(
            client=MockLLMClient([]),
            name="parent",
            tools=[LocalCodeExecToolProvider(), subagent.to_tool()],
        )
        async with parent.session(input_files=input_file, cache_on_interrupt=False) as session:
            result = await session.run_tool(
                ToolCall(
                    name="worker",
                    arguments='{"task": "inspect the input", "input_files": ["input.txt"]}',
                    tool_call_id="delegate",
                ),
                {},
            )

        assert result.success
        assert worker_hashes
        return worker_hashes[-1]

    first_hash = await run_subagent("first")
    second_hash = await run_subagent("second")

    assert first_hash != second_hash


async def test_shared_subagent_cache_identity_preserves_input_path_bindings(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    inputs_dir = tmp_path / "inputs"
    left_input = inputs_dir / "left" / "input.txt"
    right_input = inputs_dir / "right" / "input.txt"
    left_input.parent.mkdir(parents=True)
    right_input.parent.mkdir(parents=True)
    worker_hashes = _record_task_hashes(monkeypatch, agent_name="worker")

    async def run_subagent(left_content: str, right_content: str) -> str:
        left_input.write_text(left_content)
        right_input.write_text(right_content)
        subagent = Agent(
            client=MockLLMClient(
                [AssistantMessage(content="inputs inspected", tool_calls=[], token_usage=TokenUsage())]
            ),
            name="worker",
            max_turns=1,
            tools=[LocalCodeExecToolProvider()],
            share_parent_exec_env=True,
        )
        parent = Agent(
            client=MockLLMClient([]),
            name="parent",
            tools=[LocalCodeExecToolProvider(), subagent.to_tool()],
        )
        async with parent.session(input_files=inputs_dir, cache_on_interrupt=False) as session:
            result = await session.run_tool(
                ToolCall(
                    name="worker",
                    arguments=(
                        '{"task": "compare the inputs", '
                        '"input_files": ["inputs/left/input.txt", "inputs/right/input.txt"]}'
                    ),
                    tool_call_id="delegate",
                ),
                {},
            )

        assert result.success
        assert worker_hashes
        return worker_hashes[-1]

    first_hash = await run_subagent("LEFT", "RIGHT")
    swapped_hash = await run_subagent("RIGHT", "LEFT")

    assert first_hash != swapped_hash


async def test_resume_uses_the_newly_uploaded_input(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Changing an uploaded file starts from its new contents, not an older cached run."""
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    first_input = tmp_path / "first" / "input.txt"
    second_input = tmp_path / "second" / "input.txt"
    first_input.parent.mkdir()
    second_input.parent.mkdir()
    first_input.write_text("FIRST-DATA")
    second_input.write_text("SECOND-DATA")

    first_agent = Agent(
        client=MockLLMClient([AssistantMessage(content="not finished", tool_calls=[], token_usage=TokenUsage())]),
        name="reader-agent",
        max_turns=1,
        tools=[LocalCodeExecToolProvider()],
    )
    async with first_agent.session(
        input_files=first_input,
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        await session.run("read the input")

    second_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="reading",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "cat input.txt"}),
                            tool_call_id="read-input",
                        )
                    ],
                    token_usage=TokenUsage(),
                )
            ]
        ),
        name="reader-agent",
        max_turns=1,
        tools=[LocalCodeExecToolProvider()],
    )
    async with second_agent.session(
        input_files=second_input,
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        _finish, history, _metadata = await session.run("read the input")

    observed = next(
        message
        for group in history
        for message in group
        if isinstance(message, ToolMessage) and message.tool_call_id == "read-input"
    )
    assert "SECOND-DATA" in str(observed.content)
    assert "FIRST-DATA" not in str(observed.content)


@pytest.mark.parametrize(
    "provider_type",
    [LocalCodeExecToolProvider, RemoteSnapshotLocalCodeExecToolProvider],
)
async def test_resume_exactly_restores_a_cached_deletion(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    provider_type: type[LocalCodeExecToolProvider],
) -> None:
    """Fresh identity inputs do not overwrite a deletion accepted by the cached run."""
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    input_file = tmp_path / "input.txt"
    input_file.write_text("IDENTITY-SOURCE")
    provider_base = tmp_path / "provider-base"
    provider_base.mkdir()
    infrastructure_file = provider_base / "provider-infrastructure"
    infrastructure_file.write_text("untouched")

    first_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="delete the input",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "rm input.txt"}),
                            tool_call_id="delete-input",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                RuntimeError("interrupt after deleting input"),
            ]
        ),
        name="deleted-input-agent",
        max_turns=2,
        tools=[provider_type(temp_base_dir=provider_base)],
    )
    with pytest.raises(RuntimeError, match="interrupt after deleting input"):
        async with first_agent.session(
            input_files=input_file,
            resume=True,
            clear_cache_on_success=False,
        ) as session:
            await session.run("delete the input")

    second_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="verify the cached deletion",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "test ! -e input.txt"}),
                            tool_call_id="verify-deleted-input",
                        ),
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments=json.dumps({"reason": "input stayed deleted", "paths": []}),
                            tool_call_id="finish-deleted-input",
                        ),
                    ],
                    token_usage=TokenUsage(),
                )
            ]
        ),
        name="deleted-input-agent",
        max_turns=2,
        tools=[provider_type(temp_base_dir=provider_base)],
    )
    async with second_agent.session(
        input_files=input_file,
        resume=True,
        clear_cache_on_success=False,
    ) as session:
        _finish, history, _metadata = await session.run("delete the input")

    verification = next(
        message
        for group in history
        for message in group
        if isinstance(message, ToolMessage) and message.tool_call_id == "verify-deleted-input"
    )
    assert verification.success
    assert infrastructure_file.read_text() == "untouched"


async def test_remote_resume_preserves_an_empty_directory(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """A remote-style snapshot restores accepted directories as well as file bytes."""
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    provider_base = tmp_path / "provider-base"
    provider_base.mkdir()
    infrastructure_file = provider_base / "provider-infrastructure"
    infrastructure_file.write_text("untouched")

    first_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="create the empty directory",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "mkdir empty-dir"}),
                            tool_call_id="create-empty-directory",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                RuntimeError("interrupt after creating empty directory"),
            ]
        ),
        name="empty-directory-agent",
        max_turns=2,
        tools=[RemoteSnapshotLocalCodeExecToolProvider(temp_base_dir=provider_base)],
    )
    with pytest.raises(RuntimeError, match="interrupt after creating empty directory"):
        async with first_agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("create and preserve an empty directory")

    second_agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="verify the restored directory",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "test -d empty-dir"}),
                            tool_call_id="verify-empty-directory",
                        ),
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments=json.dumps({"reason": "empty directory restored", "paths": []}),
                            tool_call_id="finish-empty-directory",
                        ),
                    ],
                    token_usage=TokenUsage(),
                )
            ]
        ),
        name="empty-directory-agent",
        max_turns=2,
        tools=[RemoteSnapshotLocalCodeExecToolProvider(temp_base_dir=provider_base)],
    )
    async with second_agent.session(resume=True, clear_cache_on_success=False) as session:
        _finish, history, _metadata = await session.run("create and preserve an empty directory")

    assistant_contents = [
        message.content for group in history for message in group if isinstance(message, AssistantMessage)
    ]
    verification = next(
        message
        for group in history
        for message in group
        if isinstance(message, ToolMessage) and message.tool_call_id == "verify-empty-directory"
    )
    assert "create the empty directory" in assistant_contents
    assert verification.success
    assert infrastructure_file.read_text() == "untouched"


async def test_remote_cache_rejects_an_unsupported_snapshot_entry(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """An inexact remote snapshot fails without becoming the selected generation."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(cache_module, "DEFAULT_CACHE_DIR", cache_dir)
    agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="create an unsupported entry",
                    tool_calls=[
                        ToolCall(
                            name="code_exec",
                            arguments=json.dumps({"cmd": "ln -s target.txt unsupported-link"}),
                            tool_call_id="create-symlink",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                RuntimeError("interrupt after creating symlink"),
            ]
        ),
        name="unsupported-snapshot-agent",
        max_turns=2,
        tools=[RemoteSnapshotLocalCodeExecToolProvider()],
    )

    with pytest.raises(RuntimeError, match="interrupt after creating symlink") as exc_info:
        async with agent.session(resume=True, clear_cache_on_success=False) as session:
            await session.run("create a symlink")

    assert any("Managed snapshots do not support symbolic links" in note for note in exc_info.value.__notes__)
    assert CacheManager(cache_base_dir=cache_dir).list_caches() == []
