"""Behavioral tests for isolated agent sessions."""

import json
import logging
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from PIL import Image
from pydantic import BaseModel

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core.agent import Agent
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    LLMClient,
    SubAgentMetadata,
    SystemMessage,
    TokenUsage,
    Tool,
    ToolCall,
    ToolMessage,
    ToolProvider,
    ToolResult,
    UserMessage,
)
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider
from stirrup.tools.finish import SIMPLE_FINISH_TOOL, FinishParams
from stirrup.tools.view_image import ViewImageToolProvider
from stirrup.utils.logging import AgentLogger

from .agent_test_helpers import MockLLMClient, RecordingLogger


class ConcurrentPromptClient(LLMClient):
    """Finish two overlapping runs from the prompt visible to each call."""

    def __init__(self) -> None:
        self._arrived = {"first prompt": anyio.Event(), "second prompt": anyio.Event()}

    @property
    def model_slug(self) -> str:
        return "concurrent-prompt-model"

    @property
    def max_tokens(self) -> int:
        return 100_000

    @property
    def context_window_tokens(self) -> int:
        return 100_000

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        assert DEFAULT_FINISH_TOOL_NAME in tools
        prompt = next(
            str(message.content)
            for message in reversed(messages)
            if isinstance(message, UserMessage) and str(message.content) in self._arrived
        )
        self._arrived[prompt].set()
        other_prompt = "second prompt" if prompt == "first prompt" else "first prompt"
        await self._arrived[other_prompt].wait()
        return AssistantMessage(
            content=f"finishing {prompt}",
            tool_calls=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments=json.dumps({"reason": prompt, "paths": []}),
                    tool_call_id=f"finish-{prompt}",
                )
            ],
            token_usage=TokenUsage(input=10, answer=5),
        )


class ConcurrentFileClient(LLMClient):
    """Copy each overlapping session's input into its configured output."""

    def __init__(self) -> None:
        self._arrived = {"first file": anyio.Event(), "second file": anyio.Event()}

    @property
    def model_slug(self) -> str:
        return "concurrent-file-model"

    @property
    def max_tokens(self) -> int:
        return 100_000

    @property
    def context_window_tokens(self) -> int:
        return 100_000

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        del tools
        prompt = next(
            str(message.content)
            for message in reversed(messages)
            if isinstance(message, UserMessage) and str(message.content) in self._arrived
        )
        if not any(isinstance(message, ToolMessage) and message.name == "code_exec" for message in messages):
            self._arrived[prompt].set()
            other_prompt = "second file" if prompt == "first file" else "first file"
            await self._arrived[other_prompt].wait()
            return AssistantMessage(
                content=f"copying {prompt}",
                tool_calls=[
                    ToolCall(
                        name="code_exec",
                        arguments='{"cmd": "cp input.txt result.txt"}',
                        tool_call_id=f"copy-{prompt}",
                    )
                ],
                token_usage=TokenUsage(input=10, answer=5),
            )
        return AssistantMessage(
            content=f"finished {prompt}",
            tool_calls=[
                ToolCall(
                    name=DEFAULT_FINISH_TOOL_NAME,
                    arguments=json.dumps({"reason": prompt, "paths": ["result.txt"]}),
                    tool_call_id=f"finish-{prompt}",
                )
            ],
            token_usage=TokenUsage(input=10, answer=5),
        )


class NestedProviderSink:
    """Caller-owned observations shared intentionally by provider forks."""

    def __init__(self) -> None:
        self.next_owner = 0
        self.closed_owners: list[int] = []


class NestedLifecycleProvider(ToolProvider):
    """Custom provider demonstrating the explicit session-fork contract."""

    def __init__(self, sink: NestedProviderSink) -> None:
        self._sink = sink
        self._owner: int | None = None
        self._closed = False

    def fork_for_session(
        self,
        fork_provider: Callable[[ToolProvider], ToolProvider],
    ) -> "NestedLifecycleProvider":
        del fork_provider
        return type(self)(self._sink)

    async def __aenter__(self) -> Tool:
        self._sink.next_owner += 1
        owner = self._sink.next_owner
        self._owner = owner
        self._closed = False

        def inspect_resource(_params: BaseModel) -> ToolResult:
            return ToolResult(content=str(owner), success=self._owner == owner and not self._closed)

        return Tool(
            name="inspect_resource",
            description="Inspect this session's nested resource",
            executor=inspect_resource,
        )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        del exc_type, exc_val, exc_tb
        if self._owner is not None:
            self._sink.closed_owners.append(self._owner)
        self._closed = True


class ProviderLifecycleSink:
    """Observe provider ownership without sharing provider runtime state."""

    def __init__(self) -> None:
        self.forked: list[str] = []
        self.entered: list[str] = []
        self.exited: list[str] = []
        self.linked_reads: list[tuple[str, str]] = []


class CountingLocalCodeExecToolProvider(LocalCodeExecToolProvider):
    """Local provider that records which configured owner creates resources."""

    def __init__(self, owner: str, sink: ProviderLifecycleSink) -> None:
        super().__init__()
        self._owner = owner
        self._sink = sink

    def fork_for_session(
        self,
        fork_provider: Callable[[ToolProvider], ToolProvider],
    ) -> "CountingLocalCodeExecToolProvider":
        del fork_provider
        self._sink.forked.append(self._owner)
        return type(self)(self._owner, self._sink)

    async def __aenter__(self) -> Tool:
        self._sink.entered.append(self._owner)
        return await super().__aenter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self._sink.exited.append(self._owner)
        await super().__aexit__(exc_type, exc_val, exc_tb)


class LinkedExecProvider(ToolProvider):
    """Provider whose session fork must retain the resolved execution provider."""

    def __init__(
        self,
        exec_env: CountingLocalCodeExecToolProvider,
        sink: ProviderLifecycleSink,
        *,
        path: str,
    ) -> None:
        self._exec_env = exec_env
        self._sink = sink
        self._path = path

    def fork_for_session(
        self,
        fork_provider: Callable[[ToolProvider], ToolProvider],
    ) -> "LinkedExecProvider":
        exec_env = fork_provider(self._exec_env)
        if not isinstance(exec_env, CountingLocalCodeExecToolProvider):
            raise TypeError("LinkedExecProvider requires its counting execution provider")
        return type(self)(exec_env, self._sink, path=self._path)

    async def __aenter__(self) -> Tool:
        async def read_linked_file(_params: BaseModel) -> ToolResult:
            content = (await self._exec_env.read_file_bytes(self._path)).decode()
            self._sink.linked_reads.append((self._exec_env._owner, content))  # noqa: SLF001
            return ToolResult(content=content)

        return Tool(
            name="read_linked_file",
            description="Read a file through the linked execution provider",
            executor=read_linked_file,  # ty: ignore[invalid-argument-type]
        )


def _write_skill(skills_dir: Path, name: str, description: str) -> None:
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n")


def _finish_response(reason: str, tool_call_id: str) -> AssistantMessage:
    return AssistantMessage(
        content=f"finished: {reason}",
        tool_calls=[
            ToolCall(
                name=DEFAULT_FINISH_TOOL_NAME,
                arguments=json.dumps({"reason": reason, "paths": []}),
                tool_call_id=tool_call_id,
            )
        ],
        token_usage=TokenUsage(),
    )


async def test_concurrent_sessions_keep_prompts_histories_and_results_isolated() -> None:
    """Overlapping runs on one Agent see only their own conversation and result."""
    agent = Agent(
        client=ConcurrentPromptClient(),
        name="shared-agent",
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    results: dict[str, tuple[FinishParams | None, list[list[ChatMessage]]]] = {}

    async def run_prompt(prompt: str) -> None:
        async with agent.session(cache_on_interrupt=False) as session:
            finish_params, history, _ = await session.run(prompt)
            results[prompt] = finish_params, history

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_prompt, "first prompt")
        task_group.start_soon(run_prompt, "second prompt")

    for prompt, other_prompt in (("first prompt", "second prompt"), ("second prompt", "first prompt")):
        finish_params, history = results[prompt]
        assert finish_params is not None
        assert finish_params.reason == prompt
        contents = [str(message.content) for turn in history for message in turn]
        assert prompt in contents
        assert other_prompt not in contents


async def test_default_logger_sessions_preserve_application_root_handlers() -> None:
    """Forking overlapping sessions does not reconfigure application logging."""
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    records: list[logging.LogRecord] = []

    class RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    try:
        agent = Agent(client=MockLLMClient([]), name="logging-agent", tools=[])
        sentinel = RecordingHandler()
        root_logger.addHandler(sentinel)
        configured_handlers = tuple(root_logger.handlers)
        configured_level = root_logger.level

        async with agent.session(cache_on_interrupt=False), agent.session(cache_on_interrupt=False):
            pass

        logging.getLogger("test.application").warning("application handler remains active")

        assert tuple(root_logger.handlers) == configured_handlers
        assert root_logger.level == configured_level
        assert [record.getMessage() for record in records] == ["application handler remains active"]
    finally:
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)


def test_agent_logger_subclasses_must_define_session_fork() -> None:
    """A custom logger cannot silently lose subclass configuration in a session."""

    class TaggedLogger(AgentLogger):
        def __init__(self, tag: str) -> None:
            self.tag = tag
            super().__init__(show_spinner=False)

    agent = Agent(
        client=MockLLMClient([]),
        name="tagged-logger-agent",
        tools=[],
        logger=TaggedLogger("application-log"),
    )

    with pytest.raises(NotImplementedError, match=r"TaggedLogger.*fork_for_session"):
        agent.session(cache_on_interrupt=False)


async def test_agent_run_without_session_keeps_provider_free_usage() -> None:
    """Static-tool agents can still be run directly without session state."""
    agent = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="done",
                    tool_calls=[
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments='{"reason": "direct", "paths": []}',
                            tool_call_id="direct-finish",
                        )
                    ],
                    token_usage=TokenUsage(input=5, answer=2),
                )
            ]
        ),
        name="direct-agent",
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    finish_params, history, _ = await agent.run("run directly")

    assert finish_params is not None
    assert finish_params.reason == "direct"
    assert any(str(message.content) == "run directly" for turn in history for message in turn)


async def test_custom_logger_remains_observable_across_concurrent_sessions() -> None:
    """Logger event sinks aggregate while per-session task labels stay isolated."""
    recording_logger = RecordingLogger()
    agent = Agent(
        client=ConcurrentPromptClient(),
        name="logged-agent",
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
        logger=recording_logger,
    )

    async def run_prompt(prompt: str) -> None:
        async with agent.session(cache_on_interrupt=False) as session:
            await session.run(prompt)

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_prompt, "first prompt")
        task_group.start_soon(run_prompt, "second prompt")

    assert sorted(event for event in recording_logger.events if event[0].startswith("task:")) == [
        ("task:first prompt", "first prompt"),
        ("task:second prompt", "second prompt"),
    ]
    assert sorted(event for event in recording_logger.events if event[0].startswith("finish:")) == [
        ("finish:first prompt", "first prompt"),
        ("finish:second prompt", "second prompt"),
    ]


async def test_custom_provider_forks_nested_resources_for_concurrent_sessions() -> None:
    """One session cannot replace or close another provider's nested resource."""
    sink = NestedProviderSink()
    agent = Agent(
        client=MockLLMClient([]),
        name="custom-provider-agent",
        tools=[NestedLifecycleProvider(sink)],
    )
    second_entered = anyio.Event()
    first_exited = anyio.Event()
    second_result: ToolMessage | None = None

    async def first_session() -> None:
        async with agent.session(cache_on_interrupt=False):
            await second_entered.wait()
        first_exited.set()

    async def second_session() -> None:
        nonlocal second_result
        async with agent.session(cache_on_interrupt=False) as session:
            second_entered.set()
            await first_exited.wait()
            second_result = await session.run_tool(
                ToolCall(
                    name="inspect_resource",
                    arguments="{}",
                    tool_call_id="inspect-second-resource",
                ),
                {},
            )

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(first_session)
        task_group.start_soon(second_session)

    assert second_result is not None
    assert second_result.success
    assert sorted(sink.closed_owners) == [1, 2]


async def test_agent_can_be_reused_for_sequential_provider_sessions() -> None:
    """Each sequential session receives a fresh, working provider lifecycle."""
    agent = Agent(
        client=MockLLMClient([]),
        name="reusable-agent",
        tools=[LocalCodeExecToolProvider()],
    )

    for marker in ("FIRST", "SECOND"):
        async with agent.session(cache_on_interrupt=False) as session:
            result = await session.run_tool(
                ToolCall(
                    name="code_exec",
                    arguments=json.dumps({"cmd": f"printf {marker}"}),
                    tool_call_id=f"write-{marker}",
                ),
                {},
            )

        assert result.success
        assert marker in str(result.content)


async def test_nested_base_agent_session_restores_outer_provider_graph() -> None:
    """Exiting a nested base-agent session leaves the outer session usable."""
    exec_env = LocalCodeExecToolProvider()
    agent = Agent(
        client=MockLLMClient([]),
        name="nested-agent",
        tools=[exec_env, ViewImageToolProvider(exec_env)],
    )

    async with agent.session(cache_on_interrupt=False) as outer:
        async with agent.session(cache_on_interrupt=False):
            pass
        result = await outer.run_tool(
            ToolCall(name="code_exec", arguments='{"cmd": "printf OUTER"}', tool_call_id="outer-command"),
            {},
        )

    assert result.success
    assert "OUTER" in str(result.content)


async def test_nested_root_session_does_not_inherit_outer_skills(tmp_path: Path) -> None:
    """An independent nested Agent sees only skills configured for its own session."""
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "outer_only", "Visible only to the outer agent.")
    inner_client = MockLLMClient([_finish_response("independent", "finish-inner-root")])
    outer = Agent(
        client=MockLLMClient([]),
        name="outer-root",
        tools=[LocalCodeExecToolProvider()],
    )
    inner = Agent(
        client=inner_client,
        name="inner-root",
        tools=[LocalCodeExecToolProvider()],
        finish_tool=SIMPLE_FINISH_TOOL,
    )

    async with (
        outer.session(skills_dir=skills_dir, cache_on_interrupt=False),
        inner.session(cache_on_interrupt=False) as session,
    ):
        finish_params, _, _ = await session.run("work independently")

    assert finish_params is not None
    assert finish_params.reason == "independent"
    system_prompts = [message for message in inner_client.messages_seen[0] if isinstance(message, SystemMessage)]
    assert system_prompts
    assert all("outer_only" not in str(message.content) for message in system_prompts)


async def test_subagent_inherits_parent_skills(tmp_path: Path) -> None:
    """A true subagent call retains the parent session's available skills."""
    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "shared_skill", "Available to delegated work.")
    child_client = MockLLMClient([_finish_response("inherited", "finish-skilled-child")])
    child = Agent(
        client=child_client,
        name="skill_child",
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    parent = Agent(
        client=MockLLMClient([]),
        name="skill-parent",
        tools=[child.to_tool()],
    )

    async with parent.session(skills_dir=skills_dir, cache_on_interrupt=False) as session:
        result = await session.run_tool(
            ToolCall(
                name="skill_child",
                arguments='{"task": "use the available skill"}',
                tool_call_id="delegate-skilled-child",
            ),
            {},
        )

    assert result.success
    system_prompts = [message for message in child_client.messages_seen[0] if isinstance(message, SystemMessage)]
    assert any("shared_skill" in str(message.content) for message in system_prompts)


async def test_concurrent_sessions_keep_inputs_and_outputs_isolated(tmp_path: Path) -> None:
    """Overlapping sessions copy only their own input to their own output directory."""
    agent = Agent(
        client=ConcurrentFileClient(),
        name="file-agent",
        max_turns=2,
        tools=[LocalCodeExecToolProvider()],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    inputs: dict[str, Path] = {}
    outputs: dict[str, Path] = {}
    for prompt, content in (("first file", "FIRST-DATA"), ("second file", "SECOND-DATA")):
        input_path = tmp_path / prompt / "input.txt"
        input_path.parent.mkdir()
        input_path.write_text(content)
        inputs[prompt] = input_path
        outputs[prompt] = tmp_path / f"{prompt}-output"

    async def run_prompt(prompt: str) -> None:
        async with agent.session(
            input_files=inputs[prompt],
            output_dir=outputs[prompt],
            cache_on_interrupt=False,
        ) as session:
            finish_params, history, _ = await session.run(prompt)
            assert finish_params is not None
            assert finish_params.reason == prompt
            contents = [str(message.content) for turn in history for message in turn]
            assert prompt in contents

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(run_prompt, "first file")
        task_group.start_soon(run_prompt, "second file")

    assert (outputs["first file"] / "result.txt").read_text() == "FIRST-DATA"
    assert (outputs["second file"] / "result.txt").read_text() == "SECOND-DATA"


async def test_concurrent_calls_to_one_subagent_keep_results_isolated() -> None:
    """A subagent Tool can safely overlap invocations of its captured Agent."""
    subagent = Agent(
        client=ConcurrentPromptClient(),
        name="worker",
        tools=[],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    parent = Agent(
        client=MockLLMClient([]),
        name="parent",
        tools=[subagent.to_tool()],
    )
    results: dict[str, ToolMessage] = {}

    async with parent.session(cache_on_interrupt=False) as session:

        async def call_subagent(prompt: str) -> None:
            results[prompt] = await session.run_tool(
                ToolCall(
                    name="worker",
                    arguments=json.dumps({"task": prompt}),
                    tool_call_id=f"delegate-{prompt}",
                ),
                {},
            )

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(call_subagent, "first prompt")
            task_group.start_soon(call_subagent, "second prompt")

    for prompt, other_prompt in (("first prompt", "second prompt"), ("second prompt", "first prompt")):
        result = results[prompt]
        assert result.success
        assert prompt in str(result.content)
        assert other_prompt not in str(result.content)


async def test_shared_subagent_resolves_explicit_provider_graph_to_parent_exec(tmp_path: Path) -> None:
    """A shared child borrows the full parent exec graph without owning a child fork."""
    pixel_path = tmp_path / "pixel.png"
    Image.new("RGB", (1, 1), color=(255, 0, 0)).save(pixel_path)
    marker_path = tmp_path / "marker.txt"
    marker_path.write_text("PARENT")

    sink = ProviderLifecycleSink()
    child_exec = CountingLocalCodeExecToolProvider("child", sink)
    child = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="inspect the shared image",
                    tool_calls=[
                        ToolCall(
                            name="view_image",
                            arguments='{"path": "pixel.png"}',
                            tool_call_id="view-shared-image",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                AssistantMessage(
                    content="read through the linked provider",
                    tool_calls=[
                        ToolCall(
                            name="read_linked_file",
                            arguments="{}",
                            tool_call_id="read-shared-marker",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                AssistantMessage(
                    content="shared graph worked",
                    tool_calls=[
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments='{"reason": "shared graph worked", "paths": []}',
                            tool_call_id="finish-shared-child",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
            ]
        ),
        name="shared_worker",
        max_turns=3,
        tools=[
            child_exec,
            ViewImageToolProvider(child_exec),
            LinkedExecProvider(child_exec, sink, path="marker.txt"),
        ],
        share_parent_exec_env=True,
    )
    parent = Agent(
        client=MockLLMClient([]),
        name="shared_parent",
        tools=[CountingLocalCodeExecToolProvider("parent", sink), child.to_tool()],
    )
    run_metadata: dict[str, list[Any]] = {}

    async with parent.session(
        input_files=[pixel_path, marker_path],
        cache_on_interrupt=False,
    ) as session:
        child_result = await session.run_tool(
            ToolCall(
                name="shared_worker",
                arguments='{"task": "inspect shared resources"}',
                tool_call_id="delegate-shared-child",
            ),
            run_metadata,
        )
        parent_result = await session.run_tool(
            ToolCall(
                name="code_exec",
                arguments='{"cmd": "printf PARENT-STILL"}',
                tool_call_id="parent-after-shared-child",
            ),
            {},
        )

        assert child_result.success
        assert parent_result.success
        assert "PARENT-STILL" in str(parent_result.content)
        assert sink.forked == ["parent"]
        assert sink.entered == ["parent"]
        assert sink.exited == []

    child_metadata = run_metadata["shared_worker"][0]
    assert isinstance(child_metadata, SubAgentMetadata)
    child_tool_names = [
        message.name
        for group in child_metadata.message_history
        for message in group
        if isinstance(message, ToolMessage)
    ]
    assert child_tool_names == ["view_image", "read_linked_file", DEFAULT_FINISH_TOOL_NAME]
    assert sink.linked_reads == [("parent", "PARENT")]
    assert sink.exited == ["parent"]


async def test_non_shared_subagent_keeps_its_explicit_provider_graph(tmp_path: Path) -> None:
    """A non-shared child still enters, links, and closes its own execution fork."""
    marker_path = tmp_path / "child-marker.txt"
    marker_path.write_text("CHILD")

    sink = ProviderLifecycleSink()
    child_exec = CountingLocalCodeExecToolProvider("child", sink)
    child = Agent(
        client=MockLLMClient(
            [
                AssistantMessage(
                    content="read through the child provider",
                    tool_calls=[
                        ToolCall(
                            name="read_linked_file",
                            arguments="{}",
                            tool_call_id="read-child-marker",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
                AssistantMessage(
                    content="child graph worked",
                    tool_calls=[
                        ToolCall(
                            name=DEFAULT_FINISH_TOOL_NAME,
                            arguments='{"reason": "child graph worked", "paths": []}',
                            tool_call_id="finish-non-shared-child",
                        )
                    ],
                    token_usage=TokenUsage(),
                ),
            ]
        ),
        name="isolated_worker",
        max_turns=2,
        tools=[
            child_exec,
            ViewImageToolProvider(child_exec),
            LinkedExecProvider(child_exec, sink, path="child-marker.txt"),
        ],
        share_parent_exec_env=False,
    )
    parent = Agent(
        client=MockLLMClient([]),
        name="isolated_parent",
        tools=[CountingLocalCodeExecToolProvider("parent", sink), child.to_tool()],
    )

    async with parent.session(input_files=marker_path, cache_on_interrupt=False) as session:
        child_result = await session.run_tool(
            ToolCall(
                name="isolated_worker",
                arguments='{"task": "inspect child resources", "input_files": ["child-marker.txt"]}',
                tool_call_id="delegate-non-shared-child",
            ),
            {},
        )
        parent_result = await session.run_tool(
            ToolCall(
                name="code_exec",
                arguments='{"cmd": "printf PARENT-STILL"}',
                tool_call_id="parent-after-non-shared-child",
            ),
            {},
        )

        assert child_result.success
        assert parent_result.success
        assert "PARENT-STILL" in str(parent_result.content)
        assert sink.forked == ["parent", "child"]
        assert sink.entered == ["parent", "child"]
        assert sink.exited == ["child"]

    assert sink.linked_reads == [("child", "CHILD")]
    assert sink.exited == ["child", "parent"]


async def test_overlapping_sessions_restore_the_process_signal_handler() -> None:
    """Out-of-order session exits do not leave another session's handler installed."""
    agent = Agent(client=MockLLMClient([]), name="signal-agent", tools=[])
    first_entered = anyio.Event()
    second_entered = anyio.Event()
    first_exited = anyio.Event()
    original_handler = signal.getsignal(signal.SIGINT)
    installed_handler: object | None = None

    async def first_session() -> None:
        nonlocal installed_handler
        async with agent.session():
            installed_handler = signal.getsignal(signal.SIGINT)
            first_entered.set()
            await second_entered.wait()
        first_exited.set()

    async def second_session() -> None:
        await first_entered.wait()
        async with agent.session():
            second_entered.set()
            await first_exited.wait()
            assert signal.getsignal(signal.SIGINT) is installed_handler

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(first_session)
        task_group.start_soon(second_session)

    assert signal.getsignal(signal.SIGINT) is original_handler
