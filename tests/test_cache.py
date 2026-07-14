"""Durable cache identity, generation, locking, and restore behavior."""

import builtins
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from pytest import MonkeyPatch

from stirrup.constants import DEFAULT_FINISH_TOOL_NAME
from stirrup.core import cache as cache_module
from stirrup.core.cache import CacheManager, CacheState, compute_task_hash
from stirrup.core.models import (
    AssistantMessage,
    SubAgentMetadata,
    SummaryMessage,
    TokenUsage,
    ToolCall,
    ToolUseCountMetadata,
    TurnWarningMessage,
    UserMessage,
    aggregate_metadata,
)


class CustomCountMetadata(BaseModel):
    """Application-owned metadata that the cache intentionally restores as a dictionary."""

    count: int

    def __add__(self, other: "CustomCountMetadata") -> "CustomCountMetadata":
        return type(self)(count=self.count + other.count)


class AppHealthMetadata(BaseModel):
    """Application metadata whose aggregation cannot be inferred from dictionary values."""

    healthy: bool

    def __add__(self, other: "AppHealthMetadata") -> "AppHealthMetadata":
        return type(self)(healthy=self.healthy and other.healthy)


class OtherHealthMetadata(BaseModel):
    healthy: bool

    def __add__(self, other: "OtherHealthMetadata") -> "OtherHealthMetadata":
        return type(self)(healthy=self.healthy and other.healthy)


def test_cache_info_reports_accepted_assistant_turns(tmp_path: Path) -> None:
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    manager.save_state(
        "task",
        CacheState(
            msgs=[
                UserMessage(content="current prompt"),
                AssistantMessage(content="current turn", tool_calls=[], token_usage=TokenUsage()),
            ],
            full_msg_history=[
                [
                    UserMessage(content="earlier prompt"),
                    AssistantMessage(content="earlier turn", tool_calls=[], token_usage=TokenUsage()),
                ]
            ],
            task_hash="task",
        ),
    )

    info = manager.get_cache_info("task")

    assert info is not None
    assert info["turn"] == 2


def test_cache_state_preserves_run_metadata_by_turn() -> None:
    state = CacheState(
        msgs=[UserMessage(content="Test task")],
        full_msg_history=[],
        run_metadata_by_turn={"assistant-id": {"marker": [{"value": "kept"}]}},
        task_hash="task",
    )

    data = state.to_dict()
    restored = CacheState.from_dict(data)

    assert "run_metadata" not in data
    assert restored.run_metadata_by_turn == {"assistant-id": {"marker": [{"value": "kept"}]}}


def test_cache_preserves_nested_subagent_metadata_aggregation(tmp_path: Path) -> None:
    """Cached child metadata aggregates exactly like metadata from live subagent calls."""
    cached_child = SubAgentMetadata(
        message_history=[[UserMessage(content="cached child run")]],
        run_metadata={
            "code_exec": [ToolUseCountMetadata(num_uses=1)],
            "custom": [CustomCountMetadata(count=4)],
            "health": [AppHealthMetadata(healthy=True)],
            "token_usage": [TokenUsage(input=2, answer=1)],
        },
    )
    live_child = SubAgentMetadata(
        message_history=[[UserMessage(content="live child run")]],
        run_metadata={
            "code_exec": [ToolUseCountMetadata(num_uses=2)],
            "custom": [CustomCountMetadata(count=6)],
            "health": [AppHealthMetadata(healthy=False)],
            "token_usage": [TokenUsage(input=3, answer=4)],
        },
    )
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    manager.save_state(
        "subagent-metadata",
        CacheState(
            msgs=[UserMessage(content="parent run")],
            full_msg_history=[],
            run_metadata_by_turn={"turn": {"worker": [cached_child]}},
            task_hash="subagent-metadata",
        ),
    )

    restored = manager.load_state("subagent-metadata")
    assert restored is not None
    restored_child = restored.run_metadata_by_turn["turn"]["worker"][0]

    assert aggregate_metadata({"worker": [restored_child]}) == aggregate_metadata({"worker": [cached_child]})
    assert aggregate_metadata({"worker": [restored_child, live_child]}) == {
        "worker": {
            "code_exec": {"num_uses": 3},
            "custom": {"count": 10},
            "health": {"healthy": False},
            "token_usage": {"input": 5, "answer": 5, "reasoning": 0},
        },
        "token_usage": [{"input": 5, "answer": 5, "reasoning": 0}],
    }
    with pytest.raises(TypeError, match="Cached metadata does not match live model AppHealthMetadata"):
        aggregate_metadata({"health": [{"status": "unknown"}, AppHealthMetadata(healthy=True)]})


def test_cache_preserves_custom_metadata_aggregation_without_a_live_exemplar(tmp_path: Path) -> None:
    """Two cached application values retain their model-defined aggregation semantics."""
    live_metadata = [AppHealthMetadata(healthy=True), AppHealthMetadata(healthy=True)]
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    manager.save_state(
        "custom-metadata",
        CacheState(
            msgs=[UserMessage(content="check service health")],
            full_msg_history=[],
            run_metadata_by_turn={"turn": {"health": live_metadata}},
            task_hash="custom-metadata",
        ),
    )

    restored = manager.load_state("custom-metadata")
    assert restored is not None

    assert aggregate_metadata(restored.run_metadata_by_turn["turn"]) == aggregate_metadata({"health": live_metadata})
    cached_health = restored.run_metadata_by_turn["turn"]["health"][0]
    with pytest.raises(TypeError, match="multiple live model types"):
        aggregate_metadata({"health": [cached_health, OtherHealthMetadata(healthy=True)]})


def test_cache_never_imports_application_metadata_types(monkeypatch: MonkeyPatch) -> None:
    """An unavailable cached model remains inert and cannot trigger an import."""
    state = CacheState(
        msgs=[UserMessage(content="check service health")],
        full_msg_history=[],
        run_metadata_by_turn={"turn": {"health": [AppHealthMetadata(healthy=True)]}},
        task_hash="unavailable-metadata",
    ).to_dict()
    envelope = state["run_metadata_by_turn"]["turn"]["health"][0]
    missing_module = "stirrup_unavailable_metadata_probe"
    envelope["value"]["module"] = missing_module
    original_import = builtins.__import__
    attempted_imports: list[str] = []

    def guarded_import(
        name: str,
        global_vars: dict[str, object] | None = None,
        local_vars: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == missing_module:
            attempted_imports.append(name)
            raise AssertionError("cache attempted to import an application metadata module")
        return original_import(name, global_vars, local_vars, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    restored = CacheState.from_dict(state)
    unresolved = restored.run_metadata_by_turn["turn"]["health"][0]

    assert attempted_imports == []
    assert aggregate_metadata({"health": [unresolved]}) == {"health": {"healthy": True}}
    with pytest.raises(TypeError, match="Cannot aggregate unresolved cached metadata types"):
        aggregate_metadata({"health": [unresolved, unresolved]})


def test_cache_state_preserves_terminal_and_pending_boundaries() -> None:
    terminal = CacheState(
        msgs=[UserMessage(content="done")],
        full_msg_history=[],
        task_hash="terminal-task",
        finish_tool_name="finish",
        finish_params={"reason": "done", "paths": []},
    )
    restored_terminal = CacheState.from_dict(terminal.to_dict())
    assert restored_terminal.finish_tool_name == "finish"
    assert restored_terminal.finish_params == {"reason": "done", "paths": []}

    pending_call = ToolCall(name="write", arguments='{"value": 1}', tool_call_id="pending-call")
    pending = CacheState(
        msgs=[UserMessage(content="working")],
        full_msg_history=[],
        task_hash="pending-task",
        pending_assistant_id="assistant-id",
        pending_tool_calls=[pending_call],
    )
    restored_pending = CacheState.from_dict(pending.to_dict())
    assert restored_pending.pending_assistant_id == "assistant-id"
    assert restored_pending.pending_tool_calls == [pending_call]


def test_cache_state_preserves_special_user_message_types() -> None:
    state = CacheState(
        msgs=[
            SummaryMessage(content="Summary"),
            TurnWarningMessage(content="One turn left"),
            UserMessage(content="Regular user message"),
        ],
        full_msg_history=[],
        run_metadata_by_turn={},
        task_hash="task",
    )

    restored = CacheState.from_dict(state.to_dict())

    assert isinstance(restored.msgs[0], SummaryMessage)
    assert isinstance(restored.msgs[1], TurnWarningMessage)
    assert type(restored.msgs[2]) is UserMessage


def test_cache_identity_changes_when_same_path_content_changes() -> None:
    cache_file_identity = cache_module.CacheFileIdentity
    first_hash = compute_task_hash(
        "analyze the input",
        agent_name="analyst",
        model_slug="test-model",
        system_prompt="Be precise.",
        tool_names=["code_exec"],
        finish_tool_names=[DEFAULT_FINISH_TOOL_NAME],
        input_files=[cache_file_identity.from_content("input.txt", b"first")],
    )

    second_hash = compute_task_hash(
        "analyze the input",
        agent_name="analyst",
        model_slug="test-model",
        system_prompt="Be precise.",
        tool_names=["code_exec"],
        finish_tool_names=[DEFAULT_FINISH_TOOL_NAME],
        input_files=[cache_file_identity.from_content("input.txt", b"second")],
    )

    assert first_hash != second_hash


def test_cache_identity_is_stable_for_input_and_tool_order() -> None:
    cache_file_identity = cache_module.CacheFileIdentity
    first_input = cache_file_identity.from_content("first/a.txt", b"alpha")
    second_input = cache_file_identity.from_content("second/b.txt", b"beta")

    first_hash = compute_task_hash(
        [UserMessage(content="analyze the inputs")],
        agent_name="analyst",
        model_slug="test-model",
        system_prompt=None,
        tool_names=["web_fetch", "code_exec"],
        finish_tool_names=["finish_with_report", DEFAULT_FINISH_TOOL_NAME],
        input_files=[first_input, second_input],
    )
    second_hash = compute_task_hash(
        [UserMessage(content="analyze the inputs")],
        agent_name="analyst",
        model_slug="test-model",
        system_prompt=None,
        tool_names=["code_exec", "web_fetch"],
        finish_tool_names=[DEFAULT_FINISH_TOOL_NAME, "finish_with_report"],
        input_files=[second_input, first_input],
    )

    assert first_hash == second_hash


def test_cache_identity_changes_with_agent_configuration() -> None:
    def task_hash(
        *,
        agent_name: str = "analyst",
        model_slug: str = "test-model",
        system_prompt: str = "Be precise.",
        tool_names: tuple[str, ...] = ("code_exec",),
        finish_tool_names: tuple[str, ...] = (DEFAULT_FINISH_TOOL_NAME,),
    ) -> str:
        return compute_task_hash(
            "analyze the input",
            agent_name=agent_name,
            model_slug=model_slug,
            system_prompt=system_prompt,
            tool_names=tool_names,
            finish_tool_names=finish_tool_names,
        )

    baseline_hash = task_hash()
    changed_hashes = [
        task_hash(agent_name="reviewer"),
        task_hash(model_slug="different-model"),
        task_hash(system_prompt="Be concise."),
        task_hash(tool_names=("code_exec", "web_fetch")),
        task_hash(finish_tool_names=("finish_with_report",)),
    ]

    assert all(changed_hash != baseline_hash for changed_hash in changed_hashes)


@pytest.mark.parametrize("identity_version", [None, 1])
def test_cache_manager_rejects_selected_generation_with_incompatible_identity(
    tmp_path: Path,
    identity_version: int | None,
) -> None:
    task_hash = "task-hash"
    manager = CacheManager(cache_base_dir=tmp_path)
    state = CacheState(
        msgs=[UserMessage(content="Test task")],
        full_msg_history=[],
        task_hash=task_hash,
    )
    manager.save_state(task_hash, state)

    current = json.loads((tmp_path / task_hash / "current.json").read_text())
    state_file = tmp_path / task_hash / "generations" / current["generation"] / "state.json"
    state_data = json.loads(state_file.read_text())
    if identity_version is None:
        state_data.pop("identity_version")
    else:
        state_data["identity_version"] = identity_version
    state_file.write_text(json.dumps(state_data))

    assert manager.load_state(task_hash) is None


def test_cache_manager_rejects_non_v2_generation_manifest(tmp_path: Path) -> None:
    task_hash = "task-hash"
    manager = CacheManager(cache_base_dir=tmp_path)
    manager.save_state(
        task_hash,
        CacheState(msgs=[UserMessage(content="Test task")], full_msg_history=[], task_hash=task_hash),
    )
    manifest_path = tmp_path / task_hash / "current.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cache_layout_version"] = 1
    manifest_path.write_text(json.dumps(manifest))

    assert manager.load_state(task_hash) is None


def test_cache_manager_rejects_mismatched_save_without_replacing_valid_generation(tmp_path: Path) -> None:
    requested_hash = "requested-hash"
    manager = CacheManager(cache_base_dir=tmp_path)
    valid_files = tmp_path / "valid-files"
    valid_files.mkdir()
    (valid_files / "marker.txt").write_text("valid-files")
    manager.save_state(
        requested_hash,
        CacheState(msgs=[UserMessage(content="valid-state")], full_msg_history=[], task_hash=requested_hash),
        valid_files,
    )
    cache_dir = tmp_path / requested_hash
    current_before = (cache_dir / "current.json").read_bytes()
    generations_before = sorted(path.name for path in (cache_dir / "generations").iterdir())

    with pytest.raises(ValueError, match="does not match requested task hash"):
        manager.save_state(
            requested_hash,
            CacheState(
                msgs=[UserMessage(content="invalid-state")],
                full_msg_history=[],
                task_hash="different-hash",
            ),
        )

    assert (cache_dir / "current.json").read_bytes() == current_before
    assert sorted(path.name for path in (cache_dir / "generations").iterdir()) == generations_before
    restored_files = tmp_path / "restored-files"
    loaded = manager.load_state(requested_hash, restore_files_to=restored_files)
    assert loaded is not None
    assert loaded.msgs == [UserMessage(content="valid-state")]
    assert (restored_files / "marker.txt").read_text() == "valid-files"


@pytest.mark.parametrize("failure_phase", ["state-write", "file-copy", "pointer-switch"])
def test_cache_generation_failure_keeps_prior_state_and_files(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    failure_phase: str,
) -> None:
    task_hash = "atomic-generation"
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    old_files = tmp_path / "old-files"
    new_files = tmp_path / "new-files"
    old_files.mkdir()
    new_files.mkdir()
    (old_files / "marker.txt").write_text("old-files")
    (new_files / "marker.txt").write_text("new-files")
    old_state = CacheState(
        msgs=[UserMessage(content="old-state")],
        full_msg_history=[],
        task_hash=task_hash,
    )
    new_state = CacheState(
        msgs=[UserMessage(content="new-state")],
        full_msg_history=[],
        task_hash=task_hash,
    )
    manager.save_state(task_hash, old_state, old_files)

    original_write = manager._write_json_file  # noqa: SLF001
    original_copytree = cache_module.shutil.copytree

    def failing_write(path: Path, data: dict[str, Any]) -> None:
        if failure_phase == "state-write" and path.name == "state.json":
            raise OSError("state write failed")
        original_write(path, data)

    def failing_copytree(source: Path, destination: Path, symlinks: bool = False) -> Path:
        if failure_phase == "file-copy" and source == new_files:
            raise OSError("file copy failed")
        return original_copytree(source, destination, symlinks=symlinks)

    def failing_pointer(_temp_pointer: Path, _current_pointer: Path) -> None:
        raise OSError("pointer switch failed")

    with monkeypatch.context() as failure_patch:
        failure_patch.setattr(manager, "_write_json_file", failing_write)
        failure_patch.setattr(cache_module.shutil, "copytree", failing_copytree)
        if failure_phase == "pointer-switch":
            failure_patch.setattr(manager, "_replace_pointer", failing_pointer)
        with pytest.raises(OSError):
            manager.save_state(task_hash, new_state, new_files)

    restored_files = tmp_path / "restored"
    restored = manager.load_state(task_hash, restore_files_to=restored_files)
    assert restored is not None
    assert restored.msgs[0].content == "old-state"
    assert (restored_files / "marker.txt").read_text() == "old-files"


def test_cache_generation_concurrent_saves_never_mix_state_and_files(tmp_path: Path) -> None:
    task_hash = "concurrent-generation"
    cache_dir = tmp_path / "cache"
    manager = CacheManager(cache_base_dir=cache_dir)
    snapshots: list[Path] = []
    for marker in range(12):
        snapshot = tmp_path / f"snapshot-{marker}"
        snapshot.mkdir()
        (snapshot / "marker.txt").write_text(str(marker))
        snapshots.append(snapshot)

    def save(marker: int) -> None:
        CacheManager(cache_base_dir=cache_dir).save_state(
            task_hash,
            CacheState(
                msgs=[UserMessage(content=str(marker))],
                full_msg_history=[],
                task_hash=task_hash,
            ),
            snapshots[marker],
        )

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(save, range(len(snapshots))))

    restored_files = tmp_path / "restored-concurrent"
    restored = manager.load_state(task_hash, restore_files_to=restored_files)
    assert restored is not None
    assert (restored_files / "marker.txt").read_text() == restored.msgs[0].content


def test_cache_lock_resources_stay_bounded_across_many_cleared_tasks(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    manager = CacheManager(cache_base_dir=cache_dir)

    for index in range(80):
        task_hash = f"high-cardinality-{index}"
        manager.save_state(
            task_hash,
            CacheState(msgs=[UserMessage(content=str(index))], full_msg_history=[], task_hash=task_hash),
        )
        manager.clear_cache(task_hash)

    assert manager.list_caches() == []
    assert {path.relative_to(cache_dir).as_posix() for path in cache_dir.rglob("*.lock")} == {".cache.lock"}


def test_cache_generation_concurrent_distinct_tasks_remain_isolated(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    manager = CacheManager(cache_base_dir=cache_dir)

    def save(marker: int) -> None:
        task_hash = f"distinct-{marker}"
        snapshot = tmp_path / f"distinct-snapshot-{marker}"
        snapshot.mkdir()
        (snapshot / "marker.txt").write_text(str(marker))
        CacheManager(cache_base_dir=cache_dir).save_state(
            task_hash,
            CacheState(msgs=[UserMessage(content=str(marker))], full_msg_history=[], task_hash=task_hash),
            snapshot,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(save, range(16)))

    assert set(manager.list_caches()) == {f"distinct-{marker}" for marker in range(16)}
    for marker in range(16):
        restored_dir = tmp_path / f"distinct-restored-{marker}"
        restored = manager.load_state(f"distinct-{marker}", restore_files_to=restored_dir)
        assert restored is not None
        assert restored.msgs[0].content == str(marker)
        assert (restored_dir / "marker.txt").read_text() == str(marker)


def test_cache_generation_load_cleans_staging_and_unselected_generations(tmp_path: Path) -> None:
    task_hash = "cleanup-generation"
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    manager.save_state(
        task_hash,
        CacheState(msgs=[UserMessage(content="current")], full_msg_history=[], task_hash=task_hash),
    )
    generations_dir = tmp_path / "cache" / task_hash / "generations"
    (generations_dir / ".staging-orphan").mkdir()
    (generations_dir / "unselected-generation").mkdir()

    assert manager.load_state(task_hash) is not None
    assert len(list(generations_dir.iterdir())) == 1


def test_cache_restore_exactly_replaces_managed_root_without_following_symlinks(tmp_path: Path) -> None:
    task_hash = "exact-restore"
    manager = CacheManager(cache_base_dir=tmp_path / "cache")
    cached_files = tmp_path / "cached-files"
    cached_files.mkdir()
    (cached_files / "kept.txt").write_text("cached")
    (cached_files / "empty-dir").mkdir()
    (cached_files / "nested").mkdir()
    (cached_files / "nested" / "value.txt").write_text("nested")
    (cached_files / "kept-link").symlink_to("kept.txt")
    manager.save_state(
        task_hash,
        CacheState(msgs=[UserMessage(content="cached")], full_msg_history=[], task_hash=task_hash),
        cached_files,
    )

    provider_root = tmp_path / "provider"
    managed_root = provider_root / "managed"
    managed_root.mkdir(parents=True)
    (provider_root / "provider-infrastructure").write_text("untouched")
    (managed_root / "kept.txt").write_text("fresh replacement")
    (managed_root / "fresh-input.txt").write_text("must disappear")
    (managed_root / "stale-dir").mkdir()
    (managed_root / "stale-dir" / "stale.txt").write_text("must disappear")
    (managed_root / "stale-link").symlink_to("fresh-input.txt")

    restored = manager.load_state(task_hash, restore_files_to=managed_root)

    assert restored is not None
    assert (provider_root / "provider-infrastructure").read_text() == "untouched"
    assert (managed_root / "kept.txt").read_text() == "cached"
    assert (managed_root / "nested" / "value.txt").read_text() == "nested"
    assert (managed_root / "empty-dir").is_dir()
    assert (managed_root / "kept-link").is_symlink()
    assert (managed_root / "kept-link").readlink() == Path("kept.txt")
    assert not (managed_root / "fresh-input.txt").exists()
    assert not (managed_root / "stale-dir").exists()
    assert not (managed_root / "stale-link").exists()
