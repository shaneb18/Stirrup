"""Cache module for persisting and resuming agent state.

Provides functionality to cache agent state (messages, run metadata, execution environment files)
on non-success exits and restore that state for resumption in new runs.
"""

import base64
import hashlib
import json
import logging
import os
import shutil
import sys
import threading
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, cast
from weakref import WeakValueDictionary

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from pydantic import BaseModel, TypeAdapter

from stirrup.core.models import (
    Addable,
    AudioContentBlock,
    ChatMessage,
    ImageContentBlock,
    SubAgentMetadata,
    SummaryMessage,
    TokenUsage,
    ToolCall,
    ToolUseCountMetadata,
    TurnWarningMessage,
    VideoContentBlock,
    _UnresolvedMetadata,
)

logger = logging.getLogger(__name__)

# Default cache directory relative to the project root
DEFAULT_CACHE_DIR = Path("~/.cache/stirrup/").expanduser()
CACHE_IDENTITY_VERSION = 2
CACHE_LAYOUT_VERSION = 2

_METADATA_TYPE_KEY = "__stirrup_metadata_type__"
_METADATA_VALUE_KEY = "value"
_SUBAGENT_METADATA_TYPE = "SubAgentMetadata.v1"
_TOKEN_USAGE_METADATA_TYPE = "TokenUsage.v1"
_TOOL_USE_COUNT_METADATA_TYPE = "ToolUseCountMetadata.v1"
_APPLICATION_METADATA_TYPE = "PydanticBaseModel.v1"


class _CacheRootLock:
    """Process-local half of a cache-root-scoped lock."""

    def __init__(self) -> None:
        self.thread_lock = threading.RLock()


_ROOT_LOCKS: WeakValueDictionary[Path, _CacheRootLock] = WeakValueDictionary()
_ROOT_LOCKS_GUARD = threading.Lock()


def _get_root_lock(cache_root: Path) -> _CacheRootLock:
    with _ROOT_LOCKS_GUARD:
        root_lock = _ROOT_LOCKS.get(cache_root)
        if root_lock is None:
            root_lock = _CacheRootLock()
            _ROOT_LOCKS[cache_root] = root_lock
        return root_lock


def _lock_file(file: BinaryIO) -> None:
    if sys.platform == "win32":
        file.seek(0, os.SEEK_END)
        if file.tell() == 0:
            file.write(b"\0")
            file.flush()
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)


def _unlock_file(file: BinaryIO) -> None:
    if sys.platform == "win32":
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


# TypeAdapter for deserializing ChatMessage discriminated union
ChatMessageAdapter: TypeAdapter[ChatMessage] = TypeAdapter(ChatMessage)


@dataclass(frozen=True)
class CacheFileIdentity:
    """Immutable identity of one file in an uploaded execution-environment snapshot."""

    relative_name: str
    sha256: str

    def __post_init__(self) -> None:
        normalized_name = PurePosixPath(self.relative_name.replace("\\", "/"))
        if normalized_name.is_absolute() or not normalized_name.parts or ".." in normalized_name.parts:
            raise ValueError(f"Cache file name must be a safe relative path: {self.relative_name}")
        object.__setattr__(self, "relative_name", normalized_name.as_posix())

    @classmethod
    def from_content(cls, relative_name: str, content: bytes) -> "CacheFileIdentity":
        """Fingerprint bytes already present in the execution environment."""
        return cls(relative_name=relative_name, sha256=hashlib.sha256(content).hexdigest())


def compute_task_hash(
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
    """Compute the deterministic identity for a resumable agent run.

    Args:
        init_msgs: Either a string prompt or list of ChatMessage objects.
        agent_name: Name of the agent executing the run.
        model_slug: Model identifier exposed by the LLM client.
        system_prompt: Complete system prompt used by the run.
        tool_names: Names of non-finish tools available to the run.
        finish_tool_names: Names of tools that can finish the run.
        input_files: Immutable fingerprints captured from the uploaded execution snapshot.
        skill_files: Immutable fingerprints captured from the uploaded skill snapshot.

    Returns:
        SHA256 hash of the versioned canonical identity payload.
    """
    serialized_init_msgs: dict[str, Any]
    if isinstance(init_msgs, str):
        serialized_init_msgs = {"kind": "prompt", "value": init_msgs}
    else:
        serialized_init_msgs = {
            "kind": "messages",
            "value": [serialize_message(msg) for msg in init_msgs],
        }

    identity = {
        "identity_version": CACHE_IDENTITY_VERSION,
        "init_msgs": serialized_init_msgs,
        "agent_name": agent_name,
        "model_slug": model_slug,
        "system_prompt": system_prompt,
        "tool_names": sorted(tool_names),
        "finish_tool_names": sorted(finish_tool_names),
        "input_files": sorted(
            ({"relative_name": input_file.relative_name, "sha256": input_file.sha256} for input_file in input_files),
            key=lambda entry: (entry["relative_name"], entry["sha256"]),
        ),
        "skill_files": sorted(
            ({"relative_name": skill_file.relative_name, "sha256": skill_file.sha256} for skill_file in skill_files),
            key=lambda entry: (entry["relative_name"], entry["sha256"]),
        ),
    }
    canonical_identity = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical_identity.encode("utf-8")).hexdigest()


def _serialize_content_block(block: Any) -> dict | str:  # noqa: ANN401
    """Serialize a content block, encoding binary data as base64.

    Args:
        block: A content block (string, ImageContentBlock, VideoContentBlock, AudioContentBlock).

    Returns:
        JSON-serializable representation with base64-encoded binary data.
    """
    if isinstance(block, str):
        return block
    elif isinstance(block, ImageContentBlock):
        return {
            "kind": "image_content_block",
            "data": base64.b64encode(block.data).decode("ascii"),
        }
    elif isinstance(block, VideoContentBlock):
        return {
            "kind": "video_content_block",
            "data": base64.b64encode(block.data).decode("ascii"),
        }
    elif isinstance(block, AudioContentBlock):
        return {
            "kind": "audio_content_block",
            "data": base64.b64encode(block.data).decode("ascii"),
        }
    elif isinstance(block, dict):
        # Handle dict from model_dump that might contain unencoded bytes
        # This can happen when Pydantic fails to base64-encode bytes in mode="json"
        if "data" in block and isinstance(block["data"], bytes):
            return {
                **block,
                "data": base64.b64encode(block["data"]).decode("ascii"),
            }
        return block
    else:
        raise ValueError(f"Unknown content block type: {type(block)}")


def _deserialize_content_block(data: dict | str) -> Any:  # noqa: ANN401
    """Deserialize a content block, decoding base64 binary data.

    Args:
        data: JSON-serialized content block.

    Returns:
        Restored content block with decoded binary data.
    """
    if isinstance(data, str):
        return data
    if not isinstance(data, dict):
        return data

    kind = data.get("kind")
    if kind == "image_content_block":
        return ImageContentBlock(data=base64.b64decode(data["data"]))
    elif kind == "video_content_block":
        return VideoContentBlock(data=base64.b64decode(data["data"]))
    elif kind == "audio_content_block":
        return AudioContentBlock(data=base64.b64decode(data["data"]))
    else:
        # Unknown or already-processed block
        return data


def serialize_message(msg: ChatMessage) -> dict:
    """Serialize a ChatMessage to JSON-compatible format.

    Handles binary content blocks (images, video, audio) by base64 encoding.

    Args:
        msg: A ChatMessage (SystemMessage, UserMessage, AssistantMessage, ToolMessage).

    Returns:
        JSON-serializable dictionary.
    """
    # Use Pydantic's model_dump for base serialization
    data = msg.model_dump(mode="json")

    # Handle content field which may contain binary blocks
    content = data.get("content")
    if isinstance(content, list):
        data["content"] = [_serialize_content_block(block) for block in content]
    elif content is not None and not isinstance(content, str):
        data["content"] = _serialize_content_block(content)

    return data


def deserialize_message(data: dict) -> ChatMessage:
    """Deserialize a ChatMessage from JSON format.

    Handles base64-encoded binary content blocks.

    Args:
        data: JSON dictionary representing a ChatMessage.

    Returns:
        Restored ChatMessage object.
    """
    # Handle content field which may contain base64-encoded binary blocks
    content = data.get("content")
    if isinstance(content, list):
        data["content"] = [_deserialize_content_block(block) for block in content]
    elif content is not None and not isinstance(content, str):
        data["content"] = _deserialize_content_block(content)

    if data.get("role") == "user":
        if data.get("kind") == "summary":
            return SummaryMessage.model_validate(data)
        if data.get("kind") == "turn_warning":
            return TurnWarningMessage.model_validate(data)

    # Use TypeAdapter for discriminated union deserialization
    return ChatMessageAdapter.validate_python(data)


def serialize_messages(msgs: list[ChatMessage]) -> list[dict]:
    """Serialize a list of ChatMessages to JSON-compatible format.

    Args:
        msgs: List of ChatMessage objects.

    Returns:
        List of JSON-serializable dictionaries.
    """
    return [serialize_message(msg) for msg in msgs]


def _serialize_metadata_item(item: Any) -> Any:  # noqa: ANN401
    """Serialize a single metadata item to JSON-compatible format.

    Handles Pydantic models by calling model_dump(mode='json').
    Handles bytes by base64 encoding them.
    """
    if isinstance(item, _UnresolvedMetadata):
        return {
            _METADATA_TYPE_KEY: _APPLICATION_METADATA_TYPE,
            _METADATA_VALUE_KEY: {
                "module": item.module,
                "qualname": item.qualname,
                "payload": item.payload,
            },
        }
    elif type(item) is SubAgentMetadata:
        return {
            _METADATA_TYPE_KEY: _SUBAGENT_METADATA_TYPE,
            _METADATA_VALUE_KEY: {
                "message_history": [serialize_messages(group) for group in item.message_history],
                "run_metadata": _serialize_metadata_item(item.run_metadata),
            },
        }
    elif type(item) is TokenUsage:
        return {
            _METADATA_TYPE_KEY: _TOKEN_USAGE_METADATA_TYPE,
            _METADATA_VALUE_KEY: item.model_dump(mode="json"),
        }
    elif type(item) is ToolUseCountMetadata:
        return {
            _METADATA_TYPE_KEY: _TOOL_USE_COUNT_METADATA_TYPE,
            _METADATA_VALUE_KEY: item.model_dump(mode="json"),
        }
    elif isinstance(item, BaseModel):
        model_type = type(item)
        return {
            _METADATA_TYPE_KEY: _APPLICATION_METADATA_TYPE,
            _METADATA_VALUE_KEY: {
                "module": model_type.__module__,
                "qualname": model_type.__qualname__,
                "payload": item.model_dump(mode="json"),
            },
        }
    elif isinstance(item, bytes):
        # Base64 encode raw bytes to make them JSON-serializable
        return base64.b64encode(item).decode("ascii")
    elif isinstance(item, dict):
        return {k: _serialize_metadata_item(v) for k, v in item.items()}
    elif isinstance(item, list):
        return [_serialize_metadata_item(i) for i in item]
    else:
        return item


def _deserialize_metadata_item(item: Any) -> Any:  # noqa: ANN401
    """Restore Stirrup-owned metadata types while leaving application dictionaries untouched."""
    if isinstance(item, list):
        return [_deserialize_metadata_item(value) for value in item]
    if not isinstance(item, dict):
        return item

    if set(item) == {_METADATA_TYPE_KEY, _METADATA_VALUE_KEY}:
        metadata_type = item[_METADATA_TYPE_KEY]
        value = item[_METADATA_VALUE_KEY]
        if metadata_type == _TOKEN_USAGE_METADATA_TYPE:
            return TokenUsage.model_validate(value)
        if metadata_type == _TOOL_USE_COUNT_METADATA_TYPE:
            return ToolUseCountMetadata.model_validate(value)
        if metadata_type == _SUBAGENT_METADATA_TYPE:
            if not isinstance(value, dict):
                raise ValueError("Cached SubAgentMetadata payload must be a dictionary")
            message_history = value.get("message_history")
            run_metadata = value.get("run_metadata")
            if not isinstance(message_history, list) or not isinstance(run_metadata, dict):
                raise ValueError("Cached SubAgentMetadata payload is malformed")
            return SubAgentMetadata(
                message_history=[deserialize_messages(group) for group in message_history],
                run_metadata=_deserialize_metadata_item(run_metadata),
            )
        if metadata_type == _APPLICATION_METADATA_TYPE:
            return _deserialize_application_metadata(value)

    return {key: _deserialize_metadata_item(value) for key, value in item.items()}


def _deserialize_application_metadata(value: object) -> BaseModel | _UnresolvedMetadata:
    """Restore an application model only when its already-loaded class is safe to use."""
    if not isinstance(value, dict):
        return _UnresolvedMetadata("<invalid>", "<invalid>", {"value": value}, "malformed envelope")

    value_dict = cast(dict[str, object], value)
    module_name = value_dict.get("module")
    qualname = value_dict.get("qualname")
    payload = value_dict.get("payload")
    safe_payload = cast(dict[str, Any], payload) if isinstance(payload, dict) else {"value": payload}
    if not isinstance(module_name, str) or not isinstance(qualname, str) or not isinstance(payload, dict):
        return _UnresolvedMetadata(
            str(module_name),
            str(qualname),
            safe_payload,
            "malformed type identity or payload",
        )
    payload_dict = cast(dict[str, Any], payload)

    module_parts = module_name.split(".")
    qualname_parts = qualname.split(".")
    if (
        not module_parts
        or not all(part.isidentifier() for part in module_parts)
        or not qualname_parts
        or "<locals>" in qualname_parts
        or not all(part.isidentifier() for part in qualname_parts)
    ):
        return _UnresolvedMetadata(module_name, qualname, payload_dict, "unsafe type identity")

    target: object = sys.modules.get(module_name)
    if target is None:
        return _UnresolvedMetadata(module_name, qualname, payload_dict, "module is not loaded")
    for part in qualname_parts:
        try:
            namespace = vars(target)
        except TypeError:
            return _UnresolvedMetadata(module_name, qualname, payload_dict, "type path is not a namespace")
        if part not in namespace:
            return _UnresolvedMetadata(module_name, qualname, payload_dict, "type is not loaded")
        target = namespace[part]

    if not isinstance(target, type) or not issubclass(target, BaseModel):
        return _UnresolvedMetadata(module_name, qualname, payload_dict, "target is not a BaseModel class")
    try:
        restored = target.model_validate(payload_dict)
    except ValueError:
        return _UnresolvedMetadata(module_name, qualname, payload_dict, "payload does not validate")
    if not isinstance(restored, Addable):
        return _UnresolvedMetadata(module_name, qualname, payload_dict, "model is not Addable")
    return restored


def _serialize_run_metadata(run_metadata: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Serialize run_metadata dict containing Pydantic models to JSON-compatible format.

    Args:
        run_metadata: Dict mapping tool names to lists of metadata (may contain Pydantic models).

    Returns:
        JSON-serializable dictionary.
    """
    return {
        tool_name: [_serialize_metadata_item(item) for item in metadata_list]
        for tool_name, metadata_list in run_metadata.items()
    }


def _serialize_run_metadata_by_turn(
    run_metadata_by_turn: dict[str, dict[str, list[Any]]],
) -> dict[str, dict[str, list[Any]]]:
    """Serialize per-turn metadata dicts to JSON-compatible format."""
    return {turn_id: _serialize_run_metadata(turn_metadata) for turn_id, turn_metadata in run_metadata_by_turn.items()}


def _deserialize_run_metadata_by_turn(
    run_metadata_by_turn: dict[str, dict[str, list[Any]]],
) -> dict[str, dict[str, list[Any]]]:
    """Restore typed metadata items nested beneath each accepted turn."""
    return {
        turn_id: {
            tool_name: [_deserialize_metadata_item(item) for item in metadata_list]
            for tool_name, metadata_list in turn_metadata.items()
        }
        for turn_id, turn_metadata in run_metadata_by_turn.items()
    }


def deserialize_messages(data: list[dict]) -> list[ChatMessage]:
    """Deserialize a list of ChatMessages from JSON format.

    Args:
        data: List of JSON dictionaries representing ChatMessages.

    Returns:
        List of restored ChatMessage objects.
    """
    return [deserialize_message(msg_data) for msg_data in data]


@dataclass
class CacheState:
    """Serializable state for resuming an agent run.

    Captures all necessary state to resume execution from a specific turn.
    """

    msgs: list[ChatMessage]
    """Current conversation messages in the active run loop."""

    full_msg_history: list[list[ChatMessage]]
    """Groups of messages (separated when context summarization occurs)."""

    task_hash: str
    """Hash of the logical run identity for verification on resume."""

    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    """ISO timestamp when cache was created."""

    agent_name: str = ""
    """Name of the agent that created this cache."""

    run_metadata_by_turn: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    """Accumulated tool metadata keyed by assistant message id."""

    finish_tool_name: str | None = None
    """Successful finish tool whose accepted result makes this state terminal."""

    finish_params: dict[str, Any] | None = None
    """Serialized parameters returned by the successful finish tool."""

    pending_assistant_id: str | None = None
    """Assistant turn whose remaining ordered tool calls must resume before generation."""

    pending_tool_calls: list[ToolCall] = field(default_factory=list)
    """Ordered tool calls not yet attempted for ``pending_assistant_id``."""

    identity_version: int = CACHE_IDENTITY_VERSION
    """Cache identity format used to select this state."""

    def __post_init__(self) -> None:
        if (self.finish_tool_name is None) != (self.finish_params is None):
            raise ValueError("finish_tool_name and finish_params must either both be set or both be None")
        if self.finish_params is not None and self.pending_tool_calls:
            raise ValueError("Terminal cache state cannot contain pending tool calls")
        if bool(self.pending_tool_calls) != (self.pending_assistant_id is not None):
            raise ValueError("pending_assistant_id is required exactly when pending_tool_calls are present")

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "msgs": serialize_messages(self.msgs),
            "full_msg_history": [serialize_messages(group) for group in self.full_msg_history],
            "run_metadata_by_turn": _serialize_run_metadata_by_turn(self.run_metadata_by_turn),
            "finish_tool_name": self.finish_tool_name,
            "finish_params": self.finish_params,
            "pending_assistant_id": self.pending_assistant_id,
            "pending_tool_calls": [tool_call.model_dump(mode="json") for tool_call in self.pending_tool_calls],
            "task_hash": self.task_hash,
            "timestamp": self.timestamp,
            "agent_name": self.agent_name,
            "identity_version": self.identity_version,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CacheState":
        """Create CacheState from JSON dictionary."""
        identity_version = data.get("identity_version")
        if identity_version != CACHE_IDENTITY_VERSION:
            raise ValueError(
                f"Unsupported cache identity version {identity_version!r}; expected {CACHE_IDENTITY_VERSION}"
            )
        return cls(
            msgs=deserialize_messages(data["msgs"]),
            full_msg_history=[deserialize_messages(group) for group in data["full_msg_history"]],
            task_hash=data["task_hash"],
            timestamp=data.get("timestamp", ""),
            agent_name=data.get("agent_name", ""),
            run_metadata_by_turn=_deserialize_run_metadata_by_turn(data["run_metadata_by_turn"]),
            finish_tool_name=data.get("finish_tool_name"),
            finish_params=data.get("finish_params"),
            pending_assistant_id=data.get("pending_assistant_id"),
            pending_tool_calls=[ToolCall.model_validate(tool_call) for tool_call in data.get("pending_tool_calls", [])],
            identity_version=identity_version,
        )


class CacheManager:
    """Persist state and files as one immutable, atomically selected generation."""

    def __init__(
        self,
        cache_base_dir: Path | None = None,
        clear_on_success: bool = True,
    ) -> None:
        """Initialize CacheManager.

        Args:
            cache_base_dir: Base directory for cache storage.
                           Defaults to ~/.cache/stirrup/
            clear_on_success: If True (default), automatically clear the cache when
                             the agent completes successfully. Set to False to preserve
                             caches for inspection or manual management.
        """
        self._cache_base_dir = cache_base_dir or DEFAULT_CACHE_DIR
        self._root_lock = _get_root_lock(self._cache_base_dir.resolve())
        self.clear_on_success = clear_on_success

    def _get_cache_dir(self, task_hash: str) -> Path:
        """Get cache directory path for a task hash."""
        if not task_hash or Path(task_hash).name != task_hash or task_hash in {".", ".."}:
            raise ValueError(f"Cache task hash must be a safe path component: {task_hash!r}")
        return self._cache_base_dir / task_hash

    @contextmanager
    def _cache_lock(self) -> Iterator[None]:
        """Serialize all transactions for one cache root across threads and processes."""
        with self._root_lock.thread_lock:
            self._cache_base_dir.mkdir(parents=True, exist_ok=True)
            lock_path = self._cache_base_dir / ".cache.lock"
            with lock_path.open("a+b") as lock_file:
                _lock_file(lock_file)
                try:
                    yield
                finally:
                    _unlock_file(lock_file)

    @staticmethod
    def _write_json_file(path: Path, data: dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())

    @staticmethod
    def _replace_pointer(temp_pointer: Path, current_pointer: Path) -> None:
        temp_pointer.replace(current_pointer)

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.exists():
            shutil.rmtree(path)

    @classmethod
    def _replace_directory_contents(cls, source: Path, destination: Path) -> None:
        """Make the managed destination root exactly match a generation snapshot."""
        if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
            raise ValueError(f"Cache restore destination must be a real directory: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        for existing in destination.iterdir():
            cls._remove_path(existing)
        shutil.copytree(source, destination, dirs_exist_ok=True, symlinks=True)

    @staticmethod
    def _read_current_generation(cache_dir: Path) -> str | None:
        current_file = cache_dir / "current.json"
        if not current_file.exists():
            return None
        try:
            with current_file.open(encoding="utf-8") as file:
                manifest = json.load(file)
        except json.JSONDecodeError:
            return None
        if manifest.get("cache_layout_version") != CACHE_LAYOUT_VERSION:
            return None
        generation = manifest.get("generation")
        if not isinstance(generation, str):
            return None
        try:
            if uuid.UUID(generation).hex != generation:
                return None
        except ValueError:
            return None
        generation_dir = cache_dir / "generations" / generation
        if generation_dir.is_symlink() or not generation_dir.is_dir():
            return None
        return generation

    @classmethod
    def _cleanup_generations(cls, cache_dir: Path, current_generation: str) -> None:
        generations_dir = cache_dir / "generations"
        if not generations_dir.exists():
            return
        for generation_dir in generations_dir.iterdir():
            if generation_dir.name != current_generation:
                cls._remove_path(generation_dir)

    def save_state(
        self,
        task_hash: str,
        state: CacheState,
        exec_env_dir: Path | None = None,
    ) -> None:
        """Save state and files, then atomically select their complete generation.

        Args:
            task_hash: Unique identifier for this task/cache.
            state: CacheState to persist.
            exec_env_dir: Optional path to execution environment temp directory.
                         If provided, all files will be copied to cache.
        """
        if state.task_hash != task_hash:
            raise ValueError(
                f"Cache state task hash {state.task_hash!r} does not match requested task hash {task_hash!r}"
            )

        state_data = state.to_dict()
        if exec_env_dir is not None and not exec_env_dir.is_dir():
            raise FileNotFoundError(f"Execution environment snapshot does not exist: {exec_env_dir}")

        cache_dir = self._get_cache_dir(task_hash)
        generation = uuid.uuid4().hex
        generations_dir = cache_dir / "generations"
        staging_dir = generations_dir / f".staging-{generation}"
        generation_dir = generations_dir / generation
        pointer_temp = cache_dir / f".current-{generation}.tmp"

        with self._cache_lock():
            generations_dir.mkdir(parents=True, exist_ok=True)
            try:
                staging_dir.mkdir()
                self._write_json_file(staging_dir / "state.json", state_data)
                files_dir = staging_dir / "files"
                if exec_env_dir is None:
                    files_dir.mkdir()
                else:
                    shutil.copytree(exec_env_dir, files_dir, symlinks=True)

                staging_dir.replace(generation_dir)
                self._write_json_file(
                    pointer_temp,
                    {
                        "cache_layout_version": CACHE_LAYOUT_VERSION,
                        "generation": generation,
                    },
                )
                self._replace_pointer(pointer_temp, cache_dir / "current.json")
                self._cleanup_generations(cache_dir, generation)
                logger.info("Saved cache generation %s for task %s", generation, task_hash)
            except BaseException:
                self._remove_path(staging_dir)
                self._remove_path(pointer_temp)
                if self._read_current_generation(cache_dir) != generation:
                    self._remove_path(generation_dir)
                raise

    def load_state(self, task_hash: str, *, restore_files_to: Path | None = None) -> CacheState | None:
        """Load cached state for a task hash.

        Args:
            task_hash: Unique identifier for the task/cache.

        Returns:
            CacheState if cache exists, None otherwise.
        """
        cache_dir = self._get_cache_dir(task_hash)
        with self._cache_lock():
            generation = self._read_current_generation(cache_dir)
            if generation is None:
                logger.debug("No compatible cache generation found for task %s", task_hash)
                return None

            generation_dir = cache_dir / "generations" / generation
            state_file = generation_dir / "state.json"
            files_dir = generation_dir / "files"
            try:
                with state_file.open(encoding="utf-8") as file:
                    data = json.load(file)
                state = CacheState.from_dict(data)
                if state.task_hash != task_hash:
                    logger.warning(
                        "Ignoring cache for task %s because its stored task hash is %s",
                        task_hash,
                        state.task_hash,
                    )
                    return None
                if files_dir.is_symlink() or not files_dir.is_dir() or state_file.is_symlink():
                    logger.warning("Ignoring incomplete cache generation %s for task %s", generation, task_hash)
                    return None
                if restore_files_to is not None:
                    self._replace_directory_contents(files_dir, restore_files_to)
                self._cleanup_generations(cache_dir, generation)
                logger.info("Loaded cache generation %s for task %s", generation, task_hash)
                return state
            except (json.JSONDecodeError, KeyError, ValueError) as error:
                logger.warning("Failed to load cache for task %s: %s", task_hash, error)
                return None

    def restore_files(self, task_hash: str, dest_dir: Path) -> bool:
        """Restore cached files to the destination directory.

        Args:
            task_hash: Unique identifier for the task/cache.
            dest_dir: Destination directory (typically the new exec env temp dir).

        Returns:
            True if files were restored, False if no files cache exists.
        """
        return self.load_state(task_hash, restore_files_to=dest_dir) is not None

    def clear_cache(self, task_hash: str) -> None:
        """Remove cache for a specific task.

        Called after successful completion to clean up.

        Args:
            task_hash: Unique identifier for the task/cache.
        """
        cache_dir = self._get_cache_dir(task_hash)
        with self._cache_lock():
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                logger.info("Cleared cache for task %s", task_hash)

    def list_caches(self) -> list[str]:
        """List all available cache hashes.

        Returns:
            List of task hashes with existing caches.
        """
        if not self._cache_base_dir.exists():
            return []

        with self._cache_lock():
            return [
                directory.name
                for directory in self._cache_base_dir.iterdir()
                if directory.is_dir() and self._read_current_generation(directory) is not None
            ]

    def get_cache_info(self, task_hash: str) -> dict | None:
        """Get metadata about a cache without fully loading it.

        Args:
            task_hash: Unique identifier for the task/cache.

        Returns:
            Dictionary with cache info (turn, timestamp, agent_name) or None.
        """
        cache_dir = self._get_cache_dir(task_hash)
        with self._cache_lock():
            generation = self._read_current_generation(cache_dir)
            if generation is None:
                return None
            generation_dir = cache_dir / "generations" / generation
            try:
                with (generation_dir / "state.json").open(encoding="utf-8") as file:
                    data = json.load(file)
                message_groups = [*data.get("full_msg_history", []), data.get("msgs", [])]
                turn = sum(message.get("role") == "assistant" for messages in message_groups for message in messages)
                return {
                    "task_hash": task_hash,
                    "turn": turn,
                    "timestamp": data.get("timestamp", ""),
                    "agent_name": data.get("agent_name", ""),
                    "has_files": (generation_dir / "files").is_dir(),
                }
            except (json.JSONDecodeError, KeyError):
                return None
