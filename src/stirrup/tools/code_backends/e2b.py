"""E2B cloud execution environment backend for code execution."""

import json
import shlex
from collections import deque
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path, PurePosixPath
from stat import S_IMODE
from typing import Self

from pydantic import ValidationError

try:
    from e2b import InvalidArgumentException, TimeoutException
    from e2b.sandbox.filesystem.filesystem import EntryInfo, FileType
    from e2b_code_interpreter import AsyncSandbox, CommandExitException
except ImportError as e:
    raise ImportError(
        "Requires installation of the e2b extra. Install with (for example): `uv pip install stirrup[e2b]` or `uv add stirrup[e2b]`",
    ) from e

import logging

from stirrup.constants import SANDBOX_REQUEST_TIMEOUT, SANDBOX_TIMEOUT
from stirrup.core.models import ImageContentBlock, Tool, ToolProvider, ToolUseCountMetadata

from .base import (
    SHELL_TIMEOUT,
    CodeExecToolProvider,
    CodeExecutionParams,
    CommandResult,
    UploadedFile,
    UploadFilesResult,
    _managed_snapshot_entries,
)

logger = logging.getLogger(__name__)

E2B_WORKING_DIR = "/home/user"
_E2B_SNAPSHOT_MANIFEST = ".stirrup-e2b-snapshot.json"
_E2B_SNAPSHOT_FORMAT = "stirrup-e2b-managed-root"
_E2B_SNAPSHOT_VERSION = 1


def _read_e2b_snapshot_metadata(source: Path) -> tuple[list[Path], list[Path], dict[str, int]]:
    """Validate a staged E2B snapshot and return its user entries and modes."""
    directories, files = _managed_snapshot_entries(source)
    manifest_path = Path(_E2B_SNAPSHOT_MANIFEST)
    if manifest_path not in files:
        raise ValueError("E2B snapshot metadata is missing")

    try:
        with (source / manifest_path).open(encoding="utf-8") as manifest_file:
            metadata = json.load(manifest_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("E2B snapshot metadata is unreadable or malformed") from error

    if not isinstance(metadata, dict) or set(metadata) != {"format", "version", "entries"}:
        raise ValueError("E2B snapshot metadata has an invalid structure")
    version = metadata["version"]
    if (
        metadata["format"] != _E2B_SNAPSHOT_FORMAT
        or isinstance(version, bool)
        or not isinstance(version, int)
        or version != _E2B_SNAPSHOT_VERSION
    ):
        raise ValueError("E2B snapshot metadata uses an unsupported format or version")
    if not isinstance(metadata["entries"], list):
        raise ValueError("E2B snapshot metadata entries must be a list")

    expected_entries: dict[str, str] = {}
    modes: dict[str, int] = {}
    for entry in metadata["entries"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "kind", "mode"}:
            raise ValueError("E2B snapshot metadata contains an invalid entry")
        raw_path = entry["path"]
        kind = entry["kind"]
        mode = entry["mode"]
        if not isinstance(raw_path, str):
            raise ValueError("E2B snapshot metadata contains a non-string path")
        relative_path = PurePosixPath(raw_path)
        if (
            not relative_path.parts
            or relative_path.is_absolute()
            or ".." in relative_path.parts
            or relative_path.as_posix() != raw_path
            or raw_path == _E2B_SNAPSHOT_MANIFEST
        ):
            raise ValueError(f"E2B snapshot metadata contains an unsafe path: {raw_path!r}")
        if kind not in {"file", "directory"}:
            raise ValueError(f"E2B snapshot metadata contains an invalid entry kind: {kind!r}")
        if isinstance(mode, bool) or not isinstance(mode, int) or not 0 <= mode <= 0o7777:
            raise ValueError(f"E2B snapshot metadata contains an invalid mode for {raw_path!r}")
        if raw_path in expected_entries:
            raise ValueError(f"E2B snapshot metadata contains a duplicate path: {raw_path!r}")
        expected_entries[raw_path] = kind
        modes[raw_path] = mode

    user_files = [path for path in files if path != manifest_path]
    actual_entries = {
        **{path.as_posix(): "directory" for path in directories},
        **{path.as_posix(): "file" for path in user_files},
    }
    if actual_entries != expected_entries:
        raise ValueError("E2B snapshot metadata does not match the staged files and directories")
    return directories, user_files, modes


def make_create_gate(max_rate: float, time_period: float = 1) -> AbstractAsyncContextManager[object]:
    """Build a shared rate-limit gate suitable for ``E2BCodeExecToolProvider(create_gate=...)``.

    Wraps ``aiolimiter.AsyncLimiter`` so callers don't have to import it directly.
    Pass a single instance to every provider that should share the same budget — e.g.
    to stay within E2B's per-account /sandboxes rate limit.

    Args:
        max_rate: Maximum number of sandbox creations allowed per ``time_period`` seconds.
        time_period: Window in seconds over which ``max_rate`` applies. Defaults to 1
                     (per-second cap), unlike ``AsyncLimiter``'s 60s default.

    Raises:
        ImportError: If the ``aiolimiter`` package is not installed. Install it via the
            ``e2b-throttle`` extra (``pip install stirrup[e2b-throttle]``) or directly
            (``pip install aiolimiter``).

    """
    try:
        from aiolimiter import AsyncLimiter
    except ImportError as e:
        raise ImportError(
            "Sandbox creation throttling requires the `aiolimiter` package, which is not installed. "
            "Install it via the `e2b-throttle` extra (e.g. `uv pip install stirrup[e2b-throttle]` "
            "or `uv add stirrup[e2b-throttle]`), or install `aiolimiter` directly.",
        ) from e
    return AsyncLimiter(max_rate=max_rate, time_period=time_period)


class E2BCodeExecToolProvider(CodeExecToolProvider):
    """E2B cloud code execution tool provider.

    Usage with Agent:
        from stirrup.clients.chat_completions_client import ChatCompletionsClient

        provider = E2BCodeExecToolProvider(timeout=600, template="my-template")
        client = ChatCompletionsClient(model="gpt-5")
        agent = Agent(client=client, name="assistant", tools=[provider])
        async with agent.session() as session:
            await session.run("Run Python code")

    Standalone usage:
        provider = E2BCodeExecToolProvider(allowed_commands=[r"^python", r"^pip"])
        async with provider as tool:
            result = await provider.run_command("python script.py")
    """

    def __init__(
        self,
        *,
        timeout: int = SANDBOX_TIMEOUT,
        request_timeout: int = SANDBOX_REQUEST_TIMEOUT,
        template: str | None = None,
        allowed_commands: list[str] | None = None,
        create_gate: AbstractAsyncContextManager[object] | None = None,
        sandbox_kwargs: dict | None = None,
        shell_timeout: int = SHELL_TIMEOUT,
    ) -> None:
        """Initialize E2B execution environment configuration.

        Args:
            timeout: Execution environment lifetime in seconds (default: 10 minutes).
            template: Optional E2B template name/alias.
            allowed_commands: Optional list of regex patterns. If provided, only
                             commands matching at least one pattern are allowed.
                             If None, all commands are allowed.
            sandbox_kwargs: Additional keyword arguments forwarded to
                            ``AsyncSandbox.create`` (e.g. ``allow_internet_access=False``,
                            ``metadata={...}``, ``envs={...}``). ``timeout`` and
                            ``template`` take precedence over matching keys here.
            create_gate: Optional async context manager entered immediately before
                         each AsyncSandbox.create() call. Use to throttle/serialize
                         sandbox creation when many providers start concurrently —
                         e.g., to stay within E2B's per-account /sandboxes rate
                         limit. Use ``make_create_gate(max_rate=5)`` from this
                         module to build a shared gate, or pass any
                         ``AbstractAsyncContextManager`` of your choice.
                         ``make_create_gate`` requires the ``e2b-throttle`` extra
                         (``pip install stirrup[e2b-throttle]``).
            shell_timeout: Per-command wall-clock timeout (seconds) for every
                ``code_exec`` invocation, and the default for direct
                ``run_command`` calls that pass ``timeout=None``. Defaults to
                ``SHELL_TIMEOUT``. Distinct from ``timeout`` above, which is the
                sandbox lifetime.

        """
        super().__init__(allowed_commands=allowed_commands, shell_timeout=shell_timeout)
        self._timeout = timeout
        self._request_timeout = request_timeout
        self._template = template
        self._sandbox_kwargs = sandbox_kwargs or {}
        self._sbx: AsyncSandbox | None = None
        self._create_gate = create_gate

    def fork_for_session(
        self,
        fork_provider: Callable[[ToolProvider], ToolProvider],
    ) -> Self:
        """Reconstruct configuration without sharing a live E2B sandbox."""
        del fork_provider
        return type(self)(
            timeout=self._timeout,
            request_timeout=self._request_timeout,
            template=self._template,
            allowed_commands=list(self._allowed_commands) if self._allowed_commands is not None else None,
            create_gate=self._create_gate,
            sandbox_kwargs=dict(self._sandbox_kwargs),
            shell_timeout=self._shell_timeout,
        )

    async def __aenter__(self) -> Tool[CodeExecutionParams, ToolUseCountMetadata]:
        """Initialize the E2B sandbox environment and return the code_exec tool."""
        kwargs: dict = {**self._sandbox_kwargs, "timeout": self._timeout}
        if self._template:
            kwargs["template"] = self._template

        if self._create_gate is not None:
            async with self._create_gate:
                self._sbx = await AsyncSandbox.create(**kwargs)
        else:
            self._sbx = await AsyncSandbox.create(**kwargs)

        return self.get_code_exec_tool()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Cleanup the E2B execution environment."""
        if self._sbx:
            await self._sbx.kill()  # ty: ignore[no-matching-overload]
            self._sbx = None

    async def read_file_bytes(self, path: str) -> bytes:
        """Read file content as bytes from the E2B sandbox.

        Args:
            path: File path within the sandbox.

        Returns:
            File contents as bytes.

        Raises:
            RuntimeError: If environment not started.
            FileNotFoundError: If file does not exist.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        if not await self._sbx.files.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

        file_bytes = await self._sbx.files.read(path, format="bytes", request_timeout=self._request_timeout)
        return bytes(file_bytes)

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        """Write bytes to a file in the E2B sandbox.

        Args:
            path: Destination path within the sandbox.
            content: File contents to write.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        await self._sbx.files.write(path, content, request_timeout=self._request_timeout)

    async def file_exists(self, path: str) -> bool:
        """Check if a file exists in the E2B sandbox.

        Args:
            path: File path within the sandbox.

        Returns:
            True if the file exists, False otherwise.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        return await self._sbx.files.exists(path)

    async def is_directory(self, path: str) -> bool:
        """Check if a path is a directory in the E2B sandbox.

        Args:
            path: Path within the sandbox.

        Returns:
            True if the path exists and is a directory, False otherwise.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        if not await self._sbx.files.exists(path):
            return False

        info = await self._sbx.files.get_info(path)
        return info.type == FileType.DIR

    async def list_files(self, path: str) -> list[str]:
        """List all files recursively in a directory within the E2B sandbox.

        Args:
            path: Directory path within the sandbox.

        Returns:
            List of file paths (relative to the given path) for all files in the directory.
            Returns an empty list if the path is a file or doesn't exist.

        Raises:
            RuntimeError: If environment not started.

        """
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        if not await self._sbx.files.exists(path):
            return []

        info = await self._sbx.files.get_info(path)
        if info.type != FileType.DIR:
            return []

        # Use find command to list all files recursively
        result = await self.run_command(f"find {path} -type f")
        if result.exit_code != 0:
            return []

        files = []
        for line in result.stdout.strip().split("\n"):
            if line:
                # Convert absolute path to relative path
                rel_path = line.removeprefix(f"{path}/").removeprefix(path)
                if rel_path.startswith("/"):
                    rel_path = rel_path[1:]
                if rel_path:
                    files.append(rel_path)
        return files

    async def export_managed_snapshot(self, destination: Path) -> None:
        """Materialize all restorable entries from the sandbox working root."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        unsupported = await self._sbx.commands.run(
            f"find {shlex.quote(E2B_WORKING_DIR)} -mindepth 1 ! -type f ! -type d -print -quit",
            timeout=self._shell_timeout,
            request_timeout=self._request_timeout,
        )
        if unsupported.stdout.strip():
            raise ValueError(
                "E2B cache snapshots support only regular files and directories; "
                f"unsupported entry: {unsupported.stdout.strip()!r}"
            )

        managed_root = PurePosixPath(E2B_WORKING_DIR)
        pending_directories = deque([E2B_WORKING_DIR])
        directories: list[tuple[PurePosixPath, int]] = []
        files: list[tuple[PurePosixPath, str, int]] = []
        seen: set[PurePosixPath] = set()
        while pending_directories:
            directory = pending_directories.popleft()
            for entry in await self._sbx.files.list(directory):
                entry_path = PurePosixPath(entry.path)
                try:
                    relative_path = entry_path.relative_to(managed_root)
                except ValueError as exc:
                    raise ValueError(f"E2B snapshot entry is outside the managed root: {entry.path}") from exc
                if not relative_path.parts or ".." in relative_path.parts or relative_path in seen:
                    raise ValueError(f"E2B snapshot returned an invalid or duplicate entry: {entry.path}")
                if relative_path.as_posix() == _E2B_SNAPSHOT_MANIFEST:
                    raise ValueError(
                        f"E2B snapshot contains the reserved snapshot metadata path: {_E2B_SNAPSHOT_MANIFEST}"
                    )
                seen.add(relative_path)
                if entry.symlink_target is not None:
                    raise ValueError(f"E2B cache snapshots do not support symbolic links: {relative_path}")
                if entry.type == FileType.DIR:
                    directories.append((relative_path, S_IMODE(entry.mode)))
                    pending_directories.append(entry.path)
                elif entry.type == FileType.FILE:
                    files.append((relative_path, entry.path, S_IMODE(entry.mode)))
                else:
                    raise ValueError(f"E2B cache snapshots do not support this entry type: {relative_path}")

        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise ValueError(f"Managed snapshot destination must be empty: {destination}")
        for relative_path, _mode in sorted(
            directories,
            key=lambda item: (len(item[0].parts), item[0].as_posix()),
        ):
            (destination / Path(*relative_path.parts)).mkdir(parents=True)
        for relative_path, remote_path, _mode in sorted(files, key=lambda item: item[0].as_posix()):
            local_path = destination / Path(*relative_path.parts)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            content = await self.read_file_bytes(remote_path)
            try:
                with local_path.open("xb") as snapshot_file:
                    snapshot_file.write(content)
            except FileExistsError as error:
                raise ValueError(
                    f"E2B snapshot entry {relative_path.as_posix()!r} collides on the destination filesystem"
                ) from error

        metadata_entries = [
            {"path": relative_path.as_posix(), "kind": "directory", "mode": mode} for relative_path, mode in directories
        ]
        metadata_entries.extend(
            {"path": relative_path.as_posix(), "kind": "file", "mode": mode}
            for relative_path, _remote_path, mode in files
        )
        metadata = {
            "format": _E2B_SNAPSHOT_FORMAT,
            "version": _E2B_SNAPSHOT_VERSION,
            "entries": sorted(metadata_entries, key=lambda entry: entry["path"]),
        }
        try:
            with (destination / _E2B_SNAPSHOT_MANIFEST).open("x", encoding="utf-8") as manifest_file:
                json.dump(metadata, manifest_file, sort_keys=True, separators=(",", ":"))
        except FileExistsError as error:
            raise ValueError(
                f"E2B snapshot metadata path {_E2B_SNAPSHOT_MANIFEST!r} collides on the destination filesystem"
            ) from error

    async def _restore_remote_mode(self, remote_path: str, mode: int) -> None:
        """Apply one cached POSIX mode and fail rather than silently degrading it."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")
        result = await self._sbx.commands.run(
            f"chmod {mode:o} -- {shlex.quote(remote_path)}",
            timeout=self._shell_timeout,
            request_timeout=self._request_timeout,
        )
        if result.exit_code != 0:
            raise RuntimeError(f"Could not restore permissions for {remote_path}: {result.stderr}")

    async def replace_managed_snapshot(self, source: Path) -> None:
        """Validate and exactly replace the sandbox working root."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        directories, files, modes = _read_e2b_snapshot_metadata(source)
        entries = await self._sbx.files.list(E2B_WORKING_DIR)
        for entry in entries:
            await self._sbx.files.remove(entry.path)
        for relative_path in directories:
            remote_path = (PurePosixPath(E2B_WORKING_DIR) / PurePosixPath(relative_path.as_posix())).as_posix()
            await self._sbx.files.make_dir(remote_path, request_timeout=self._request_timeout)
        for relative_path in files:
            remote_path = (PurePosixPath(E2B_WORKING_DIR) / PurePosixPath(relative_path.as_posix())).as_posix()
            await self.write_file_bytes(remote_path, (source / relative_path).read_bytes())
        for relative_path in files:
            remote_path = (PurePosixPath(E2B_WORKING_DIR) / PurePosixPath(relative_path.as_posix())).as_posix()
            await self._restore_remote_mode(remote_path, modes[relative_path.as_posix()])
        for relative_path in reversed(directories):
            remote_path = (PurePosixPath(E2B_WORKING_DIR) / PurePosixPath(relative_path.as_posix())).as_posix()
            await self._restore_remote_mode(remote_path, modes[relative_path.as_posix()])

    async def run_command(self, cmd: str, *, timeout: int | None = None) -> CommandResult:
        """Execute command in E2B execution environment, returning raw CommandResult.

        Args:
            cmd: Shell command to execute.
            timeout: Per-call wall-clock timeout (seconds). If None, falls back
                to ``self._shell_timeout`` set in ``__init__``.
        """
        if self._sbx is None:
            raise RuntimeError(
                "ExecutionEnvironment not started. Ensure current Agent is equipped with a CodeExecToolProvider."
            )
        if timeout is None:
            timeout = self._shell_timeout

        # Check allowlist
        if not self._check_allowed(cmd):
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=f"Command not allowed: '{cmd}' does not match any allowed patterns",
                error_kind="command_not_allowed",
                advice="Only commands matching the allowlist patterns are permitted.",
            )

        try:
            r = await self._sbx.commands.run(cmd, timeout=timeout, request_timeout=self._request_timeout)

            return CommandResult(
                exit_code=getattr(r, "exit_code", 0),
                stdout=r.stdout,
                stderr=r.stderr,
            )
        except CommandExitException as exc:
            return CommandResult(
                exit_code=exc.exit_code,
                stdout=exc.stdout,
                stderr=exc.stderr,
            )
        except InvalidArgumentException as exc:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                error_kind="invalid_argument",
                advice="Avoid NUL/control bytes and nested 'bash -lc'; use a quoted heredoc or base64 write.",
            )
        except TimeoutException as exc:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                error_kind="timeout",
            )

    def output_source_roots(self) -> tuple[Path | str, ...]:
        """Return absolute execution roots accepted when resolving output paths."""
        return (E2B_WORKING_DIR,)

    async def validate_output_source(self, source_path: str) -> str:
        """Return the final E2B source after validating every path component."""
        info, validated_source_path = await self._validated_output_source_info(source_path)
        if info.type != FileType.FILE:
            raise ValueError(f"Path is not a file (type: {info.type})")
        return validated_source_path

    async def _validated_output_source_info(self, source_path: str) -> tuple[EntryInfo, str]:
        """Resolve every E2B source component and return the final in-root entry and path."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        execution_root = PurePosixPath(E2B_WORKING_DIR)
        requested_path = PurePosixPath(source_path)
        if requested_path.is_absolute():
            try:
                requested_path = requested_path.relative_to(execution_root)
            except ValueError as exc:
                raise ValueError(f"E2B output source is outside E2B execution root: {source_path}") from exc

        pending_components = deque(requested_path.parts)
        resolved_path = execution_root
        visited_symlinks: set[PurePosixPath] = set()
        final_info: EntryInfo | None = None

        while pending_components:
            component = pending_components.popleft()
            if component in ("", "."):
                continue
            if component == "..":
                if resolved_path == execution_root:
                    raise ValueError(f"E2B output source target is outside E2B execution root: {source_path}")
                resolved_path = resolved_path.parent
                final_info = None
                continue

            candidate = resolved_path / component
            info = await self._sbx.files.get_info(candidate.as_posix())
            if info.symlink_target is None:
                resolved_path = candidate
                final_info = info
                continue

            if candidate in visited_symlinks:
                raise ValueError(f"E2B output source contains a symlink cycle: {source_path}")
            visited_symlinks.add(candidate)
            final_info = None

            target = PurePosixPath(info.symlink_target)
            if target.is_absolute():
                try:
                    target = target.relative_to(execution_root)
                except ValueError as exc:
                    raise ValueError(
                        f"E2B output source target is outside E2B execution root: {info.symlink_target}"
                    ) from exc
                resolved_path = execution_root
            pending_components.extendleft(reversed(target.parts))

        if final_info is None:
            final_info = await self._sbx.files.get_info(resolved_path.as_posix())
        return final_info, resolved_path.as_posix()

    async def validate_output_destination(self, destination: str, output_root: Path | str) -> frozenset[str]:
        """Validate and identify a cross-environment destination beneath its requested root."""
        if self._sbx is None:
            raise RuntimeError("ExecutionEnvironment not started.")

        command = f"realpath -zm -- {shlex.quote(str(output_root))} {shlex.quote(destination)}"
        result = await self._sbx.commands.run(
            command,
            timeout=self._shell_timeout,
            request_timeout=self._request_timeout,
        )
        resolved_paths = [path for path in result.stdout.split("\0") if path]
        if len(resolved_paths) != 2:
            raise ValueError("Could not resolve cross-environment output destination")

        resolved_root, resolved_destination = map(PurePosixPath, resolved_paths)
        try:
            resolved_destination.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"Output destination escapes output directory: {destination}") from exc

        identities = {f"path:{resolved_destination.as_posix()}"}
        if await self._sbx.files.exists(destination):
            stat_result = await self._sbx.commands.run(
                f"stat -Lc %d:%i -- {shlex.quote(destination)}",
                timeout=self._shell_timeout,
                request_timeout=self._request_timeout,
            )
            identities.add(f"stat:{stat_result.stdout.strip()}")
        return frozenset(identities)

    async def upload_files(
        self,
        *paths: Path | str,
        source_env: "CodeExecToolProvider | None" = None,
        dest_dir: str | None = None,
    ) -> UploadFilesResult:
        """Upload files to the E2B sandbox.

        When source_env is None (local filesystem), files are uploaded via the
        E2B files.write() API.
        Directories are uploaded recursively, preserving their structure.

        When source_env is provided (cross-environment transfer), files are copied
        using the base class implementation via read/write primitives.

        Args:
            *paths: File or directory paths to upload. If source_env is None, these
                    are local filesystem paths. If source_env is provided, these are
                    paths within source_env.
            source_env: If provided, paths are within source_env. If None, paths are
                        local filesystem paths.
            dest_dir: Destination directory in the sandbox.
                      If None, files are placed in /home/user.

        Returns:
            UploadFilesResult containing lists of uploaded files and any failures.

        """
        if self._sbx is None:
            raise RuntimeError(
                "ExecutionEnvironment not started. Ensure current Agent is equipped with a CodeExecToolProvider."
            )

        # If source_env is provided, use the base class implementation (cross-env transfer)
        if source_env is not None:
            return await super().upload_files(*paths, source_env=source_env, dest_dir=dest_dir)

        # Local filesystem - use optimized E2B API
        dest_base = dest_dir or "/home/user"
        result = UploadFilesResult()

        for source in paths:
            original_name = Path(source).name  # Get name BEFORE resolve
            source = Path(source).resolve()

            if not source.exists():
                result.failed[str(source)] = "File or directory does not exist"
                logger.warning("Upload source does not exist: %s", source)
                continue

            try:
                if source.is_file():
                    source = Path(source).resolve()
                    dest = f"{dest_base}/{original_name}"
                    content = source.read_bytes()
                    await self._sbx.files.write(dest, content, request_timeout=self._request_timeout)
                    result.uploaded.append(
                        UploadedFile(
                            source_path=source,
                            dest_path=dest,
                            size=len(content),
                        ),
                    )
                    logger.debug("Uploaded file: %s -> %s", source, dest)

                elif source.is_dir():
                    # Upload all files in directory recursively
                    # If dest_dir was explicitly provided, copy contents directly to dest_base
                    # Otherwise, create a subdirectory with the source's name
                    for file_path in source.rglob("*"):
                        if file_path.is_file():
                            relative = file_path.relative_to(source)
                            dest = f"{dest_base}/{relative}" if dest_dir else f"{dest_base}/{source.name}/{relative}"
                            content = file_path.read_bytes()
                            await self._sbx.files.write(dest, content, request_timeout=self._request_timeout)
                            result.uploaded.append(
                                UploadedFile(
                                    source_path=file_path,
                                    dest_path=dest,
                                    size=len(content),
                                ),
                            )
                    if dest_dir:
                        logger.debug("Uploaded directory contents: %s -> %s", source, dest_base)
                    else:
                        logger.debug("Uploaded directory: %s -> %s/%s", source, dest_base, source.name)

            except Exception as exc:
                result.failed[str(source)] = str(exc)
                logger.exception("Failed to upload: %s", source)

        return result

    async def view_image(self, path: str) -> ImageContentBlock:
        """Read and return an image file from the E2B execution environment.

        Args:
            path: Path to image file in the execution environment filesystem.

        Returns:
            ImageContentBlock containing the image data.

        Raises:
            RuntimeError: If execution environment not started.
            FileNotFoundError: If file does not exist.

        """
        if not path.lower().endswith((".png", ".jpg", ".jpeg")):
            raise ValueError(f"Unsupported image type for `{path}`. Only .png, .jpg, or .jpeg are allowed.")

        try:
            file_bytes = await self.read_file_bytes(path)
            image = ImageContentBlock(data=file_bytes)
        except ValidationError as e:
            raise ValueError("You submitted a corrupt/unsupported image file.") from e

        return image
