# Custom Backends

This guide covers implementing custom code execution backends.

## CodeExecToolProvider

All code execution backends extend [`CodeExecToolProvider`][stirrup.tools.code_backends.CodeExecToolProvider]. Key methods to implement:

| Method | Purpose |
|--------|---------|
| `fork_for_session` | Reconstruct configuration with a fresh environment owner |
| `__aenter__` | Initialize environment and return `code_exec` tool |
| `__aexit__` | Cleanup environment (temp files, connections) |
| `run_command` | Execute a shell command and return `CommandResult` |
| `read_file_bytes` | Read file content from execution environment |
| `write_file_bytes` | Write file content to execution environment |
| `file_exists` | Check whether a file exists |
| `is_directory` | Check whether a path is a directory |
| `list_files` | List files recursively below a directory |
| `view_image` | Read an image into an `ImageContentBlock` |

Backends whose managed working root is not exposed through `temp_dir` must also
implement `export_managed_snapshot()` and `replace_managed_snapshot()` for cache
resume. The export must include files and directories, and must reject symlinks
or other entry types the backend cannot restore exactly. Replacement validates
the complete snapshot before clearing the managed root, then recreates
directories before writing files. Backends with a host-mounted `temp_dir` keep
using Stirrup's Path-based snapshot handling and do not need these methods.

The base class provides:

- `get_code_exec_tool()` - Returns the standard `code_exec` tool
- `allowed_commands` - Optional regex patterns to restrict commands
- File upload/download utilities

## Minimal Implementation

```python
from pathlib import Path

from stirrup import ImageContentBlock, Tool
from stirrup.tools.code_backends import (
    CodeExecToolProvider,
    CommandResult,
)


class SimpleExecProvider(CodeExecToolProvider):
    """Simple execution in current directory."""

    def __init__(
        self,
        *,
        allowed_commands: list[str] | None = None,
        shell_timeout: int = 300,
    ) -> None:
        self.allowed_commands = (
            list(allowed_commands) if allowed_commands is not None else None
        )
        self.shell_timeout = shell_timeout
        super().__init__(
            allowed_commands=self.allowed_commands,
            shell_timeout=self.shell_timeout,
        )

    def fork_for_session(self, fork_provider):
        return type(self)(
            allowed_commands=(
                list(self.allowed_commands)
                if self.allowed_commands is not None
                else None
            ),
            shell_timeout=self.shell_timeout,
        )

    async def __aenter__(self) -> Tool:
        return self.get_code_exec_tool()

    async def __aexit__(self, *args):
        pass  # No cleanup needed

    async def run_command(
        self,
        cmd: str,
        *,
        timeout: int | None = None,
    ) -> CommandResult:
        import asyncio

        effective_timeout = self.shell_timeout if timeout is None else timeout
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=effective_timeout,
            )

            return CommandResult(
                exit_code=proc.returncode or 0,
                stdout=stdout.decode(),
                stderr=stderr.decode(),
            )

        except asyncio.TimeoutError:
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr="",
                error_kind="timeout",
                advice=f"Command timed out after {effective_timeout} seconds",
            )

    async def read_file_bytes(self, path: str) -> bytes:
        return Path(path).read_bytes()

    async def write_file_bytes(self, path: str, content: bytes) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

    async def file_exists(self, path: str) -> bool:
        return Path(path).is_file()

    async def is_directory(self, path: str) -> bool:
        return Path(path).is_dir()

    async def list_files(self, path: str) -> list[str]:
        directory = Path(path)
        if not directory.is_dir():
            return []
        return sorted(
            str(candidate.relative_to(directory))
            for candidate in directory.rglob("*")
            if candidate.is_file()
        )

    async def view_image(self, path: str) -> ImageContentBlock:
        return ImageContentBlock(data=await self.read_file_bytes(path))
```

## Output Paths

`save_output_files()` preserves safe relative paths below the requested output
directory. For example, `left/report.txt` and `right/report.txt` remain distinct
instead of both becoming `report.txt`. Traversal and destination collisions are
reported in `SaveOutputFilesResult.failed`; existing valid files are never
silently overwritten by another requested output. Absolute source paths are
accepted only when they are beneath a backend-declared root; unmatched POSIX,
Windows-drive, and UNC paths are rejected rather than flattened to a basename.

Custom backends with absolute sandbox paths should override
`output_source_roots()` so paths beneath a known sandbox root can be preserved
relative to that root. If backend metadata exposes symlink targets, override
`validate_output_source()` to inspect every source path component, ensure every
resolved target stays inside an execution root before the output is read, and
return the validated path to read.
Backends that support
cross-environment transfers should also override `validate_output_destination()`
when their filesystem can resolve symlinks or aliases differently from a lexical
path comparison. The method must reject destinations outside `output_root` and
return every canonical identity needed to detect two paths that refer to the
same destination.

## Command Allowlist

Restrict what commands can be executed:

```python
provider = MyCodeExecProvider(
    allowed_commands=[
        r"python.*",           # Allow Python commands
        r"pip install.*",      # Allow pip install
        r"ls.*",               # Allow ls
        r"cat.*",              # Allow cat
    ]
)
```

The base class validates commands before execution.

## Next Steps

- [Code Execution Guide](../guides/code-execution.md) - Using built-in backends
- [Custom Tools](tools.md) - Advanced tool patterns
