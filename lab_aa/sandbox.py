"""Offline Docker sandbox for legal-work tasks.

Extends Stirrup's ``DockerCodeExecToolProvider`` to reproduce the key properties
of the Harvey LAB-AA E2B sandbox:

- Working directory ``/home/user`` (deliverables are written here).
- Input documents staged read-only under ``/home/user/documents``.
- No network access (``network_mode="none"``): the sandbox is permanently offline.
- A document-processing toolchain baked into the image (see ``Dockerfile``).

Note: for cross-platform robustness (this harness targets Docker Desktop on
Windows too) the container runs as root rather than the UID-1000 ``user`` that
the real benchmark uses. Read-only inputs are enforced with ``chmod -R a-w``.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

from anyio import to_thread

from lab_aa.constants import COMMAND_TIMEOUT_MINUTES, SANDBOX_WORKING_DIR
from stirrup.core.models import Tool, ToolUseCountMetadata
from stirrup.tools.code_backends.base import CodeExecutionParams
from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

logger = logging.getLogger(__name__)

DOCKERFILE_PATH = Path(__file__).resolve().parent / "Dockerfile"

CODE_EXEC_DESCRIPTION = (
    "Execute a shell command (bash syntax) inside the offline Linux sandbox. "
    "Use absolute paths: your home directory is /home/user, and the task's read-only "
    "input documents are at /home/user/documents. Shell state does not persist between "
    "calls, so chain directory changes into the same command (e.g. 'cd /home/user && python build.py'). "
    "Returns exit code, stdout, and stderr as XML."
)


class LegalSandboxToolProvider(DockerCodeExecToolProvider):
    """Docker-backed, offline sandbox with read-only staged documents."""

    def __init__(
        self,
        *,
        documents_dir: Path | str | None = None,
        working_dir: str = SANDBOX_WORKING_DIR,
        command_timeout_minutes: int = COMMAND_TIMEOUT_MINUTES,
        dockerfile: Path | str = DOCKERFILE_PATH,
        temp_base_dir: Path | str | None = None,
    ) -> None:
        """Configure the sandbox.

        Args:
            documents_dir: Host directory whose contents are staged read-only at
                ``/home/user/documents``. If None, no documents are staged.
            working_dir: Container working directory (default ``/home/user``).
            command_timeout_minutes: Per-command wall-clock timeout in minutes.
            dockerfile: Path to the Dockerfile defining the sandbox image.
            temp_base_dir: Optional host base directory for the mounted temp dir.
        """
        super().__init__(
            Path(dockerfile),
            is_dockerfile=True,
            working_dir=working_dir,
            shell_timeout=command_timeout_minutes * 60,
            temp_base_dir=Path(temp_base_dir) if temp_base_dir else None,
        )
        self._documents_dir = Path(documents_dir) if documents_dir else None

    async def __aenter__(self) -> Tool[CodeExecutionParams, ToolUseCountMetadata]:
        """Build the image, start an offline container, and stage documents."""
        # Lazy import so the harness only requires the docker extra when used.
        import docker

        # Create the host-side temp dir that is bind-mounted at working_dir.
        if self._temp_base_dir:
            self._temp_base_dir.mkdir(parents=True, exist_ok=True)
        self._temp_dir = Path(tempfile.mkdtemp(prefix="lab_aa_exec_", dir=self._temp_base_dir))

        self._client = await to_thread.run_sync(docker.from_env)
        if self._client is None:
            raise RuntimeError("Failed to connect to Docker daemon. Is Docker running?")
        client = self._client

        image_name = await self._prepare_image()

        self._container = await to_thread.run_sync(
            lambda: client.containers.run(
                image_name,
                command="tail -f /dev/null",
                detach=True,
                volumes={
                    str(self._temp_dir): {
                        "bind": self._working_dir,
                        "mode": "rw",
                    },
                },
                working_dir=self._working_dir,
                network_mode="none",  # permanently offline sandbox
                remove=False,
            )
        )
        logger.info("Started offline sandbox container: %s (image: %s)", self._container.short_id, image_name)

        await self._stage_documents()
        return self.get_code_exec_tool(description=CODE_EXEC_DESCRIPTION)

    async def _stage_documents(self) -> None:
        """Copy input documents into the mount and make them read-only."""
        if not self._documents_dir or not self._documents_dir.exists():
            return
        if self._temp_dir is None:
            raise RuntimeError("Sandbox temp dir not initialized")

        docs_host = self._temp_dir / "documents"
        docs_host.mkdir(parents=True, exist_ok=True)
        staged = 0
        for item in self._documents_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, docs_host / item.name)
                staged += 1
            elif item.is_dir():
                shutil.copytree(item, docs_host / item.name, dirs_exist_ok=True)
                staged += 1

        # Best-effort read-only enforcement inside the container.
        await self.run_command(
            f"chmod -R a-w '{self._working_dir}/documents' 2>/dev/null || true",
            timeout=30,
        )
        logger.info("Staged %d input document(s) read-only at %s/documents", staged, self._working_dir)


def build_sandbox_image() -> str:
    """Build (or rebuild) the sandbox image and return its tag.

    Uses the same dockerfile-hash tag that ``DockerCodeExecToolProvider`` uses at
    runtime, so a subsequent task run reuses the freshly-built image.
    """
    import docker

    client = docker.from_env()
    dockerfile = DOCKERFILE_PATH.resolve()
    context = dockerfile.parent
    import hashlib

    tag = f"stirrup-exec-env-{hashlib.md5(str(dockerfile).encode()).hexdigest()[:8]}"
    logger.info("Building sandbox image %s from %s", tag, dockerfile)
    _image, build_logs = client.images.build(
        path=str(context),
        dockerfile=dockerfile.name,
        tag=tag,
        rm=True,
    )
    for line in build_logs:
        stream = line.get("stream") if isinstance(line, dict) else None
        if stream and stream.strip():
            print(stream.rstrip())
    client.close()
    return tag
