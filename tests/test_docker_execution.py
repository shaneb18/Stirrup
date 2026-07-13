"""Tests for DockerCodeExecToolProvider backend."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Skip all tests in this module if docker package is not installed
pytest.importorskip("docker")

from docker.errors import APIError, ImageNotFound

from stirrup.tools.code_backends.docker import (
    DEFAULT_WORKING_DIR,
    DockerCodeExecToolProvider,
)
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider


@pytest.fixture
def mock_docker_client() -> MagicMock:
    """Create a mock Docker client."""
    client = MagicMock()

    # Mock images API
    client.images.get = MagicMock()
    client.images.pull = MagicMock()

    # Mock container
    mock_container = MagicMock()
    mock_container.short_id = "abc123"
    mock_container.stop = MagicMock()
    mock_container.remove = MagicMock()
    client.containers.run = MagicMock(return_value=mock_container)

    return client


@pytest.mark.docker
class TestDockerCodeExecToolProvider:
    """Tests for DockerCodeExecToolProvider."""

    @pytest.fixture(autouse=True)
    def _isolate_image_prep_locks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reset the class-level lock dict so tests don't inherit each other's state."""
        monkeypatch.setattr(DockerCodeExecToolProvider, "_image_prep_locks", {})

    async def test_from_image_and_lifecycle(self, mock_docker_client: MagicMock, tmp_path: Path) -> None:
        """Test factory method and container lifecycle."""
        provider = DockerCodeExecToolProvider.from_image(
            "python:3.12-slim",
            temp_base_dir=tmp_path,
        )

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            # Make to_thread.run_sync execute the function directly
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                # Verify temp directory created
                assert provider.temp_dir is not None
                assert provider.temp_dir.exists()

                # Verify container started
                assert provider.container_id == "abc123"
                mock_docker_client.containers.run.assert_called_once()

            # Verify cleanup called
            mock_docker_client.containers.run.return_value.stop.assert_called()
            mock_docker_client.containers.run.return_value.remove.assert_called()

    async def test_run_command(self, mock_docker_client: MagicMock, tmp_path: Path) -> None:
        """Test command execution in Docker container."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        # Setup mock exec_run response
        mock_exec_result = MagicMock()
        mock_exec_result.exit_code = 0
        mock_exec_result.output = (b"hello world\n", b"")
        mock_docker_client.containers.run.return_value.exec_run = MagicMock(return_value=mock_exec_result)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                result = await provider.run_command("echo 'hello world'")

                assert result.exit_code == 0
                assert result.stdout == "hello world\n"
                assert result.stderr == ""
                assert result.error_kind is None

    async def test_run_command_wraps_with_timeout(self, mock_docker_client: MagicMock, tmp_path: Path) -> None:
        """Regression: every command must be wrapped with coreutils timeout(1).

        The wrapper is what prevents orphan descendants in the container when
        the client gives up — without it, backgrounded grandchildren reparent
        to PID 1 and leak (see moby/moby#9098). This test pins the exact form
        so the protection can't silently regress.
        """
        provider = DockerCodeExecToolProvider.from_image(
            "python:3.12-slim",
            temp_base_dir=tmp_path,
            shell_timeout=42,
        )

        mock_exec_result = MagicMock()
        mock_exec_result.exit_code = 0
        mock_exec_result.output = (b"", b"")
        exec_run = MagicMock(return_value=mock_exec_result)
        mock_docker_client.containers.run.return_value.exec_run = exec_run

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                user_cmd = "echo 'hi' && sleep 0"
                await provider.run_command(user_cmd)
                # Capture inside the context — __aexit__ issues a chown via
                # exec_run which would otherwise overwrite call_args.
                cmd_kwarg = exec_run.call_args.kwargs["cmd"]

        expected_inner = f"timeout --kill-after=5s 42s bash -c {shlex.quote(user_cmd)}"
        assert cmd_kwarg == ["bash", "-c", expected_inner], (
            f"docker exec must wrap user commands with timeout(1); got {cmd_kwarg!r}"
        )

    async def test_run_command_timeout_exit_codes_map_to_timeout(
        self, mock_docker_client: MagicMock, tmp_path: Path
    ) -> None:
        """Exit 124 (SIGTERM expiry) and 137 (--kill-after SIGKILL) both surface as timeouts."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        for exit_code in (124, 137):
            mock_exec_result = MagicMock()
            mock_exec_result.exit_code = exit_code
            mock_exec_result.output = (b"partial-stdout", b"partial-stderr")
            mock_docker_client.containers.run.return_value.exec_run = MagicMock(return_value=mock_exec_result)

            with (
                patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
                patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
            ):
                mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

                async with provider as _:
                    result = await provider.run_command("sleep 999", timeout=1)

            assert result.error_kind == "timeout", f"exit {exit_code} should map to timeout"
            assert result.exit_code == exit_code
            assert "partial-stdout" in result.stdout
            assert "partial-stderr" in result.stderr
            assert "timed out" in result.stderr.lower()

    async def test_run_command_missing_timeout_binary_advice(
        self, mock_docker_client: MagicMock, tmp_path: Path
    ) -> None:
        """If the image lacks coreutils timeout(1), exit 127 should surface a clear pointer."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        mock_exec_result = MagicMock()
        mock_exec_result.exit_code = 127
        mock_exec_result.output = (b"", b"bash: line 1: timeout: command not found\n")
        mock_docker_client.containers.run.return_value.exec_run = MagicMock(return_value=mock_exec_result)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                result = await provider.run_command("echo hi")

        assert result.error_kind == "image_missing_timeout"
        assert result.advice is not None and "coreutils" in result.advice

    async def test_run_command_allowlist(self, mock_docker_client: MagicMock, tmp_path: Path) -> None:
        """Test command allowlist enforcement."""
        provider = DockerCodeExecToolProvider.from_image(
            "python:3.12-slim",
            allowed_commands=[r"^echo", r"^python"],
            temp_base_dir=tmp_path,
        )

        mock_exec_result = MagicMock()
        mock_exec_result.exit_code = 0
        mock_exec_result.output = (b"allowed\n", b"")
        mock_docker_client.containers.run.return_value.exec_run = MagicMock(return_value=mock_exec_result)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                # Allowed command
                result = await provider.run_command("echo 'allowed'")
                assert result.error_kind is None

                # Disallowed command
                result = await provider.run_command("rm -rf /")
                assert result.error_kind == "command_not_allowed"

    async def test_save_output_files_prepares_ownership_outside_user_allowlist(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Saving outputs adjusts container ownership without passing maintenance commands through the user allowlist."""

        class FakeExecResult:
            exit_code = 0
            output = (b"", b"")

        class FakeContainer:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def exec_run(self, **kwargs: object) -> FakeExecResult:
                self.calls.append(kwargs)
                return FakeExecResult()

        provider = DockerCodeExecToolProvider.from_image(
            "python:3.12-slim",
            allowed_commands=[r"^echo$"],
        )
        container = FakeContainer()
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        (sandbox / "report.txt").write_text("REPORT")
        monkeypatch.setattr(provider, "_container", container)
        monkeypatch.setattr(provider, "_temp_dir", sandbox)

        disallowed = await provider.run_command("chown report.txt")
        result = await provider.save_output_files(["report.txt"], tmp_path / "output")

        assert disallowed.error_kind == "command_not_allowed"
        assert container.calls
        command = container.calls[0]["cmd"]
        assert isinstance(command, list)
        assert "chown -R" in command[-1]
        assert result.failed == {}
        assert (tmp_path / "output" / "report.txt").read_text() == "REPORT"

    async def test_save_output_files(
        self, mock_docker_client: MagicMock, tmp_path: Path, temp_output_dir: Path
    ) -> None:
        """Test saving files from container (via mounted volume)."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                # Create a file in the temp dir (simulating container creating it)
                test_file = provider.temp_dir / "output.txt"
                test_file.write_text("test content")

                # Test relative path
                result = await provider.save_output_files(["output.txt"], temp_output_dir)
                assert len(result.saved) == 1
                assert (temp_output_dir / "output.txt").read_text() == "test content"

                # Create another file for absolute path test
                test_file2 = provider.temp_dir / "output2.txt"
                test_file2.write_text("test content 2")

                # Test absolute container path (e.g., /workspace/output2.txt)
                abs_path = f"{DEFAULT_WORKING_DIR}/output2.txt"
                result = await provider.save_output_files([abs_path], temp_output_dir)
                assert len(result.saved) == 1

    async def test_save_output_files_preserves_nested_paths(
        self, mock_docker_client: MagicMock, tmp_path: Path, temp_output_dir: Path
    ) -> None:
        """Relative and known-root absolute paths keep their container directories."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider:
                assert provider.temp_dir is not None
                for directory, content in (("left", "LEFT"), ("right", "RIGHT"), ("absolute", "ABSOLUTE")):
                    source = provider.temp_dir / directory / "report.txt"
                    source.parent.mkdir(parents=True)
                    source.write_text(content)

                result = await provider.save_output_files(
                    [
                        "left/report.txt",
                        "right/report.txt",
                        f"{DEFAULT_WORKING_DIR}/absolute/report.txt",
                    ],
                    temp_output_dir,
                )

        assert [saved.output_path for saved in result.saved] == [
            temp_output_dir / "left" / "report.txt",
            temp_output_dir / "right" / "report.txt",
            temp_output_dir / "absolute" / "report.txt",
        ]
        assert (temp_output_dir / "left" / "report.txt").read_text() == "LEFT"
        assert (temp_output_dir / "right" / "report.txt").read_text() == "RIGHT"
        assert (temp_output_dir / "absolute" / "report.txt").read_text() == "ABSOLUTE"

    @pytest.mark.parametrize("cross_environment", [False, True])
    async def test_save_output_files_accepts_canonical_host_path_beneath_symlinked_root(
        self,
        mock_docker_client: MagicMock,
        tmp_path: Path,
        cross_environment: bool,
    ) -> None:
        """Direct and cross-environment saves accept canonical paths beneath a host-root alias."""
        real_temp_root = tmp_path / "real-temp"
        real_temp_root.mkdir()
        temp_root_alias = tmp_path / "temp-alias"
        temp_root_alias.symlink_to(real_temp_root, target_is_directory=True)
        output_dir = tmp_path / "output"
        source = DockerCodeExecToolProvider.from_image(
            "python:3.12-slim",
            temp_base_dir=temp_root_alias,
        )
        destination = LocalCodeExecToolProvider()

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with source, destination:
                assert source.temp_dir is not None
                source_path = source.temp_dir / "nested" / "report.txt"
                source_path.parent.mkdir()
                source_path.write_bytes(b"REPORT")
                canonical_source = source_path.resolve()
                assert canonical_source.is_relative_to(source.temp_dir) is False

                result = await source.save_output_files(
                    [str(canonical_source)],
                    "artifacts" if cross_environment else output_dir,
                    dest_env=destination if cross_environment else None,
                )

                if cross_environment:
                    assert await destination.read_file_bytes("artifacts/nested/report.txt") == b"REPORT"
                else:
                    assert (output_dir / "nested" / "report.txt").read_bytes() == b"REPORT"

        assert result.failed == {}
        expected_root = Path("artifacts") if cross_environment else output_dir
        assert result.saved[0].output_path == expected_root / "nested" / "report.txt"

    @pytest.mark.parametrize("cross_environment", [False, True])
    async def test_save_output_files_accepts_macos_private_var_host_path(
        self,
        mock_docker_client: MagicMock,
        tmp_path: Path,
        cross_environment: bool,
    ) -> None:
        """Direct and cross-environment Docker saves accept /private/var for a /var mount."""
        if Path("/var").resolve() != Path("/private/var"):
            pytest.skip("requires the macOS /var -> /private/var alias")

        output_dir = tmp_path / "output"
        source = DockerCodeExecToolProvider.from_image("python:3.12-slim")
        destination = LocalCodeExecToolProvider()

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with source, destination:
                assert source.temp_dir is not None
                source_path = source.temp_dir / "nested" / "report.txt"
                source_path.parent.mkdir()
                source_path.write_bytes(b"REPORT")
                canonical_source = source_path.resolve()
                if canonical_source == source_path:
                    pytest.skip("the configured temporary directory does not use /var")

                result = await source.save_output_files(
                    [str(canonical_source)],
                    "artifacts" if cross_environment else output_dir,
                    dest_env=destination if cross_environment else None,
                )

                if cross_environment:
                    assert await destination.read_file_bytes("artifacts/nested/report.txt") == b"REPORT"
                else:
                    assert (output_dir / "nested" / "report.txt").read_bytes() == b"REPORT"

        assert result.failed == {}
        expected_root = Path("artifacts") if cross_environment else output_dir
        assert result.saved[0].output_path == expected_root / "nested" / "report.txt"

    async def test_save_output_files_rejects_outside_host_path_across_environments(
        self,
        mock_docker_client: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Canonical host matching does not admit an outside file during transfer."""
        outside = tmp_path / "outside" / "report.txt"
        outside.parent.mkdir()
        outside.write_bytes(b"SECRET")
        source = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path / "temp")
        destination = LocalCodeExecToolProvider()

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with source, destination:
                result = await source.save_output_files(
                    [str(outside.resolve())],
                    "artifacts",
                    dest_env=destination,
                )

                assert not await destination.file_exists("artifacts/report.txt")

        assert result.saved == []
        assert "outside known execution roots" in result.failed[str(outside.resolve())]

    @pytest.mark.parametrize(
        "source_path",
        [
            "/outside/report.txt",
            *([r"C:\outside\report.txt", r"\\server\share\outside\report.txt"] if os.name == "nt" else []),
        ],
    )
    async def test_save_output_files_rejects_unknown_absolute_paths(
        self,
        mock_docker_client: MagicMock,
        tmp_path: Path,
        temp_output_dir: Path,
        source_path: str,
    ) -> None:
        """Absolute paths outside the container roots are not flattened into output."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider:
                result = await provider.save_output_files([source_path], temp_output_dir)

        assert result.saved == []
        assert source_path in result.failed
        assert "outside known execution roots" in result.failed[source_path]
        assert not (temp_output_dir / "report.txt").exists()

    async def test_save_output_files_dereferences_source_symlink(
        self, mock_docker_client: MagicMock, tmp_path: Path, temp_output_dir: Path
    ) -> None:
        """A saved symlink artifact retains its mounted target content after cleanup."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider:
                assert provider.temp_dir is not None
                target = provider.temp_dir / "targets" / "report.txt"
                target.parent.mkdir()
                target.write_bytes(b"REPORT")
                source = provider.temp_dir / "linked" / "report.txt"
                source.parent.mkdir()
                source.symlink_to(Path("../targets/report.txt"))

                result = await provider.save_output_files(["linked/report.txt"], temp_output_dir)

        saved_path = temp_output_dir / "linked" / "report.txt"
        assert result.saved[0].output_path == saved_path
        assert saved_path.is_symlink() is False
        assert saved_path.read_bytes() == b"REPORT"

    async def test_save_output_files_rejects_source_symlink_outside_mount(
        self, mock_docker_client: MagicMock, tmp_path: Path, temp_output_dir: Path
    ) -> None:
        """Dereferencing a container source symlink cannot read outside the mount."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"SECRET")

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider:
                assert provider.temp_dir is not None
                (provider.temp_dir / "escape.txt").symlink_to(outside)
                result = await provider.save_output_files(["escape.txt"], temp_output_dir)

        assert result.saved == []
        assert "escape.txt" in result.failed
        assert outside.read_bytes() == b"SECRET"
        assert not (temp_output_dir / "escape.txt").exists()

    async def test_upload_files(
        self, mock_docker_client: MagicMock, tmp_path: Path, sample_file: Path, sample_dir: Path
    ) -> None:
        """Test uploading files to container (via mounted volume)."""
        provider = DockerCodeExecToolProvider.from_image("python:3.12-slim", temp_base_dir=tmp_path)

        with (
            patch("stirrup.tools.code_backends.docker.docker.from_env", return_value=mock_docker_client),
            patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread,
        ):
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args) if not args else fn)

            async with provider as _:
                # Upload single file
                result = await provider.upload_files(sample_file)
                assert len(result.uploaded) == 1
                assert (provider.temp_dir / sample_file.name).exists()

                # Upload directory
                result = await provider.upload_files(sample_dir)
                assert len(result.uploaded) == 3
                assert (provider.temp_dir / sample_dir.name / "file1.txt").exists()

    async def test_prepare_image_recovers_from_concurrent_pull_race(
        self, mock_docker_client: MagicMock, tmp_path: Path
    ) -> None:
        """Transient ImageNotFound followed by a failed pull must not raise if
        a retry of images.get succeeds (i.e. a sibling task finished preparing
        the same image in the meantime)."""
        provider = DockerCodeExecToolProvider.from_image(
            "concurrent-race-test:local",
            temp_base_dir=tmp_path,
        )

        # First get() raises ImageNotFound (sibling task is mid-create and
        # the daemon returned a transient 404); pull() raises APIError (no
        # registry); retry get() succeeds because the sibling task finished.
        mock_docker_client.images.get = MagicMock(
            side_effect=[ImageNotFound("not found"), MagicMock()],
        )
        mock_docker_client.images.pull = MagicMock(
            side_effect=APIError("404 Client Error: pull access denied"),
        )

        provider._client = mock_docker_client  # noqa: SLF001 — short-circuits docker.from_env
        with patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread:
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args))
            image_name = await provider._prepare_image()  # noqa: SLF001

        assert image_name == "concurrent-race-test:local"
        assert mock_docker_client.images.get.call_count == 2
        assert mock_docker_client.images.pull.call_count == 1

    async def test_prepare_image_still_raises_when_image_truly_missing(
        self, mock_docker_client: MagicMock, tmp_path: Path
    ) -> None:
        """If both the initial get() and the retry after failed pull() report
        ImageNotFound, the RuntimeError must still surface."""
        provider = DockerCodeExecToolProvider.from_image(
            "truly-missing-image:local",
            temp_base_dir=tmp_path,
        )

        mock_docker_client.images.get = MagicMock(side_effect=ImageNotFound("not found"))
        mock_docker_client.images.pull = MagicMock(
            side_effect=APIError("404 Client Error: pull access denied"),
        )

        provider._client = mock_docker_client  # noqa: SLF001 — short-circuits docker.from_env
        with patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread:
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args))
            with pytest.raises(RuntimeError, match="Failed to pull Docker image"):
                await provider._prepare_image()  # noqa: SLF001

    async def test_prepare_image_surfaces_original_pull_error_when_retry_get_also_fails(
        self, mock_docker_client: MagicMock, tmp_path: Path
    ) -> None:
        """If the retry images.get() raises a non-ImageNotFound error (e.g. a
        transient daemon hiccup), the original pull failure must still
        surface as RuntimeError rather than being masked by the retry error."""
        provider = DockerCodeExecToolProvider.from_image(
            "retry-hiccup:local",
            temp_base_dir=tmp_path,
        )

        mock_docker_client.images.get = MagicMock(
            side_effect=[
                ImageNotFound("not found"),
                APIError("500 daemon hiccup on retry"),
            ],
        )
        mock_docker_client.images.pull = MagicMock(
            side_effect=APIError("404 Client Error: pull access denied"),
        )

        provider._client = mock_docker_client  # noqa: SLF001 — short-circuits docker.from_env
        with patch("stirrup.tools.code_backends.docker.to_thread") as mock_to_thread:
            mock_to_thread.run_sync = AsyncMock(side_effect=lambda fn, *args: fn(*args))
            with pytest.raises(RuntimeError, match="Failed to pull Docker image"):
                await provider._prepare_image()  # noqa: SLF001

    def test_image_prep_lock_is_shared_per_image_name(self) -> None:
        """Providers targeting the same image name must share the same lock,
        but distinct image names must get distinct locks."""
        lock_a1 = DockerCodeExecToolProvider._get_image_lock("shared-name:tag")  # noqa: SLF001
        lock_a2 = DockerCodeExecToolProvider._get_image_lock("shared-name:tag")  # noqa: SLF001
        lock_b = DockerCodeExecToolProvider._get_image_lock("other-name:tag")  # noqa: SLF001

        assert lock_a1 is lock_a2
        assert lock_a1 is not lock_b
