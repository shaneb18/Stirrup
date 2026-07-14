"""Tests for E2BCodeExecToolProvider backend."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

# Skip all tests in this module if e2b package is not installed
pytest.importorskip("e2b_code_interpreter")

from e2b import InvalidArgumentException, TimeoutException
from e2b.sandbox.filesystem.filesystem import FileType
from e2b_code_interpreter import CommandExitException

from stirrup.core.cache import CacheManager, CacheState
from stirrup.tools.code_backends.e2b import E2BCodeExecToolProvider
from stirrup.tools.code_backends.local import LocalCodeExecToolProvider


def _mock_file_info(
    *,
    path: str = "",
    symlink_target: str | None = None,
    file_type: FileType = FileType.FILE,
    mode: int = 0o644,
) -> MagicMock:
    info = MagicMock()
    info.path = path
    info.type = file_type
    info.symlink_target = symlink_target
    info.mode = mode
    return info


def _is_case_sensitive(directory: Path) -> bool:
    probe = directory / "StirrupCaseProbe"
    probe.write_text("probe")
    try:
        return not (directory / "stirrupcaseprobe").exists()
    finally:
        probe.unlink()


@pytest.fixture
def mock_sandbox() -> MagicMock:
    """Create a mock E2B AsyncSandbox."""
    sandbox = MagicMock()
    sandbox.kill = AsyncMock()

    # Mock commands API
    sandbox.commands = MagicMock()
    mock_result = MagicMock()
    mock_result.exit_code = 0
    mock_result.stdout = "hello world"
    mock_result.stderr = ""
    sandbox.commands.run = AsyncMock(return_value=mock_result)

    # Mock files API
    sandbox.files = MagicMock()
    sandbox.files.exists = AsyncMock(return_value=True)
    sandbox.files.write = AsyncMock()
    sandbox.files.read = AsyncMock(return_value=b"file content")

    mock_file_info = _mock_file_info()
    sandbox.files.get_info = AsyncMock(return_value=mock_file_info)

    return sandbox


@pytest.mark.e2b
class TestE2BCodeExecToolProvider:
    """Tests for E2BCodeExecToolProvider."""

    async def test_create_and_cleanup(self, mock_sandbox: MagicMock) -> None:
        """Test sandbox creation and cleanup."""
        provider = E2BCodeExecToolProvider(timeout=300)

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                assert provider._sbx is not None  # noqa: SLF001

            # Verify sandbox was killed on cleanup
            mock_sandbox.kill.assert_called_once()

    async def test_run_command(self, mock_sandbox: MagicMock) -> None:
        """Test basic command execution."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                result = await provider.run_command("echo 'hello world'")

                assert result.exit_code == 0
                assert result.stdout == "hello world"
                assert result.stderr == ""
                assert result.error_kind is None
                mock_sandbox.commands.run.assert_called()

    async def test_run_command_exceptions(self, mock_sandbox: MagicMock) -> None:
        """Test handling of E2B-specific exceptions."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                # Test CommandExitException (non-zero exit)
                mock_sandbox.commands.run = AsyncMock(
                    side_effect=CommandExitException(stderr="error", stdout="out", exit_code=1, error=None)
                )
                result = await provider.run_command("false")
                assert result.exit_code == 1
                assert result.stdout == "out"
                assert result.stderr == "error"

                # Test InvalidArgumentException
                mock_sandbox.commands.run = AsyncMock(side_effect=InvalidArgumentException("invalid"))
                result = await provider.run_command("bad\x00command")
                assert result.error_kind == "invalid_argument"

                # Test TimeoutException
                mock_sandbox.commands.run = AsyncMock(side_effect=TimeoutException("timeout"))
                result = await provider.run_command("sleep 1000")
                assert result.error_kind == "timeout"

    async def test_run_command_allowlist(self, mock_sandbox: MagicMock) -> None:
        """Test command allowlist enforcement."""
        provider = E2BCodeExecToolProvider(allowed_commands=[r"^echo", r"^python"])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                # Allowed command
                result = await provider.run_command("echo 'allowed'")
                assert result.error_kind is None

                # Disallowed command
                result = await provider.run_command("rm -rf /")
                assert result.error_kind == "command_not_allowed"

    async def test_export_managed_snapshot_preserves_entries(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Remote snapshots materialize files and empty directories."""
        provider = E2BCodeExecToolProvider()
        provider._sbx = mock_sandbox  # noqa: SLF001
        mock_sandbox.commands.run.return_value.stdout = ""
        mock_sandbox.files.list = AsyncMock(
            side_effect=lambda path: {
                "/home/user": [
                    _mock_file_info(path="/home/user/empty", file_type=FileType.DIR, mode=0o750),
                    _mock_file_info(path="/home/user/value.txt", mode=0o751),
                ],
                "/home/user/empty": [],
            }[path]
        )
        mock_sandbox.files.read = AsyncMock(return_value=b"cached")

        snapshot = tmp_path / "snapshot"
        await provider.export_managed_snapshot(snapshot)

        assert (snapshot / "empty").is_dir()
        assert (snapshot / "value.txt").read_bytes() == b"cached"

    async def test_export_managed_snapshot_rejects_unsupported_entry(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """E2B refuses to select a snapshot it cannot later reproduce."""
        provider = E2BCodeExecToolProvider()
        provider._sbx = mock_sandbox  # noqa: SLF001
        mock_sandbox.commands.run.return_value.stdout = "/home/user/unsupported-link\n"
        mock_sandbox.files.list = AsyncMock()

        with pytest.raises(ValueError, match="unsupported entry"):
            await provider.export_managed_snapshot(tmp_path / "snapshot")

        mock_sandbox.files.list.assert_not_awaited()

    async def test_export_managed_snapshot_preserves_or_rejects_case_distinct_files(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A host snapshot never silently collapses distinct remote paths."""
        provider = E2BCodeExecToolProvider()
        provider._sbx = mock_sandbox  # noqa: SLF001
        mock_sandbox.commands.run.return_value.stdout = ""
        mock_sandbox.files.list = AsyncMock(
            return_value=[
                _mock_file_info(path="/home/user/CaseName.txt"),
                _mock_file_info(path="/home/user/casename.txt"),
            ]
        )
        mock_sandbox.files.read = AsyncMock(
            side_effect=lambda path, **_kwargs: {
                "/home/user/CaseName.txt": b"UPPER",
                "/home/user/casename.txt": b"lower",
            }[path]
        )
        snapshot = tmp_path / "snapshot"

        if _is_case_sensitive(tmp_path):
            await provider.export_managed_snapshot(snapshot)
            assert (snapshot / "CaseName.txt").read_bytes() == b"UPPER"
            assert (snapshot / "casename.txt").read_bytes() == b"lower"
        else:
            with pytest.raises(ValueError, match="collides on the destination filesystem"):
                await provider.export_managed_snapshot(snapshot)

    async def test_snapshot_permissions_survive_cache_generation_copy_and_restore(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Restrictive remote modes do not make the locally cached snapshot unreadable."""
        source = E2BCodeExecToolProvider()
        source._sbx = mock_sandbox  # noqa: SLF001
        mock_sandbox.commands.run.return_value.stdout = ""
        mock_sandbox.files.list = AsyncMock(
            side_effect=lambda path: {
                "/home/user": [
                    _mock_file_info(path="/home/user/locked", file_type=FileType.DIR, mode=0o111),
                    _mock_file_info(path="/home/user/run.sh", mode=0o111),
                ],
                "/home/user/locked": [
                    _mock_file_info(path="/home/user/locked/secret.bin", mode=0o000),
                ],
            }[path]
        )
        mock_sandbox.files.read = AsyncMock(
            side_effect=lambda path, **_kwargs: {
                "/home/user/locked/secret.bin": b"secret",
                "/home/user/run.sh": b"#!/bin/sh\n",
            }[path]
        )

        exported = tmp_path / "exported"
        await source.export_managed_snapshot(exported)

        cache = CacheManager(cache_base_dir=tmp_path / "cache")
        task_hash = "permission-round-trip"
        cache.save_state(
            task_hash,
            CacheState(msgs=[], full_msg_history=[], task_hash=task_hash),
            exported,
        )
        restored = tmp_path / "restored"
        assert cache.load_state(task_hash, restore_files_to=restored) is not None
        assert (restored / "locked" / "secret.bin").read_bytes() == b"secret"
        assert (restored / "run.sh").read_bytes() == b"#!/bin/sh\n"

        target_sandbox = MagicMock()
        target_sandbox.files = MagicMock()
        target_sandbox.files.list = AsyncMock(return_value=[])
        target_sandbox.files.remove = AsyncMock()
        target_sandbox.files.make_dir = AsyncMock()
        target_sandbox.files.write = AsyncMock()
        target_sandbox.commands = MagicMock()
        target_sandbox.commands.run = AsyncMock(return_value=MagicMock(exit_code=0, stdout="", stderr=""))
        target = E2BCodeExecToolProvider()
        target._sbx = target_sandbox  # noqa: SLF001

        await target.replace_managed_snapshot(restored)

        target_sandbox.files.make_dir.assert_awaited_once()
        assert target_sandbox.files.make_dir.await_args.args == ("/home/user/locked",)
        assert target_sandbox.files.write.await_count == 2
        assert {entry.args[:2] for entry in target_sandbox.files.write.await_args_list} == {
            ("/home/user/locked/secret.bin", b"secret"),
            ("/home/user/run.sh", b"#!/bin/sh\n"),
        }
        assert target_sandbox.commands.run.await_count == 3
        assert {entry.args[0] for entry in target_sandbox.commands.run.await_args_list} == {
            "chmod 0 -- /home/user/locked/secret.bin",
            "chmod 111 -- /home/user/locked",
            "chmod 111 -- /home/user/run.sh",
        }

    async def test_export_managed_snapshot_rejects_reserved_metadata_path(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A user file cannot be overwritten by E2B snapshot metadata."""
        provider = E2BCodeExecToolProvider()
        provider._sbx = mock_sandbox  # noqa: SLF001
        mock_sandbox.commands.run.return_value.stdout = ""
        mock_sandbox.files.list = AsyncMock(
            return_value=[_mock_file_info(path="/home/user/.stirrup-e2b-snapshot.json")]
        )

        with pytest.raises(ValueError, match="reserved snapshot metadata path"):
            await provider.export_managed_snapshot(tmp_path / "snapshot")

    async def test_replace_managed_snapshot_rejects_malformed_metadata_before_clearing_remote_files(
        self,
        mock_sandbox: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Corrupt E2B metadata cannot clear a fresh sandbox before restore fails."""
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        (snapshot / ".stirrup-e2b-snapshot.json").write_text("{not json")
        mock_sandbox.files.list = AsyncMock(return_value=[])
        mock_sandbox.files.remove = AsyncMock()
        provider = E2BCodeExecToolProvider()
        provider._sbx = mock_sandbox  # noqa: SLF001

        with pytest.raises(ValueError, match="metadata"):
            await provider.replace_managed_snapshot(snapshot)

        mock_sandbox.files.list.assert_not_awaited()
        mock_sandbox.files.remove.assert_not_awaited()

    async def test_save_output_files(self, mock_sandbox: MagicMock, temp_output_dir: Path) -> None:
        """Test saving files from E2B sandbox."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                result = await provider.save_output_files(["/home/user/output.txt"], temp_output_dir)

                assert len(result.saved) == 1
                assert result.saved[0].source_path == "/home/user/output.txt"
                mock_sandbox.files.exists.assert_called()
                mock_sandbox.files.read.assert_called()

                # Test non-existent file
                mock_sandbox.files.exists = AsyncMock(return_value=False)
                result = await provider.save_output_files(["/nonexistent.txt"], temp_output_dir)
                assert len(result.failed) == 1

    async def test_save_output_files_preserves_nested_paths(
        self, mock_sandbox: MagicMock, temp_output_dir: Path
    ) -> None:
        """Relative and home-root absolute paths keep their sandbox directories."""
        provider = E2BCodeExecToolProvider()
        source_paths = ["left/report.txt", "right/report.txt", "/home/user/absolute/report.txt"]
        contents = {
            "/home/user/left/report.txt": b"LEFT",
            "/home/user/right/report.txt": b"RIGHT",
            "/home/user/absolute/report.txt": b"ABSOLUTE",
        }
        mock_sandbox.files.read = AsyncMock(side_effect=lambda path, **_kwargs: contents[path])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(source_paths, temp_output_dir)

        assert [saved.output_path for saved in result.saved] == [
            temp_output_dir / "left" / "report.txt",
            temp_output_dir / "right" / "report.txt",
            temp_output_dir / "absolute" / "report.txt",
        ]
        assert (temp_output_dir / "left" / "report.txt").read_bytes() == b"LEFT"
        assert (temp_output_dir / "right" / "report.txt").read_bytes() == b"RIGHT"
        assert (temp_output_dir / "absolute" / "report.txt").read_bytes() == b"ABSOLUTE"

    @pytest.mark.parametrize(
        "symlink_target",
        [
            "../targets/report.txt",
            "/home/user/targets/report.txt",
        ],
    )
    async def test_save_output_files_dereferences_symlink_within_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        symlink_target: str,
    ) -> None:
        """Relative and absolute in-root symlinks retain their requested output path."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/linked": _mock_file_info(file_type=FileType.DIR),
            "/home/user/linked/report.txt": _mock_file_info(symlink_target=symlink_target),
            "/home/user/targets": _mock_file_info(file_type=FileType.DIR),
            "/home/user/targets/report.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"REPORT")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["linked/report.txt"], temp_output_dir)

        assert result.failed == {}
        assert result.saved[0].output_path == temp_output_dir / "linked" / "report.txt"
        assert (temp_output_dir / "linked" / "report.txt").read_bytes() == b"REPORT"
        mock_sandbox.files.get_info.assert_any_await("/home/user/targets/report.txt")
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/targets/report.txt"

    @pytest.mark.parametrize(
        "symlink_target",
        [
            "../../../tmp/secret.txt",
            "/tmp/secret.txt",
        ],
    )
    async def test_save_output_files_rejects_symlink_outside_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        symlink_target: str,
    ) -> None:
        """Relative and absolute symlink escapes cannot be read into local output."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/linked": _mock_file_info(file_type=FileType.DIR),
            "/home/user/linked/report.txt": _mock_file_info(symlink_target=symlink_target),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["linked/report.txt"], temp_output_dir)

        assert result.saved == []
        assert "outside E2B execution root" in result.failed["linked/report.txt"]
        assert not (temp_output_dir / "linked" / "report.txt").exists()
        mock_sandbox.files.read.assert_not_called()

    async def test_save_output_files_resolves_symlink_chain_within_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
    ) -> None:
        """Every target in a supported in-root symlink chain is validated before reading."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/links": _mock_file_info(file_type=FileType.DIR),
            "/home/user/links/report.txt": _mock_file_info(symlink_target="intermediate.txt"),
            "/home/user/links/intermediate.txt": _mock_file_info(symlink_target="../targets/report.txt"),
            "/home/user/targets": _mock_file_info(file_type=FileType.DIR),
            "/home/user/targets/report.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"REPORT")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["links/report.txt"], temp_output_dir)

        assert result.failed == {}
        assert (temp_output_dir / "links" / "report.txt").read_bytes() == b"REPORT"
        assert mock_sandbox.files.get_info.await_args_list == [
            call("/home/user/links"),
            call("/home/user/links/report.txt"),
            call("/home/user/links/intermediate.txt"),
            call("/home/user/targets"),
            call("/home/user/targets/report.txt"),
        ]
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/targets/report.txt"

    async def test_save_output_files_rejects_symlink_cycle(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
    ) -> None:
        """Cyclic E2B symlink metadata fails without reading either link."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/links": _mock_file_info(file_type=FileType.DIR),
            "/home/user/links/report.txt": _mock_file_info(symlink_target="intermediate.txt"),
            "/home/user/links/intermediate.txt": _mock_file_info(symlink_target="report.txt"),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["links/report.txt"], temp_output_dir)

        assert result.saved == []
        assert "symlink cycle" in result.failed["links/report.txt"]
        mock_sandbox.files.read.assert_not_called()

    @pytest.mark.parametrize(
        "paths",
        [
            ["targets/report.txt", "linked/report.txt"],
            ["linked/report.txt", "targets/report.txt"],
        ],
    )
    async def test_save_output_files_snapshots_symlink_and_target_independent_of_order(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        paths: list[str],
    ) -> None:
        """A requested E2B symlink and target both save regardless of request order."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/targets": _mock_file_info(file_type=FileType.DIR),
            "/home/user/targets/report.txt": _mock_file_info(),
            "/home/user/linked": _mock_file_info(file_type=FileType.DIR),
            "/home/user/linked/report.txt": _mock_file_info(symlink_target="../targets/report.txt"),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"REPORT")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(paths, temp_output_dir)

        assert len(result.saved) == 2
        assert result.failed == {}
        assert (temp_output_dir / "targets" / "report.txt").read_bytes() == b"REPORT"
        assert (temp_output_dir / "linked" / "report.txt").read_bytes() == b"REPORT"

    @pytest.mark.parametrize(
        ("symlink_target", "expected_saved"),
        [
            ("../targets/report.txt", True),
            ("/home/user/targets/report.txt", True),
            ("../../../tmp/secret.txt", False),
            ("/tmp/secret.txt", False),
        ],
    )
    async def test_cross_environment_save_validates_symlink_target_containment(
        self,
        mock_sandbox: MagicMock,
        symlink_target: str,
        expected_saved: bool,
    ) -> None:
        """Cross-environment output applies E2B metadata containment before reading."""
        source = E2BCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()
        metadata = {
            "/home/user/linked": _mock_file_info(file_type=FileType.DIR),
            "/home/user/linked/report.txt": _mock_file_info(symlink_target=symlink_target),
            "/home/user/targets": _mock_file_info(file_type=FileType.DIR),
            "/home/user/targets/report.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"REPORT")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with source, destination:
                result = await source.save_output_files(
                    ["linked/report.txt"],
                    "artifacts",
                    dest_env=destination,
                )

                if expected_saved:
                    assert await destination.read_file_bytes("artifacts/linked/report.txt") == b"REPORT"

        assert bool(result.saved) is expected_saved
        if expected_saved:
            mock_sandbox.files.get_info.assert_any_await("/home/user/targets/report.txt")
            assert mock_sandbox.files.read.await_args.args[0] == "/home/user/targets/report.txt"
        else:
            assert "outside E2B execution root" in result.failed["linked/report.txt"]
            mock_sandbox.files.read.assert_not_called()

    @pytest.mark.parametrize(
        "symlink_target",
        [
            "real",
            "/home/user/real",
        ],
    )
    async def test_save_output_files_resolves_parent_symlink_within_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        symlink_target: str,
    ) -> None:
        """A regular leaf beneath an in-root parent symlink reads the resolved target."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target=symlink_target, file_type=FileType.DIR),
            "/home/user/real": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/secret.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"SECRET")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["alias/secret.txt"], temp_output_dir)

        assert result.failed == {}
        assert (temp_output_dir / "alias" / "secret.txt").read_bytes() == b"SECRET"
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/real/secret.txt"

    @pytest.mark.parametrize(
        "symlink_target",
        [
            "../../tmp",
            "/tmp",
        ],
    )
    @pytest.mark.parametrize("cross_environment", [False, True])
    async def test_save_output_files_rejects_parent_symlink_outside_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        symlink_target: str,
        cross_environment: bool,
    ) -> None:
        """Direct and cross-environment saves reject a regular leaf beneath an escaping parent."""
        source = E2BCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target=symlink_target, file_type=FileType.DIR),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with source, destination:
                result = await source.save_output_files(
                    ["alias/secret.txt"],
                    "artifacts" if cross_environment else temp_output_dir,
                    dest_env=destination if cross_environment else None,
                )

        assert result.saved == []
        assert "outside E2B execution root" in result.failed["alias/secret.txt"]
        mock_sandbox.files.read.assert_not_called()

    async def test_save_output_files_resolves_grandparent_symlink_within_execution_root(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
    ) -> None:
        """A symlink with multiple remaining source components is resolved component by component."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target="real", file_type=FileType.DIR),
            "/home/user/real": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/nested": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/nested/secret.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"SECRET")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["alias/nested/secret.txt"], temp_output_dir)

        assert result.failed == {}
        assert (temp_output_dir / "alias" / "nested" / "secret.txt").read_bytes() == b"SECRET"
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/real/nested/secret.txt"

    async def test_save_output_files_resolves_parent_symlink_chain(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
    ) -> None:
        """An intermediate parent symlink chain is fully resolved before the leaf is read."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target="intermediate", file_type=FileType.DIR),
            "/home/user/intermediate": _mock_file_info(symlink_target="real", file_type=FileType.DIR),
            "/home/user/real": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/secret.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"SECRET")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["alias/secret.txt"], temp_output_dir)

        assert result.failed == {}
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/real/secret.txt"

    async def test_save_output_files_rejects_parent_symlink_cycle(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
    ) -> None:
        """A cycle in parent symlink metadata fails before the regular leaf is read."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target="intermediate", file_type=FileType.DIR),
            "/home/user/intermediate": _mock_file_info(symlink_target="alias", file_type=FileType.DIR),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(["alias/secret.txt"], temp_output_dir)

        assert result.saved == []
        assert "symlink cycle" in result.failed["alias/secret.txt"]
        mock_sandbox.files.read.assert_not_called()

    @pytest.mark.parametrize(
        "paths",
        [
            ["real/secret.txt", "alias/secret.txt"],
            ["alias/secret.txt", "real/secret.txt"],
        ],
    )
    async def test_save_output_files_resolves_parent_symlink_independent_of_order(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        paths: list[str],
    ) -> None:
        """A parent symlink and its target path both save regardless of request order."""
        provider = E2BCodeExecToolProvider()
        metadata = {
            "/home/user/real": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/secret.txt": _mock_file_info(),
            "/home/user/alias": _mock_file_info(symlink_target="real", file_type=FileType.DIR),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"SECRET")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files(paths, temp_output_dir)

        assert len(result.saved) == 2
        assert result.failed == {}
        assert (temp_output_dir / "real" / "secret.txt").read_bytes() == b"SECRET"
        assert (temp_output_dir / "alias" / "secret.txt").read_bytes() == b"SECRET"

    @pytest.mark.parametrize(
        "symlink_target",
        [
            "real",
            "/home/user/real",
        ],
    )
    async def test_cross_environment_save_resolves_parent_symlink_within_execution_root(
        self,
        mock_sandbox: MagicMock,
        symlink_target: str,
    ) -> None:
        """Cross-environment saves read an in-root parent symlink's resolved leaf."""
        source = E2BCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()
        metadata = {
            "/home/user/alias": _mock_file_info(symlink_target=symlink_target, file_type=FileType.DIR),
            "/home/user/real": _mock_file_info(file_type=FileType.DIR),
            "/home/user/real/secret.txt": _mock_file_info(),
        }
        mock_sandbox.files.get_info = AsyncMock(side_effect=lambda path: metadata[path])
        mock_sandbox.files.read = AsyncMock(return_value=b"SECRET")

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with source, destination:
                result = await source.save_output_files(
                    ["alias/secret.txt"],
                    "artifacts",
                    dest_env=destination,
                )
                assert await destination.read_file_bytes("artifacts/alias/secret.txt") == b"SECRET"

        assert result.failed == {}
        assert mock_sandbox.files.read.await_args.args[0] == "/home/user/real/secret.txt"

    async def test_save_output_files_rejects_traversal(self, mock_sandbox: MagicMock, temp_output_dir: Path) -> None:
        """Unsafe relative paths are rejected before the sandbox is read."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                traversal = await provider.save_output_files(["nested/../report.txt"], temp_output_dir)

        assert traversal.saved == []
        assert "nested/../report.txt" in traversal.failed
        mock_sandbox.files.read.assert_not_called()

    @pytest.mark.parametrize(
        "source_path",
        ["/outside/report.txt"],
    )
    async def test_save_output_files_rejects_unknown_absolute_paths(
        self,
        mock_sandbox: MagicMock,
        temp_output_dir: Path,
        source_path: str,
    ) -> None:
        """Absolute paths outside the E2B working root are not flattened into output."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider:
                result = await provider.save_output_files([source_path], temp_output_dir)

        assert result.saved == []
        assert source_path in result.failed
        assert "outside known execution roots" in result.failed[source_path]
        assert not (temp_output_dir / "report.txt").exists()
        mock_sandbox.files.read.assert_not_called()

    @pytest.mark.parametrize(
        ("first_name", "alias_name"),
        [
            ("Report.txt", "report.txt"),
            ("caf\N{LATIN SMALL LETTER E WITH ACUTE}.txt", "cafe\N{COMBINING ACUTE ACCENT}.txt"),
        ],
    )
    async def test_cross_environment_save_rejects_filesystem_alias_collision(
        self,
        mock_sandbox: MagicMock,
        first_name: str,
        alias_name: str,
    ) -> None:
        """Case and Unicode aliases resolving to one host file cannot overwrite."""
        source = E2BCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()
        mock_sandbox.files.read = AsyncMock(side_effect=[b"UPPER", b"lower"])

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with source, destination:
                assert destination.temp_dir is not None
                probe = destination.temp_dir / first_name
                probe.write_text("probe")
                if not (destination.temp_dir / alias_name).exists():
                    pytest.skip("filesystem does not alias these path spellings")
                probe.unlink()

                result = await source.save_output_files(
                    [first_name, alias_name],
                    "artifacts",
                    dest_env=destination,
                )

                assert await destination.read_file_bytes(f"artifacts/{first_name}") == b"UPPER"

        assert len(result.saved) == 1
        assert alias_name in result.failed

    async def test_upload_files(self, mock_sandbox: MagicMock, sample_file: Path, sample_dir: Path) -> None:
        """Test uploading files to E2B sandbox."""
        provider = E2BCodeExecToolProvider()

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ):
            async with provider as _:
                # Upload single file
                result = await provider.upload_files(sample_file)
                assert len(result.uploaded) == 1
                mock_sandbox.files.write.assert_called()

                # Upload directory
                mock_sandbox.files.write.reset_mock()
                result = await provider.upload_files(sample_dir)
                assert len(result.uploaded) == 3  # 3 files in sample_dir
                assert mock_sandbox.files.write.call_count == 3

    async def test_create_gate_is_entered_before_create(self, mock_sandbox: MagicMock) -> None:
        """A supplied create_gate is entered immediately before AsyncSandbox.create()."""
        events: list[str] = []

        class RecordingGate:
            async def __aenter__(self) -> RecordingGate:
                events.append("gate_enter")
                return self

            async def __aexit__(self, *_: object) -> None:
                events.append("gate_exit")

        async def fake_create(*_args: object, **_kwargs: object) -> MagicMock:
            events.append("create")
            return mock_sandbox

        provider = E2BCodeExecToolProvider(create_gate=RecordingGate())

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(side_effect=fake_create),
        ):
            async with provider as _:
                pass

        assert events == ["gate_enter", "create", "gate_exit"]

    async def test_no_create_gate_skips_gate_machinery(self, mock_sandbox: MagicMock) -> None:
        """With no gate, __aenter__ calls AsyncSandbox.create() directly."""
        provider = E2BCodeExecToolProvider()
        assert provider._create_gate is None  # noqa: SLF001

        with patch(
            "stirrup.tools.code_backends.e2b.AsyncSandbox.create",
            new=AsyncMock(return_value=mock_sandbox),
        ) as mock_create:
            async with provider as _:
                pass
            mock_create.assert_called_once()
