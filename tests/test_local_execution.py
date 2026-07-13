"""Tests for LocalCodeExecToolProvider backend."""

import os
import subprocess
from pathlib import Path

import anyio
import pytest
from anyio.to_thread import run_sync

from stirrup.tools.code_backends.local import LocalCodeExecToolProvider


def _bash_recursively_expands_array_index(probe_dir: Path) -> bool:
    marker = probe_dir / "array-expansion-marker"
    env = os.environ.copy()
    env["STIRRUP_TEST_INDEX"] = "$(touch array-expansion-marker)"
    subprocess.run(
        ["bash", "-c", 'printf %s "${VALUES[STIRRUP_TEST_INDEX]}"'],
        capture_output=True,
        text=True,
        check=False,
        cwd=probe_dir,
        env=env,
    )
    supported = marker.exists()
    marker.unlink(missing_ok=True)
    return supported


class TestLocalCodeExecToolProvider:
    """Tests for LocalCodeExecToolProvider."""

    async def test_create_and_cleanup(self) -> None:
        """Test that temp directory is created and cleaned up properly."""
        provider = LocalCodeExecToolProvider()

        # Before entering context, temp_dir should be None
        assert provider.temp_dir is None

        async with provider as _:
            # During context, temp_dir should exist
            assert provider.temp_dir is not None
            assert provider.temp_dir.exists()
            assert provider.temp_dir.is_dir()
            temp_dir_path = provider.temp_dir

        # After context exit, temp_dir should be cleaned up
        assert not temp_dir_path.exists()

    async def test_run_command(self) -> None:
        """Test basic command execution with stdout, stderr, and exit code capture."""
        provider = LocalCodeExecToolProvider()

        async with provider as _:
            # Test stdout capture
            result = await provider.run_command("echo 'hello world'")
            assert result.exit_code == 0
            assert "hello world" in result.stdout
            assert result.stderr == ""
            assert result.error_kind is None

            # Test stderr capture
            result = await provider.run_command("echo 'error message' >&2")
            assert result.exit_code == 0
            assert "error message" in result.stderr

            # Test non-zero exit code
            result = await provider.run_command("exit 42")
            assert result.exit_code == 42

    async def test_run_command_timeout(self) -> None:
        """Test that commands timeout correctly."""
        provider = LocalCodeExecToolProvider()

        async with provider as _:
            result = await provider.run_command("sleep 10", timeout=1)
            assert result.error_kind == "timeout"
            assert "timed out" in result.stderr.lower()

    async def test_run_command_timeout_kills_descendants(self) -> None:
        """Regression: a timed-out command must not leave orphaned grandchildren.

        Without start_new_session + killpg, bash's backgrounded descendants
        reparent to init and leak indefinitely. Uses a unique sleep duration
        as a marker so the check is robust to concurrent processes on the host.
        """
        marker = "919293"
        provider = LocalCodeExecToolProvider()
        async with provider as _:
            result = await provider.run_command(
                f"sleep {marker} & sleep {marker} & wait",
                timeout=1,
            )
            assert result.error_kind == "timeout"

        def list_survivors() -> list[str]:
            ps = subprocess.run(["ps", "-eo", "command"], capture_output=True, text=True, check=True)
            return [line for line in ps.stdout.splitlines() if f"sleep {marker}" in line]

        # Poll briefly for kernel to reap signalled descendants.
        survivors: list[str] = []
        for _ in range(10):
            await anyio.sleep(0.2)
            survivors = await run_sync(list_survivors)
            if not survivors:
                break
        assert not survivors, f"orphaned descendants after timeout: {survivors}"

    async def test_run_command_allowlist(self) -> None:
        """Test command allowlist enforcement."""
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo", r"^ls"])

        async with provider as _:
            # Allowed command should work
            result = await provider.run_command("echo 'allowed'")
            assert result.exit_code == 0
            assert result.error_kind is None

            # Disallowed command should be rejected
            result = await provider.run_command("cat /etc/passwd")
            assert result.error_kind == "command_not_allowed"
            assert "not allowed" in result.stderr.lower()

    async def test_run_command_allowlist_does_not_execute_chained_command(self) -> None:
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo"])

        async with provider:
            result = await provider.run_command("echo allowed; printf bypassed > forbidden.txt")
            forbidden_file_exists = await provider.file_exists("forbidden.txt")

        assert result.error_kind == "command_not_allowed"
        assert forbidden_file_exists is False

    async def test_run_command_allowlist_does_not_execute_ansi_c_quoted_array_assignment(
        self,
    ) -> None:
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo"])

        async with provider:
            result = await provider.run_command(r"echo[$'a\'b']=x touch forbidden.txt")
            forbidden_file_exists = await provider.file_exists("forbidden.txt")

        assert result.error_kind == "command_not_allowed"
        assert forbidden_file_exists is False

    @pytest.mark.parametrize(
        ("allowed_pattern", "command"),
        [
            (r".*", "MODE=test echo allowed"),
            (r"^echo", "echo=x touch forbidden.txt"),
            (r"^echo", "echo[0]=x touch forbidden.txt"),
            (r"^echo", "echo[1 + 1]=x touch forbidden.txt"),
            (r"^echo", "echo allowed && printf bypassed"),
            (r"^echo", "echo allowed || printf bypassed"),
            (r"^echo", "echo allowed | cat"),
            (r"^echo", "echo allowed > output.txt"),
            (r"^echo", "echo allowed < input.txt"),
            (r"^echo", "echo allowed\nprintf bypassed"),
            (r"^echo", "echo $(printf bypassed)"),
            (r"^echo", "echo `printf bypassed`"),
            (r"^echo", 'echo "$STIRRUP_TEST_VALUE"'),
            (r"^echo", 'echo "${VALUES[STIRRUP_TEST_INDEX]}"'),
            (r"^echo", "echo $?"),
            (r"^echo", "echo $[VALUES[STIRRUP_TEST_INDEX]]"),
            (r"^echo", r"echo $'it\'s safe'; touch forbidden.txt"),
            (r"^echo", 'echo "it\'s safe"; touch forbidden.txt'),
            (r"^echo", "echo $\\\n(touch forbidden.txt)"),
            (r"echo.*", "bash -c 'echo allowed; touch forbidden.txt'"),
        ],
    )
    async def test_run_command_allowlist_rejects_shell_features(
        self,
        allowed_pattern: str,
        command: str,
    ) -> None:
        provider = LocalCodeExecToolProvider(allowed_commands=[allowed_pattern])

        async with provider:
            result = await provider.run_command(command)

        assert result.error_kind == "command_not_allowed"

    @pytest.mark.parametrize(
        "command",
        [
            'echo["1"]=x touch forbidden.txt',
            "echo['1']=x touch forbidden.txt",
            r"echo[1\+1]=x touch forbidden.txt",
        ],
    )
    async def test_run_command_allowlist_rejects_quoted_or_escaped_array_assignments(
        self,
        command: str,
    ) -> None:
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo"])

        async with provider:
            result = await provider.run_command(command)
            side_effect_exists = await provider.file_exists("forbidden.txt")

        assert result.error_kind == "command_not_allowed"
        assert side_effect_exists is False

    @pytest.mark.parametrize(
        ("command", "expected_stdout"),
        [
            ("echo 'a;b && c || d | e > f < g\n$() `x`'", "a;b && c || d | e > f < g\n$() `x`\n"),
            ('echo "it\'s ; literal"', "it's ; literal\n"),
            (r"echo $'it\'s; literal'", "it's; literal\n"),
            (r"echo a\;b \$VALUE \${VALUE}", "a;b $VALUE ${VALUE}\n"),
            ("ec\\\nho allowed", "allowed\n"),
        ],
    )
    async def test_run_command_allowlist_allows_literal_shell_characters(
        self,
        command: str,
        expected_stdout: str,
    ) -> None:
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo"])

        async with provider:
            result = await provider.run_command(command)

        assert result.error_kind is None
        assert result.stdout == expected_stdout

    async def test_run_command_allowlist_blocks_recursive_array_expansion_side_effect(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not await run_sync(_bash_recursively_expands_array_index, tmp_path):
            pytest.skip("installed Bash does not recursively expand array index values")

        monkeypatch.setenv("STIRRUP_TEST_INDEX", "$(touch forbidden.txt)")
        provider = LocalCodeExecToolProvider(allowed_commands=[r"^echo"])

        async with provider:
            result = await provider.run_command('echo "${VALUES[STIRRUP_TEST_INDEX]}"')
            side_effect_exists = await provider.file_exists("forbidden.txt")

        assert result.error_kind == "command_not_allowed"
        assert side_effect_exists is False

    async def test_save_output_files(self, temp_output_dir: Path) -> None:
        """Test saving files from the execution environment."""
        provider = LocalCodeExecToolProvider()

        async with provider as _:
            # Create a file in the temp directory
            await provider.run_command("echo 'test content' > output.txt")

            # Save the file
            result = await provider.save_output_files(["output.txt"], temp_output_dir)
            assert len(result.saved) == 1
            assert result.saved[0].source_path == "output.txt"
            assert result.saved[0].output_path == temp_output_dir / "output.txt"
            assert (temp_output_dir / "output.txt").read_text().strip() == "test content"

            # Original file should be moved (not exist in temp)
            assert provider.temp_dir is not None
            assert not (provider.temp_dir / "output.txt").exists()

            # Test failure case - non-existent file
            result = await provider.save_output_files(["nonexistent.txt"], temp_output_dir)
            assert len(result.failed) == 1
            assert "nonexistent.txt" in result.failed

    async def test_save_output_files_preserves_nested_paths(self, temp_output_dir: Path) -> None:
        """Files with the same basename retain their relative directory identity."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("left/report.txt", b"LEFT")
            await provider.write_file_bytes("right/report.txt", b"RIGHT")

            result = await provider.save_output_files(
                ["left/report.txt", "right/report.txt"],
                temp_output_dir,
            )

        assert [saved.output_path for saved in result.saved] == [
            temp_output_dir / "left" / "report.txt",
            temp_output_dir / "right" / "report.txt",
        ]
        assert (temp_output_dir / "left" / "report.txt").read_bytes() == b"LEFT"
        assert (temp_output_dir / "right" / "report.txt").read_bytes() == b"RIGHT"

    @pytest.mark.skipif(os.name == "nt", reason="backslashes are path separators on Windows")
    async def test_save_output_files_preserves_posix_backslash_filename(self, temp_output_dir: Path) -> None:
        """A POSIX backslash filename remains distinct from the corresponding nested path."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes(r"left\report.txt", b"BACKSLASH")
            await provider.write_file_bytes("left/report.txt", b"NESTED")

            result = await provider.save_output_files(
                [r"left\report.txt", "left/report.txt"],
                temp_output_dir,
            )

        assert result.failed == {}
        assert (temp_output_dir / r"left\report.txt").read_bytes() == b"BACKSLASH"
        assert (temp_output_dir / "left" / "report.txt").read_bytes() == b"NESTED"

    @pytest.mark.skipif(os.name == "nt", reason="drive prefixes are reserved on Windows")
    async def test_save_output_files_preserves_posix_colon_filename(self, temp_output_dir: Path) -> None:
        """A valid POSIX relative filename containing a colon is saved unchanged."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("a:report.txt", b"COLON")

            result = await provider.save_output_files(["a:report.txt"], temp_output_dir)

        assert result.failed == {}
        assert (temp_output_dir / "a:report.txt").read_bytes() == b"COLON"

    async def test_save_output_files_preserves_absolute_path_beneath_root(self, temp_output_dir: Path) -> None:
        """Absolute local sandbox paths become relative to the sandbox root."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("nested/report.txt", b"REPORT")
            assert provider.temp_dir is not None

            result = await provider.save_output_files(
                [str(provider.temp_dir / "nested" / "report.txt")],
                temp_output_dir,
            )

        assert result.saved[0].output_path == temp_output_dir / "nested" / "report.txt"
        assert (temp_output_dir / "nested" / "report.txt").read_bytes() == b"REPORT"

    async def test_save_output_files_accepts_canonical_path_beneath_symlinked_root(
        self,
        tmp_path: Path,
    ) -> None:
        """A canonical host path keeps its suffix when the sandbox root uses an alias."""
        real_temp_root = tmp_path / "real-temp"
        real_temp_root.mkdir()
        temp_root_alias = tmp_path / "temp-alias"
        temp_root_alias.symlink_to(real_temp_root, target_is_directory=True)
        output_dir = tmp_path / "output"
        provider = LocalCodeExecToolProvider(temp_base_dir=temp_root_alias)

        async with provider:
            await provider.write_file_bytes("nested/report.txt", b"REPORT")
            assert provider.temp_dir is not None
            canonical_source = (provider.temp_dir / "nested" / "report.txt").resolve()
            assert canonical_source.is_relative_to(provider.temp_dir) is False

            result = await provider.save_output_files([str(canonical_source)], output_dir)

        saved_path = output_dir / "nested" / "report.txt"
        assert result.failed == {}
        assert result.saved[0].output_path == saved_path
        assert saved_path.read_bytes() == b"REPORT"

    async def test_save_output_files_accepts_macos_private_var_source_alias(self, tmp_path: Path) -> None:
        """The canonical /private/var source for a /var sandbox remains saveable on macOS."""
        if Path("/var").resolve() != Path("/private/var"):
            pytest.skip("requires the macOS /var -> /private/var alias")

        provider = LocalCodeExecToolProvider()
        output_dir = tmp_path / "output"

        async with provider:
            await provider.write_file_bytes("nested/report.txt", b"REPORT")
            assert provider.temp_dir is not None
            canonical_source = (provider.temp_dir / "nested" / "report.txt").resolve()
            if canonical_source == provider.temp_dir / "nested" / "report.txt":
                pytest.skip("the configured temporary directory does not use /var")

            result = await provider.save_output_files([str(canonical_source)], output_dir)

        saved_path = output_dir / "nested" / "report.txt"
        assert result.failed == {}
        assert result.saved[0].output_path == saved_path
        assert saved_path.read_bytes() == b"REPORT"

    async def test_save_output_files_preserves_canonical_path_across_environments(self, tmp_path: Path) -> None:
        """Cross-environment transfer accepts a canonical source beneath an aliased root."""
        real_temp_root = tmp_path / "real-temp"
        real_temp_root.mkdir()
        temp_root_alias = tmp_path / "temp-alias"
        temp_root_alias.symlink_to(real_temp_root, target_is_directory=True)
        source = LocalCodeExecToolProvider(temp_base_dir=temp_root_alias)
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            await source.write_file_bytes("nested/report.txt", b"REPORT")
            assert source.temp_dir is not None
            canonical_source = (source.temp_dir / "nested" / "report.txt").resolve()

            result = await source.save_output_files(
                [str(canonical_source)],
                "artifacts",
                dest_env=destination,
            )

            assert await source.file_exists("nested/report.txt") is True
            assert await destination.read_file_bytes("artifacts/nested/report.txt") == b"REPORT"

        assert result.failed == {}
        assert result.saved[0].output_path == Path("artifacts/nested/report.txt")

    @pytest.mark.parametrize(
        "source_path",
        (
            [r"C:\outside\report.txt", r"\\server\share\outside\report.txt"]
            if os.name == "nt"
            else ["/outside/report.txt"]
        ),
    )
    async def test_save_output_files_rejects_unknown_absolute_paths(
        self,
        temp_output_dir: Path,
        source_path: str,
    ) -> None:
        """Absolute paths outside the local sandbox root are not flattened into output."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            result = await provider.save_output_files([source_path], temp_output_dir)

        assert result.saved == []
        assert source_path in result.failed
        assert "outside known execution roots" in result.failed[source_path]
        assert not (temp_output_dir / "report.txt").exists()

    async def test_save_output_files_dereferences_source_symlink(self, temp_output_dir: Path) -> None:
        """A saved symlink artifact retains its in-sandbox target content after cleanup."""
        provider = LocalCodeExecToolProvider()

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

    @pytest.mark.parametrize(
        "paths",
        [
            ["targets/report.txt", "linked/report.txt"],
            ["linked/report.txt", "targets/report.txt"],
        ],
    )
    async def test_save_output_files_snapshots_symlink_and_target_before_cleanup(
        self,
        temp_output_dir: Path,
        paths: list[str],
    ) -> None:
        """A requested symlink and its target both survive regardless of request order."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            assert provider.temp_dir is not None
            target = provider.temp_dir / "targets" / "report.txt"
            target.parent.mkdir()
            target.write_bytes(b"REPORT")
            source = provider.temp_dir / "linked" / "report.txt"
            source.parent.mkdir()
            source.symlink_to(Path("../targets/report.txt"))

            result = await provider.save_output_files(paths, temp_output_dir)

        assert len(result.saved) == 2
        assert result.failed == {}
        assert (temp_output_dir / "targets" / "report.txt").read_bytes() == b"REPORT"
        assert (temp_output_dir / "linked" / "report.txt").read_bytes() == b"REPORT"

    @pytest.mark.parametrize(
        "paths",
        [
            ["real/report.txt", "alias/report.txt"],
            ["alias/report.txt", "real/report.txt"],
        ],
    )
    async def test_save_output_files_deduplicates_cleanup_through_symlinked_parent(
        self,
        temp_output_dir: Path,
        paths: list[str],
    ) -> None:
        """Lexical aliases through a directory symlink both save without duplicate cleanup."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            assert provider.temp_dir is not None
            target = provider.temp_dir / "real" / "report.txt"
            target.parent.mkdir()
            target.write_bytes(b"REPORT")
            (provider.temp_dir / "alias").symlink_to(Path("real"), target_is_directory=True)

            result = await provider.save_output_files(paths, temp_output_dir)

            assert target.exists() is False

        assert len(result.saved) == 2
        assert result.failed == {}
        assert (temp_output_dir / "real" / "report.txt").read_bytes() == b"REPORT"
        assert (temp_output_dir / "alias" / "report.txt").read_bytes() == b"REPORT"

    async def test_save_output_files_cleans_distinct_hard_link_entries(self, temp_output_dir: Path) -> None:
        """Hard links share content identity but remain distinct source entries to clean."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            assert provider.temp_dir is not None
            first = provider.temp_dir / "links" / "first.txt"
            first.parent.mkdir()
            first.write_bytes(b"REPORT")
            second = provider.temp_dir / "links" / "second.txt"
            second.hardlink_to(first)

            result = await provider.save_output_files(
                ["links/first.txt", "links/second.txt"],
                temp_output_dir,
            )

            assert first.exists() is False
            assert second.exists() is False

        assert len(result.saved) == 2
        assert result.failed == {}
        assert (temp_output_dir / "links" / "first.txt").read_bytes() == b"REPORT"
        assert (temp_output_dir / "links" / "second.txt").read_bytes() == b"REPORT"

    async def test_save_output_files_keeps_destination_when_output_is_sandbox_root(self) -> None:
        """Saving onto the source entry does not delete the reported destination."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("report.txt", b"REPORT")
            assert provider.temp_dir is not None

            result = await provider.save_output_files(["report.txt"], provider.temp_dir)

            saved_path = provider.temp_dir / "report.txt"
            assert result.failed == {}
            assert result.saved[0].output_path == saved_path
            assert saved_path.read_bytes() == b"REPORT"

    @pytest.mark.parametrize(
        "paths",
        [
            ["report.txt", "artifacts/report.txt"],
            ["artifacts/report.txt", "report.txt"],
        ],
    )
    async def test_save_output_files_keeps_destinations_in_overlapping_descendant(
        self,
        paths: list[str],
    ) -> None:
        """A source entry that becomes another saved destination is not cleaned."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("report.txt", b"ROOT")
            await provider.write_file_bytes("artifacts/report.txt", b"NESTED")
            assert provider.temp_dir is not None
            output_dir = provider.temp_dir / "artifacts"

            result = await provider.save_output_files(paths, output_dir)

            root_destination = output_dir / "report.txt"
            nested_destination = output_dir / "artifacts" / "report.txt"
            assert result.failed == {}
            assert root_destination.read_bytes() == b"ROOT"
            assert nested_destination.read_bytes() == b"NESTED"
            assert (provider.temp_dir / "report.txt").exists() is False

    async def test_save_output_files_keeps_destination_through_directory_alias(self, tmp_path: Path) -> None:
        """A symlinked output root cannot make cleanup unlink the saved entry."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("report.txt", b"REPORT")
            assert provider.temp_dir is not None
            output_alias = tmp_path / "output-alias"
            output_alias.symlink_to(provider.temp_dir, target_is_directory=True)

            result = await provider.save_output_files(["report.txt"], output_alias)

            saved_path = output_alias / "report.txt"
            assert result.failed == {}
            assert result.saved[0].output_path == saved_path
            assert saved_path.read_bytes() == b"REPORT"
            assert (provider.temp_dir / "report.txt").read_bytes() == b"REPORT"

    async def test_save_output_files_keeps_destination_through_leaf_symlink(self) -> None:
        """Cleanup cannot leave a reported in-root destination symlink dangling."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("artifacts/report.txt", b"REPORT")
            assert provider.temp_dir is not None
            output_dir = provider.temp_dir / "artifacts"
            saved_path = output_dir / "artifacts" / "report.txt"
            saved_path.parent.mkdir()
            saved_path.symlink_to(Path("../report.txt"))

            result = await provider.save_output_files(["artifacts/report.txt"], output_dir)

            assert result.failed == {}
            assert result.saved[0].output_path == saved_path
            assert saved_path.read_bytes() == b"REPORT"
            assert (output_dir / "report.txt").read_bytes() == b"REPORT"

    async def test_save_output_files_keeps_source_hard_linking_saved_destination(self, tmp_path: Path) -> None:
        """Cleanup preserves a source entry sharing the saved destination's inode."""
        provider = LocalCodeExecToolProvider()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        async with provider:
            await provider.write_file_bytes("report.txt", b"REPORT")
            assert provider.temp_dir is not None
            source = provider.temp_dir / "report.txt"
            destination = output_dir / "report.txt"
            destination.hardlink_to(source)

            result = await provider.save_output_files(["report.txt"], output_dir)

            assert result.failed == {}
            assert destination.read_bytes() == b"REPORT"
            assert source.read_bytes() == b"REPORT"

    async def test_save_output_files_rejects_source_symlink_outside_sandbox(self, tmp_path: Path) -> None:
        """Dereferencing a source symlink cannot read a target outside the sandbox."""
        provider = LocalCodeExecToolProvider()
        outside = tmp_path / "outside.txt"
        output_dir = tmp_path / "output"
        outside.write_bytes(b"SECRET")

        async with provider:
            assert provider.temp_dir is not None
            (provider.temp_dir / "escape.txt").symlink_to(outside)
            result = await provider.save_output_files(["escape.txt"], output_dir)

        assert result.saved == []
        assert "escape.txt" in result.failed
        assert outside.read_bytes() == b"SECRET"
        assert not (output_dir / "escape.txt").exists()

    async def test_save_output_files_rejects_source_traversal(self, temp_output_dir: Path) -> None:
        """Lexical traversal is rejected even when it resolves inside the sandbox."""
        provider = LocalCodeExecToolProvider()

        async with provider:
            await provider.write_file_bytes("report.txt", b"REPORT")
            result = await provider.save_output_files(["nested/../report.txt"], temp_output_dir)

            assert "nested/../report.txt" in result.failed
            assert await provider.file_exists("report.txt") is True

        assert result.saved == []
        assert not (temp_output_dir / "report.txt").exists()

    async def test_save_output_files_rejects_symlink_escape(self, tmp_path: Path) -> None:
        """A destination subdirectory symlink cannot redirect output outside the requested directory."""
        provider = LocalCodeExecToolProvider()
        output_dir = tmp_path / "output"
        outside_dir = tmp_path / "outside"
        output_dir.mkdir()
        outside_dir.mkdir()
        (output_dir / "nested").symlink_to(outside_dir, target_is_directory=True)

        async with provider:
            await provider.write_file_bytes("nested/report.txt", b"REPORT")
            result = await provider.save_output_files(["nested/report.txt"], output_dir)

            assert await provider.file_exists("nested/report.txt") is True

        assert result.saved == []
        assert "nested/report.txt" in result.failed
        assert not (outside_dir / "report.txt").exists()

    async def test_save_output_files_preserves_paths_across_environments(self) -> None:
        """The base cross-environment transfer keeps source-relative directories."""
        source = LocalCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            await source.write_file_bytes("left/report.txt", b"LEFT")
            await source.write_file_bytes("right/report.txt", b"RIGHT")

            result = await source.save_output_files(
                ["left/report.txt", "right/report.txt"],
                "artifacts",
                dest_env=destination,
            )

            assert await destination.read_file_bytes("artifacts/left/report.txt") == b"LEFT"
            assert await destination.read_file_bytes("artifacts/right/report.txt") == b"RIGHT"

        assert [saved.output_path for saved in result.saved] == [
            Path("artifacts/left/report.txt"),
            Path("artifacts/right/report.txt"),
        ]

    @pytest.mark.skipif(os.name == "nt", reason="Windows-looking names are not relative Windows paths")
    @pytest.mark.parametrize("source_path", [r"C:\report.txt", "C:/report.txt"])
    async def test_save_output_files_preserves_windows_looking_posix_paths(
        self,
        tmp_path: Path,
        source_path: str,
    ) -> None:
        """POSIX files keep their names even when the text resembles a Windows path."""
        provider = LocalCodeExecToolProvider()
        output_dir = tmp_path / "output"

        async with provider:
            await provider.write_file_bytes(source_path, b"REPORT")
            result = await provider.save_output_files([source_path], output_dir)

        assert result.failed == {}
        assert (output_dir / source_path).read_bytes() == b"REPORT"

    async def test_save_output_files_preserves_known_root_absolute_path_across_environments(self) -> None:
        """A source absolute path beneath its sandbox root stays source-relative in transfer."""
        source = LocalCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            await source.write_file_bytes("nested/report.txt", b"REPORT")
            assert source.temp_dir is not None
            source_path = str(source.temp_dir / "nested" / "report.txt")

            result = await source.save_output_files(
                [source_path],
                "artifacts",
                dest_env=destination,
            )

            assert await destination.read_file_bytes("artifacts/nested/report.txt") == b"REPORT"

        assert result.saved[0].output_path == Path("artifacts/nested/report.txt")

    @pytest.mark.parametrize(
        "source_path",
        (
            [r"C:\outside\report.txt", r"\\server\share\outside\report.txt"]
            if os.name == "nt"
            else ["/outside/report.txt"]
        ),
    )
    async def test_save_output_files_rejects_unknown_absolute_path_across_environments(
        self,
        source_path: str,
    ) -> None:
        """Cross-environment transfer rejects absolute sources outside known roots."""
        source = LocalCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            result = await source.save_output_files(
                [source_path],
                "artifacts",
                dest_env=destination,
            )

        assert result.saved == []
        assert source_path in result.failed
        assert "outside known execution roots" in result.failed[source_path]

    async def test_save_output_files_rejects_cross_environment_symlink_escape(self) -> None:
        """The destination provider enforces containment beneath the requested output directory."""
        source = LocalCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            await source.write_file_bytes("nested/report.txt", b"REPORT")
            assert destination.temp_dir is not None
            output_dir = destination.temp_dir / "artifacts"
            outside_dir = destination.temp_dir / "outside"
            output_dir.mkdir()
            outside_dir.mkdir()
            (output_dir / "nested").symlink_to(outside_dir, target_is_directory=True)

            result = await source.save_output_files(
                ["nested/report.txt"],
                "artifacts",
                dest_env=destination,
            )

            assert await source.file_exists("nested/report.txt") is True
            assert not (outside_dir / "report.txt").exists()

        assert result.saved == []
        assert "nested/report.txt" in result.failed

    async def test_save_output_files_rejects_cross_environment_canonical_collision(self) -> None:
        """Different in-root aliases cannot overwrite the same canonical destination."""
        source = LocalCodeExecToolProvider()
        destination = LocalCodeExecToolProvider()

        async with source, destination:
            await source.write_file_bytes("left/report.txt", b"LEFT")
            await source.write_file_bytes("right/report.txt", b"RIGHT")
            assert destination.temp_dir is not None
            output_dir = destination.temp_dir / "artifacts"
            shared_dir = output_dir / "shared"
            shared_dir.mkdir(parents=True)
            (output_dir / "left").symlink_to(shared_dir, target_is_directory=True)
            (output_dir / "right").symlink_to(shared_dir, target_is_directory=True)

            result = await source.save_output_files(
                ["left/report.txt", "right/report.txt"],
                "artifacts",
                dest_env=destination,
            )

            assert (shared_dir / "report.txt").read_bytes() == b"LEFT"

        assert len(result.saved) == 1
        assert "right/report.txt" in result.failed

    async def test_save_output_files_preserves_case_distinct_paths(self, tmp_path: Path) -> None:
        probe = tmp_path / "CaseProbe"
        probe.write_text("probe")
        if (tmp_path / "caseprobe").exists():
            pytest.skip("filesystem is case-insensitive")

        provider = LocalCodeExecToolProvider()
        output_dir = tmp_path / "output"
        async with provider:
            await provider.write_file_bytes("Report.txt", b"UPPER")
            await provider.write_file_bytes("report.txt", b"lower")
            result = await provider.save_output_files(["Report.txt", "report.txt"], output_dir)

        assert result.failed == {}
        assert {path.name for path in output_dir.iterdir()} == {"Report.txt", "report.txt"}
        assert sorted(path.read_bytes() for path in output_dir.iterdir()) == [b"UPPER", b"lower"]

    async def test_upload_files(self, sample_file: Path, sample_dir: Path) -> None:
        """Test uploading files to the execution environment."""
        provider = LocalCodeExecToolProvider()

        async with provider as _:
            assert provider.temp_dir is not None
            # Upload single file
            result = await provider.upload_files(sample_file)
            assert len(result.uploaded) == 1
            assert result.uploaded[0].source_path == sample_file
            uploaded_path = provider.temp_dir / sample_file.name
            assert uploaded_path.exists()
            assert uploaded_path.read_text() == "Hello, World!"

            # Upload directory
            result = await provider.upload_files(sample_dir)
            assert len(result.uploaded) == 3  # file1.txt, file2.txt, subdir/file3.txt
            assert (provider.temp_dir / sample_dir.name / "file1.txt").exists()
            assert (provider.temp_dir / sample_dir.name / "subdir" / "file3.txt").exists()

            # Test failure case - non-existent file
            result = await provider.upload_files(Path("/nonexistent/file.txt"))
            assert len(result.failed) == 1

    async def test_file_exists(self) -> None:
        """Test file_exists method."""
        provider = LocalCodeExecToolProvider()

        async with provider as _:
            # Create a file
            await provider.run_command("echo 'test' > exists.txt")

            # File should exist
            assert await provider.file_exists("exists.txt") is True

            # Non-existent file should return False
            assert await provider.file_exists("nonexistent.txt") is False

            # Directory should return False (only files)
            await provider.run_command("mkdir testdir")
            assert await provider.file_exists("testdir") is False
