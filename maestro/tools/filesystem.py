"""Filesystem and shell tools for agents."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

from maestro.models import RiskLevel
from maestro.tools.base import ToolDef, ToolParam


def _resolve_safe(workspace: Path, relative: str) -> Path:
    """Resolve a path relative to workspace, rejecting escapes."""
    resolved = (workspace / relative).resolve()
    if not str(resolved).startswith(str(workspace.resolve())):
        raise ValueError(f"Path escapes workspace: {relative}")
    return resolved


def make_filesystem_tools(workspace: Path) -> list[ToolDef]:
    """Create filesystem tools scoped to the given workspace directory."""
    workspace = workspace.resolve()

    def read_file(path: str, offset: int = 0, limit: int = 0) -> str:
        target = _resolve_safe(workspace, path)
        if not target.is_file():
            return f"Error: not a file: {path}"
        try:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            if offset or limit:
                end = offset + limit if limit else len(lines)
                lines = lines[offset:end]
            return "\n".join(lines)
        except Exception as e:
            return f"Error reading {path}: {e}"

    def write_file(path: str, content: str) -> str:
        target = _resolve_safe(workspace, path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error writing {path}: {e}"

    def list_directory(path: str = ".") -> str:
        target = _resolve_safe(workspace, path)
        if not target.is_dir():
            return f"Error: not a directory: {path}"
        try:
            entries = sorted(target.iterdir())
            lines = []
            for e in entries:
                suffix = "/" if e.is_dir() else ""
                lines.append(f"{e.name}{suffix}")
            return "\n".join(lines) if lines else "(empty directory)"
        except Exception as e:
            return f"Error listing {path}: {e}"

    def search_files(pattern: str, path: str = ".") -> str:
        target = _resolve_safe(workspace, path)
        if not target.is_dir():
            return f"Error: not a directory: {path}"
        matches = []
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if fnmatch.fnmatch(f, pattern):
                    rel = os.path.relpath(os.path.join(root, f), workspace)
                    matches.append(rel)
        if not matches:
            return f"No files matching '{pattern}'"
        return "\n".join(sorted(matches)[:200])

    def search_content(pattern: str, path: str = ".", max_results: int = 50) -> str:
        target = _resolve_safe(workspace, path)
        if not target.is_dir():
            return f"Error: not a directory: {path}"
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"Invalid regex: {e}"
        results = []
        for root, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                fp = os.path.join(root, f)
                try:
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        for i, line in enumerate(fh, 1):
                            if regex.search(line):
                                rel = os.path.relpath(fp, workspace)
                                results.append(f"{rel}:{i}: {line.rstrip()}")
                                if len(results) >= max_results:
                                    return "\n".join(results)
                except (OSError, UnicodeDecodeError):
                    continue
        if not results:
            return f"No matches for '{pattern}'"
        return "\n".join(results)

    def execute_command(command: str, timeout: int = 30) -> str:
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=min(timeout, 120),
                cwd=workspace,
            )
            output = ""
            if result.stdout:
                output += result.stdout
            if result.stderr:
                output += ("\n" if output else "") + result.stderr
            if result.returncode != 0:
                output += f"\n(exit code: {result.returncode})"
            return output or "(no output)"
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s"
        except Exception as e:
            return f"Error running command: {e}"

    return [
        ToolDef(
            name="read_file",
            description="Read the contents of a file. Returns the text content.",
            params=[
                ToolParam(
                    name="path",
                    type="string",
                    description="File path relative to workspace",
                ),
                ToolParam(
                    name="offset",
                    type="integer",
                    description="Line offset to start reading from",
                    required=False,
                ),
                ToolParam(
                    name="limit",
                    type="integer",
                    description="Max number of lines to read",
                    required=False,
                ),
            ],
            handler=read_file,
            risk_level=RiskLevel.LOW,
        ),
        ToolDef(
            name="write_file",
            description="Create or overwrite a file with the given content.",
            params=[
                ToolParam(
                    name="path",
                    type="string",
                    description="File path relative to workspace",
                ),
                ToolParam(
                    name="content", type="string", description="Content to write"
                ),
            ],
            handler=write_file,
            risk_level=RiskLevel.MEDIUM,
        ),
        ToolDef(
            name="list_directory",
            description="List files and directories at the given path.",
            params=[
                ToolParam(
                    name="path",
                    type="string",
                    description="Directory path relative to workspace",
                    required=False,
                ),
            ],
            handler=list_directory,
            risk_level=RiskLevel.LOW,
        ),
        ToolDef(
            name="search_files",
            description="Search for files matching a glob pattern (e.g. '*.py', 'test_*.py').",
            params=[
                ToolParam(
                    name="pattern",
                    type="string",
                    description="Glob pattern to match filenames",
                ),
                ToolParam(
                    name="path",
                    type="string",
                    description="Directory to search in",
                    required=False,
                ),
            ],
            handler=search_files,
            risk_level=RiskLevel.LOW,
        ),
        ToolDef(
            name="search_content",
            description="Search file contents using a regex pattern. Returns matching lines with file paths and line numbers.",
            params=[
                ToolParam(
                    name="pattern",
                    type="string",
                    description="Regex pattern to search for",
                ),
                ToolParam(
                    name="path",
                    type="string",
                    description="Directory to search in",
                    required=False,
                ),
                ToolParam(
                    name="max_results",
                    type="integer",
                    description="Maximum number of matches",
                    required=False,
                ),
            ],
            handler=search_content,
            risk_level=RiskLevel.LOW,
        ),
        ToolDef(
            name="execute_command",
            description="Run a shell command in the workspace directory. Use for build, test, git, or other CLI operations.",
            params=[
                ToolParam(
                    name="command",
                    type="string",
                    description="Shell command to execute",
                ),
                ToolParam(
                    name="timeout",
                    type="integer",
                    description="Timeout in seconds (max 120)",
                    required=False,
                ),
            ],
            handler=execute_command,
            risk_level=RiskLevel.HIGH,
        ),
    ]
