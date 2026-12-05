"""Export current public files into a fresh, uncommitted repository.

Run from the project root with ``uv run python -m scripts.prepare_release``.
The outer development repository, its index and its history are never changed.
Ignored tracked files are excluded too; ``git archive`` would retain them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_NAME = "release-manifest.json"


class ReleaseExportError(ValueError):
    """The source or destination is unsafe to export."""


@dataclass(frozen=True)
class ReleaseFile:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ReleaseManifest:
    schema_version: int
    history_strategy: str
    files: tuple[ReleaseFile, ...]


def _git(directory: Path, *args: str, stdin: bytes | None = None) -> bytes:
    env = os.environ.copy()
    # A caller's alternate index/worktree must not redirect these operations.
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_LITERAL_PATHSPECS",
    ):
        env.pop(key, None)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    result = subprocess.run(
        ["git", "-C", str(directory), *args],
        input=stdin,
        capture_output=True,
        env=env,
        check=False,
    )
    allowed_codes = (0, 1) if args[0] == "check-ignore" else (0,)
    if result.returncode not in allowed_codes:
        raise ReleaseExportError(
            f"Git {args[0]} failed; no source history or index was modified."
        )
    return result.stdout


def _assert_no_links(path: Path, boundary: Path) -> None:
    try:
        parts = path.relative_to(boundary).parts
    except ValueError as exc:
        raise ReleaseExportError("Path is outside the permitted project.") from exc
    current = boundary
    for part in (None, *parts):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        reparse = getattr(info, "st_file_attributes", 0) & getattr(
            stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400
        )
        if stat.S_ISLNK(info.st_mode) or reparse:
            raise ReleaseExportError(
                "Symbolic links and reparse points are not exported."
            )


def _public_files(source: Path) -> tuple[Path, ...]:
    candidates = set(
        _git(
            source,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            ".",
        ).split(b"\0")
    ) - {b""}
    if not candidates:
        raise ReleaseExportError("No Git-managed project files found.")
    ignored = set(
        _git(
            source,
            "check-ignore",
            "--no-index",
            "-z",
            "--stdin",
            stdin=b"\0".join(sorted(candidates)) + b"\0",
        ).split(b"\0")
    )
    files = []
    for raw_path in sorted(candidates - ignored):
        relative = Path(raw_path.decode("utf-8"))
        if (
            relative.is_absolute()
            or relative.drive
            or ".." in relative.parts
            or "\\" in raw_path.decode("utf-8")
        ):
            raise ReleaseExportError("Invalid project-relative Git path.")
        folded_parts = tuple(part.casefold() for part in relative.parts)
        if ".git" in folded_parts or folded_parts[0] == "release-staging":
            continue
        if relative.as_posix() == MANIFEST_NAME:
            raise ReleaseExportError(f"{MANIFEST_NAME} is reserved for the export.")
        path = source / relative
        _assert_no_links(path, source)
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue  # A tracked deletion must stay deleted in the snapshot.
        if not stat.S_ISREG(mode):
            raise ReleaseExportError("Only regular files can be exported.")
        files.append(relative)
    if not files:
        raise ReleaseExportError("No public files remain after applying ignore rules.")
    return tuple(files)


def export_release(source: Path, output: Path | None = None) -> ReleaseManifest:
    """Copy public working-tree content, without copying or rewriting old history."""
    source = source.absolute()
    _assert_no_links(source, source)
    source = source.resolve(strict=True)
    requested = output or source / "release-staging" / "omniplanner"
    if not requested.is_absolute():
        requested = source / requested
    _assert_no_links(requested, source)
    target = requested.resolve()
    staging = source / "release-staging"
    if target.parent != staging or target.name.startswith("."):
        raise ReleaseExportError(
            "Output must be a direct, non-hidden child of project/release-staging/."
        )
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ReleaseExportError(
            "Output must be absent or empty; nothing was overwritten."
        )

    files = _public_files(source)
    target.mkdir(parents=True, exist_ok=True)
    # A nested plain directory would otherwise discover the outer repository.
    # Use an empty template so personal hooks/config are not copied either.
    _git(target, "init", "--template=", "--initial-branch=main", ".")
    actual_root = Path(_git(target, "rev-parse", "--show-toplevel").decode().strip())
    if actual_root.resolve() != target or _git(target, "for-each-ref"):
        raise ReleaseExportError("Export repository is not fresh and isolated.")
    if _git(target, "remote"):
        raise ReleaseExportError("An export repository must not have remotes.")

    entries = []
    for relative in files:
        path = source / relative
        _assert_no_links(path, source)
        data = path.read_bytes()
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        entries.append(
            ReleaseFile(
                path=relative.as_posix(),
                size_bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    manifest = ReleaseManifest(
        schema_version=1,
        history_strategy="fresh-empty-repository; no development history copied",
        files=tuple(entries),
    )
    (target / MANIFEST_NAME).write_text(
        json.dumps(asdict(manifest), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="New or empty folder directly under release-staging/ (project-relative).",
    )
    args = parser.parse_args(argv)
    try:
        manifest = export_release(PROJECT_ROOT, args.output)
    except ReleaseExportError as exc:
        parser.exit(1, f"Release export stopped: {exc}\n")
    output = args.output or Path("release-staging/omniplanner")
    print(f"Exported {len(manifest.files)} files to {output}")
    print("Fresh repository only: no commits, remotes or source history copied.")
    print("Review the snapshot and manifest before committing or publishing.")


if __name__ == "__main__":
    main()
