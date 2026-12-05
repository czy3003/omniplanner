"""Publication must exclude private tracked files and isolate development history."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.prepare_release import ReleaseExportError, export_release


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


@pytest.fixture
def project(tmp_path, monkeypatch):
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(key, raising=False)
    git(tmp_path, "init", "--template=", "--initial-branch=main")
    empty_hooks = tmp_path / "empty-hooks"
    empty_hooks.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    fixtures = {
        ".gitignore": "",
        "README.md": "old public description",
        "readme-pic/preview.svg": "<svg/>",
        "docs/getting-started.md": "retired local guide",
        "docs/project-status.md": "private progress",
        "streamlit-demo/.streamlit/secrets.toml": "private fixture",
        "specs/005-release/tasks.md": "private process",
        "codingprompt/private.md": "private draft",
        ".env": "private fixture",
        ".env.example": "public template",
        "obsolete-checkpoint.json": "obsolete fixture",
    }
    for name, content in fixtures.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    git(tmp_path, "add", "--force", "project")
    git(
        tmp_path,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        f"core.hooksPath={empty_hooks}",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "private development history",
    )
    (root / ".gitignore").write_text(
        ".env\n.env.*\n!.env.example\n/specs/\n/codingprompt/\n"
        "/docs/\n**/.streamlit/secrets.toml\n/release-staging/\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("current public description", encoding="utf-8")
    (root / "LICENSE").write_text("new public license", encoding="utf-8")
    (root / "obsolete-checkpoint.json").unlink()
    return root


def test_export_excludes_tracked_private_files_and_old_history(project):
    repo = project.parent
    before_status = git(repo, "status", "--porcelain=v1", "-z")
    before_index = (repo / ".git/index").read_bytes()
    before_head = git(repo, "rev-parse", "HEAD")
    manifest = export_release(project)
    target = project / "release-staging/omniplanner"
    paths = {entry.path for entry in manifest.files}
    assert paths == {
        ".gitignore",
        ".env.example",
        "README.md",
        "LICENSE",
        "readme-pic/preview.svg",
    }
    assert (target / "README.md").read_text() == "current public description"
    assert not (target / "specs").exists()
    assert not (target / ".env").exists()
    assert not (target / "obsolete-checkpoint.json").exists()
    assert (
        Path(git(target, "rev-parse", "--show-toplevel").decode().strip()).resolve()
        == target
    )
    assert git(target, "rev-list", "--all") == b""
    assert git(target, "remote") == b""
    assert git(repo, "rev-parse", "HEAD") == before_head
    assert (repo / ".git/index").read_bytes() == before_index
    assert git(repo, "status", "--porcelain=v1", "-z") == before_status
    written = json.loads((target / "release-manifest.json").read_text(encoding="utf-8"))
    for entry in written["files"]:
        data = (target / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert len(data) == entry["size_bytes"]


@pytest.mark.parametrize(
    "destination",
    [".", "../outside", "release-staging", "release-staging/export/.git/child"],
)
def test_export_rejects_outside_or_source_paths(project, destination):
    with pytest.raises(ReleaseExportError):
        export_release(project, Path(destination))
    assert not (project.parent / "outside").exists()


def test_export_refuses_to_overwrite_previous_snapshot(project):
    target = project / "release-staging/omniplanner"
    target.mkdir(parents=True)
    sentinel = target / "keep.txt"
    sentinel.write_text("keep this snapshot", encoding="utf-8")
    with pytest.raises(ReleaseExportError, match="absent or empty"):
        export_release(project)
    assert sentinel.read_text() == "keep this snapshot"
    assert not (target / ".git").exists()


def test_export_does_not_follow_source_symlinks(project):
    external = project.parent / "external.txt"
    external.write_text("outside content must stay outside", encoding="utf-8")
    link = project / "linked.txt"
    try:
        os.symlink(external, link)
    except OSError:
        pytest.skip("Host does not allow creating symbolic links")
    git(project.parent, "add", "project/linked.txt")
    with pytest.raises(ReleaseExportError, match="Symbolic links"):
        export_release(project)
    assert not (project / "release-staging").exists()
