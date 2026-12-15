"""Compare the working tree's case file with the same file at a base commit.

`promptcheck pr-check` is what the GitHub Action runs. It extracts the base commit
into a temporary folder (so the base's own prompts and grader modules are used),
runs the case file there and in the working tree into one database, and compares
the two runs. Comparing against the merge base, not the base branch tip, keeps
unrelated commits that landed on main after the branch started out of the result.
"""
from __future__ import annotations

import contextlib
import io
import sys
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


class GitError(Exception):
    pass


def _git(*args: str, cwd: Path | None = None) -> bytes:
    try:
        p = subprocess.run(["git", *args], cwd=cwd, capture_output=True)
    except FileNotFoundError:
        raise GitError("git is not installed") from None
    if p.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def repo_root(start: Path) -> Path:
    return Path(_git("rev-parse", "--show-toplevel", cwd=start).decode().strip())


def merge_base(root: Path, ref: str) -> str:
    return _git("merge-base", "HEAD", ref, cwd=root).decode().strip()


def exists_at(root: Path, commit: str, relpath: str) -> bool:
    try:
        _git("cat-file", "-e", f"{commit}:{relpath}", cwd=root)
        return True
    except GitError:
        return False


def extract(root: Path, commit: str, dest: Path) -> None:
    """Unpack `commit`'s tree into `dest`. Entries that escape `dest` and links are skipped."""
    data = _git("archive", "--format=tar", commit, cwd=root)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            name = PurePosixPath(m.name)
            if name.is_absolute() or ".." in name.parts or not (m.isfile() or m.isdir()):
                continue
            if hasattr(tarfile, "data_filter"):  # Python 3.12+ (and security backports): also drops setuid bits
                tar.extract(m, dest, filter="data")
            else:
                tar.extract(m, dest)  # name and type were checked above


def temp_dir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="promptcheck-base-")


@contextlib.contextmanager
def isolated_imports():
    """Forget modules imported (and sys.path entries added) inside the block.

    Python grader modules are imported by name and cached, so without this the
    head run would silently reuse the base run's copy of a module of the same name
    and a pull request that edits or breaks a grader would pass unnoticed.
    """
    modules, path = set(sys.modules), list(sys.path)
    try:
        yield
    finally:
        for name in set(sys.modules) - modules:
            del sys.modules[name]
        sys.path[:] = path
