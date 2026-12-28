"""Read Git revision and worktree metadata."""

import subprocess
from hashlib import sha256


def git_commit_sha() -> str | None:
    """Return the current Git commit SHA when available.

    Returns:
        Current `HEAD` commit SHA, or None when Git metadata cannot be read.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return completed.stdout.strip()


def git_worktree_diff_sha256() -> str | None:
    """Return the SHA-256 of staged and unstaged tracked changes against HEAD.

    Returns:
        Digest of the binary-capable Git patch, including an empty patch in a clean worktree,
        or None when the patch cannot be read.
    """
    try:
        completed = subprocess.run(
            ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return sha256(completed.stdout).hexdigest()
