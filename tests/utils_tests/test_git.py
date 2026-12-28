"""Check Git metadata retrieval without depending on the current checkout."""

import subprocess
from hashlib import sha256

from pytest_mock import MockerFixture

from quark_attention.utils.git import git_worktree_diff_sha256


def test_git_worktree_diff_fingerprints_tracked_changes(mocker: MockerFixture) -> None:
    """Include staged and unstaged tracked changes and tolerate a missing checkout."""
    patches = (b"", b"tracked patch")
    git = mocker.patch(
        "quark_attention.utils.git.subprocess.run",
        side_effect=[
            *(subprocess.CompletedProcess(args=[], returncode=0, stdout=patch) for patch in patches),
            subprocess.CalledProcessError(returncode=128, cmd="git diff"),
        ],
    )
    assert [git_worktree_diff_sha256() for _ in patches] == [sha256(patch).hexdigest() for patch in patches]
    assert git_worktree_diff_sha256() is None
    git.assert_called_with(
        ["git", "diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", "--"],
        check=True,
        capture_output=True,
    )
