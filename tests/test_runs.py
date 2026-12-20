from groundedqa import runs


def test_git_state_uses_launcher_commit_without_git(monkeypatch, tmp_path):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(runs.subprocess, "run", no_git)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert runs.git_state(tmp_path) == {"commit": "abc123", "dirty": False, "source": "GIT_COMMIT"}


def test_git_state_without_git_or_commit_records_nothing(monkeypatch, tmp_path):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(runs.subprocess, "run", no_git)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    assert runs.git_state(tmp_path) == {"commit": None, "dirty": False}
