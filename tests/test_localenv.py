import os

import pytest

from groundedqa.localenv import load_dotenv, required


def test_load_dotenv_sets_missing_and_keeps_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nA_KEY=one\nB_KEY='two'\nnot a pair\n")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.setenv("B_KEY", "already")
    load_dotenv(env)
    assert os.environ["A_KEY"] == "one"
    assert os.environ["B_KEY"] == "already"


def test_required_names_the_missing_variable(monkeypatch):
    monkeypatch.delenv("SOME_SETTING", raising=False)
    with pytest.raises(SystemExit, match="SOME_SETTING"):
        required("SOME_SETTING", "why it is needed")
