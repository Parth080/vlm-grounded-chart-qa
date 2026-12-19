import pytest

from groundedqa.config import load_config


def test_expands_environment_variables_but_digests_raw_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/vol")
    p = tmp_path / "c.yaml"
    p.write_text("data:\n  examples: ${DATA_DIR}/data/x.jsonl\n  n: 3\n")
    raw, cfg = load_config(p)
    assert cfg == {"data": {"examples": "/vol/data/x.jsonl", "n": 3}}
    assert b"${DATA_DIR}" in raw


def test_unset_variable_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    p = tmp_path / "c.yaml"
    p.write_text("path: ${NOT_SET_ANYWHERE}/x\n")
    with pytest.raises(ValueError, match="unset environment variable"):
        load_config(p)
