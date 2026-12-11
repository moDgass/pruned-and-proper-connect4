"""Verify checkpoint recovery, duplicate prevention and replay export."""

import json

import pytest

from connect4_ai import resumable_experiment as experiment
from connect4_ai.rollout_experiment import play, validate


def test_resume_and_export_without_duplicate_games(tmp_path, monkeypatch) -> None:
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "games").mkdir()
    (directory / "source").mkdir()
    manifest = {
        "type": "manifest",
        "openings": [[]],
        "budgets_ms": [0],
        "seed": 2028,
        "source_sha256": {},
        "python": experiment.sys.version,
        "platform": experiment.platform.platform(),
    }
    experiment.atomic_write(directory / "manifest.json", manifest)
    monkeypatch.setattr(experiment, "play", play)
    (directory / "games" / ".interrupted.tmp").write_text("{", encoding="utf-8")
    assert experiment.resume(directory, 1) == 1
    with pytest.raises(ValueError, match="no complete"):
        experiment.export(directory, tmp_path / "incomplete.jsonl")
    assert experiment.resume(directory) == 1
    assert experiment.resume(directory) == 0
    output = tmp_path / "complete.jsonl"
    assert experiment.export(directory, output) == 2
    with output.open(encoding="utf-8") as file:
        validate([json.loads(line) for line in file])
    with pytest.raises(FileExistsError):
        experiment.export(directory, output)


def test_reject_duplicate_and_corrupt_checkpoints(tmp_path) -> None:
    (tmp_path / "games").mkdir()
    manifest = {"type": "manifest", "openings": [[]], "budgets_ms": [0], "seed": 2028}
    experiment.atomic_write(tmp_path / "manifest.json", manifest)
    game = play(0, 0, False, [], 2028)
    experiment.atomic_write(tmp_path / "games" / "0_000_0.json", game)
    with pytest.raises(FileExistsError):
        experiment.atomic_write(tmp_path / "games" / "0_000_0.json", game)
    game["moves"][0]["column"] = 99
    experiment.atomic_write(tmp_path / "games" / "0_000_1.json", game)
    with pytest.raises(ValueError):
        experiment.read_records(tmp_path)


def test_writer_lock_excludes_a_second_writer(tmp_path) -> None:
    with experiment.locked(tmp_path), pytest.raises(OSError):
        with experiment.locked(tmp_path):
            pass


def test_resume_rejects_source_drift(tmp_path) -> None:
    (tmp_path / "games").mkdir()
    (tmp_path / "source").mkdir()
    manifest = {
        "type": "manifest",
        "openings": [[]],
        "budgets_ms": [0],
        "seed": 2028,
        "source_sha256": {"pyproject.toml": "incorrect"},
        "python": experiment.sys.version,
        "platform": experiment.platform.platform(),
    }
    (tmp_path / "source" / "pyproject.toml").write_text("different", encoding="utf-8")
    experiment.atomic_write(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="source differs"):
        experiment.resume(tmp_path)
