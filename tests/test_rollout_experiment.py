"""Replay and corruption tests for the separate rollout experiment."""

import copy

import pytest

from connect4_ai.rollout_experiment import play, summarize, validate


def test_paired_games_replay_and_reject_corruption() -> None:
    manifest = {"type": "manifest", "openings": [[]], "budgets_ms": [0], "seed": 2027}
    games = [play(0, 0, swap, [], 2027) for swap in (False, True)]
    records = [manifest, *games, {"type": "complete", "games": 2}]
    validate(records)
    assert summarize(records)[0]["games"] == 2
    broken = copy.deepcopy(records)
    broken[1]["moves"][0]["column"] = 99
    with pytest.raises(ValueError):
        validate(broken)
    with pytest.raises(ValueError):
        validate([manifest, games[0], records[-1]])
