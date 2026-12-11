"""Paired tournament scheduling, replay, output, and validation tests."""

import json
import random
from pathlib import Path

import pytest

from connect4_ai.board import Board
from connect4_ai.tournament import (
    TournamentConfig,
    generate_openings,
    run_tournament,
    validate_file,
    validate_games,
)


def test_default_schedule_and_openings() -> None:
    config = TournamentConfig()
    assert config.budgets_ms == (100, 500, 1000)
    assert len(config.budgets_ms) * config.pairs * 2 == 300
    openings = generate_openings(config)
    assert openings == generate_openings(config)
    assert openings[0] == [] and len(openings) == 50
    positions = set()
    for moves in openings:
        board = Board()
        for move in moves:
            board = board.apply_move(move)
        assert not board.is_terminal
        positions.add(board.grid)
    assert len(positions) == 50
    assert generate_openings(TournamentConfig(seed=2027)) != openings


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pairs": 0},
        {"pairs": True},
        {"budgets_ms": ()},
        {"budgets_ms": (1, 1)},
        {"budgets_ms": (True,)},
        {"seed": False},
        {"max_opening_moves": 3},
    ],
)
def test_bad_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TournamentConfig(**kwargs)


def test_small_real_tournament_and_round_trip(tmp_path: Path) -> None:
    config = TournamentConfig(seed=44, budgets_ms=(1, 2), pairs=2)
    output = tmp_path / "pilot.jsonl"
    summary = run_tournament(config, output)
    assert validate_file(output) == summary
    records = [json.loads(line) for line in output.read_text().splitlines()]
    games = records[1:-1]
    assert len(games) == 8
    assert records[0]["source_sha256"]["tournament.py"]
    for budget in config.budgets_ms:
        for pair in range(config.pairs):
            pair_games = [
                g for g in games if g["budget_ms"] == budget and g["pair"] == pair
            ]
            assert len(pair_games) == 2
            assert pair_games[0]["opening"] == pair_games[1]["opening"]
            assert pair_games[0]["seats"]["first"] == pair_games[1]["seats"]["second"]
    for row in summary:
        assert row["games"] == 4
        assert row["minimax_wins"] + row["mcts_wins"] + row["draws"] == 4
        assert row["minimax"]["moves"] > 0 and row["mcts"]["moves"] > 0
    with pytest.raises(FileExistsError):
        run_tournament(config, output)


def test_validation_rejects_tampering_and_incomplete(tmp_path: Path) -> None:
    config = TournamentConfig(seed=12, budgets_ms=(1,), pairs=1)
    output = tmp_path / "pilot.jsonl"
    run_tournament(config, output)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    games = records[1:-1]
    validate_games(games, config, records[0]["openings"])
    with pytest.raises(ValueError, match="missing"):
        validate_games(games[:-1], config, records[0]["openings"])
    tampered = json.loads(json.dumps(games))
    tampered[0]["moves"][0]["column"] = 99
    with pytest.raises(ValueError):
        validate_games(tampered, config, records[0]["openings"])
    tampered = json.loads(json.dumps(games))
    tampered[0]["winner_agent"] = "wrong"
    with pytest.raises(ValueError, match="winner"):
        validate_games(tampered, config, records[0]["openings"])
    tampered = json.loads(json.dumps(games))
    tampered[1]["swap"] = False
    with pytest.raises(ValueError, match="duplicate"):
        validate_games(tampered, config, records[0]["openings"])
    broken = tmp_path / "incomplete.jsonl"
    broken.write_text("\n".join(json.dumps(r) for r in records[:-1]) + "\n")
    with pytest.raises(ValueError, match="completion"):
        validate_file(broken)


def test_openings_do_not_depend_on_global_random_state() -> None:
    config = TournamentConfig(pairs=3)
    first = generate_openings(config)
    random.seed(100)
    assert generate_openings(config) == first
