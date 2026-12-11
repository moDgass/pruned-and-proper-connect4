"""Pilot metrics and complete recorded games."""

import pytest

from connect4_ai.board import Board
from connect4_ai.pilot import run_pilot


def test_pilot_records_and_replays_both_seats() -> None:
    report = run_pilot(games_per_side=1, budget_ms=1, seed=100)
    summary = report["summary"]
    assert summary["games"] == 2
    assert summary["wins"] + summary["losses"] + summary["draws"] == 2
    assert summary["illegal_moves"] == 0
    assert summary["nodes"] > 0
    assert {game["minimax_seat"] for game in report["games"]} == {"first", "second"}
    for game in report["games"]:
        board = Board()
        for move in game["moves"]:
            assert move["player"] == board.current_player.value
            assert move["elapsed_ms"] >= 0
            if move["player"] == game["minimax_seat"]:
                assert move["completed_depth"] >= 0
                assert move["nodes"] >= 0
                assert move["cutoffs"] >= 0
            board = board.apply_move(move["column"])
        assert board.is_terminal
        assert (board.winner.value if board.winner else None) == game["winner"]


@pytest.mark.parametrize("games,budget", [(0, 100), (1, 0), (-1, 100)])
def test_pilot_rejects_invalid_configuration(games: int, budget: int) -> None:
    with pytest.raises(ValueError):
        run_pilot(games, budget, 0)
