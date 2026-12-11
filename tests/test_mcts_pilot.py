"""Verify pilot output against replayed games."""

from connect4_ai.board import Board
from connect4_ai.mcts_pilot import run_pilots


def test_pilot_records_and_replays(monkeypatch) -> None:
    monkeypatch.setattr("connect4_ai.mcts_pilot.MOVE_BUDGETS_MS", (1,))
    report = run_pilots(55)
    assert len(report["games"]) == 3
    assert {game["opponent"] for game in report["games"]} == {
        "random",
        "mcts",
        "minimax",
    }
    for game in report["games"]:
        board = Board()
        for move in game["moves"]:
            assert move["player"] == board.current_player.value
            board = board.apply_move(move["column"])
            if move["agent"] == "mcts":
                stats = move["mcts"]
                assert stats["selected_move"] == move["column"]
                assert (
                    sum(child["visits"] for child in stats["root_children"])
                    == stats["simulations"]
                )
        assert board.is_terminal
        assert (board.winner.value if board.winner else None) == game["winner"]
