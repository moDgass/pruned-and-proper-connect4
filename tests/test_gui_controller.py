"""Headless tests of graphical game state and worker safety."""

import json
import time

import pytest

from connect4_ai.board import Board
from connect4_ai.game import Player
from connect4_ai.gui_controller import (
    COLORS,
    MODES,
    GameController,
    SearchResult,
    SearchWorker,
    column_at,
    load_replays,
    winning_cells,
)


def board_from(moves: list[int] | tuple[int, ...]) -> Board:
    board = Board()
    for move in moves:
        board = board.apply_move(move)
    return board


def test_mapping_and_colors() -> None:
    assert column_at(19, 20, 10) is None
    assert column_at(20, 20, 10) == 0
    assert column_at(89.99, 20, 10) == 6
    assert column_at(90, 20, 10) is None
    assert column_at(20, 20, 0) is None
    assert COLORS[Player.FIRST] == "#ef535b"
    assert COLORS[Player.SECOND] == "#f6c344"


def test_human_legal_full_terminal_and_win() -> None:
    c = GameController()
    c.reset("Human vs Human", Player.FIRST, "random")
    for _ in range(6):
        c.commit(c.human_move(0))
    with pytest.raises(ValueError, match="full"):
        c.human_move(0)
    assert c.board.move_count == 6
    c.board = board_from([0, 0, 1, 1, 2, 2, 3])
    assert c.board.winner is Player.FIRST
    assert winning_cells(c.board) == {(5, i) for i in range(4)}
    with pytest.raises(ValueError, match="ended"):
        c.human_move(4)


def test_draw_uses_engine(draw_moves: tuple[int, ...]) -> None:
    c = GameController()
    c.reset("Human vs Human", Player.FIRST, "random")
    for move in draw_moves:
        c.commit(c.human_move(move))
    assert c.board.is_terminal and c.board.winner is None
    assert not winning_cells(c.board)


@pytest.mark.parametrize(
    ("mode", "human", "policy", "expected"),
    [
        ("Human vs Minimax", Player.SECOND, "random", "minimax"),
        ("Human vs MCTS", Player.SECOND, "tactical", "mcts-tactical"),
        ("Minimax vs MCTS", Player.FIRST, "random", "minimax"),
        ("MCTS vs Minimax", Player.FIRST, "tactical", "mcts-tactical"),
        ("Random vs Tactical MCTS", Player.FIRST, "random", "mcts-random"),
        ("Human vs Human", Player.FIRST, "random", None),
    ],
)
def test_modes_and_scheduling(mode, human, policy, expected) -> None:
    c = GameController()
    c.reset(mode, human, policy)
    assert c.next_agent == expected
    c.paused = True
    assert c.next_agent is None
    c.reset("Human vs Human", Player.FIRST, "random")
    assert c.next_agent is None and not c.paused


def test_stale_results_rejected_and_errors_explicit() -> None:
    c = GameController()
    c.reset("MCTS vs Minimax", Player.FIRST, "random")
    old = SearchResult(c.generation, c.board, 3, None, None)
    c.reset("Human vs Human", Player.FIRST, "random")
    assert c.accept_result(old) is None and c.board.move_count == 0
    assert c.accept_result(SearchResult(c.generation, c.board, 8, None, None)) is None
    assert c.error == "AI returned an illegal move"
    c.reset("Minimax vs MCTS", Player.FIRST, "random")
    assert (
        c.accept_result(SearchResult(c.generation, c.board, None, None, "boom")) is None
    )
    assert c.error == "boom" and c.next_agent is None


def test_replay_validates_and_steps(tmp_path) -> None:
    path = tmp_path / "replay.json"
    moves = [0, 0, 1, 1, 2, 2, 3]
    seats = {"first": "minimax", "second": "mcts"}
    game = {
        "opening": [],
        "seats": seats,
        "moves": [
            {"column": col, "player": p, "agent": seats[p]}
            for col, p in zip(
                moves,
                ["first", "second", "first", "second", "first", "second", "first"],
                strict=True,
            )
        ],
        "winner": "first",
        "winner_agent": "minimax",
    }
    path.write_text(json.dumps([{"id": "test", "game": game}]), encoding="utf-8")
    replay = load_replays(path)["test"]
    c = GameController()
    c.reset("Saved replay", Player.FIRST, "random", replay)
    for index in range(len(moves)):
        c.commit(c.replay_step())
        assert c.replay_index == index + 1
    assert c.board.winner is Player.FIRST
    with pytest.raises(ValueError, match="No replay move"):
        c.replay_step()
    c.reset("Saved replay", Player.FIRST, "random", replay)
    assert c.replay_index == 0 and c.board.move_count == 0
    game["winner"] = "second"
    path.write_text(json.dumps([{"id": "test", "game": game}]), encoding="utf-8")
    with pytest.raises(ValueError, match="outcome"):
        load_replays(path)


def test_real_worker_and_cancellation() -> None:
    worker = SearchWorker()
    worker.start(1, Board(), "minimax", 100)
    assert worker.thread is not None
    worker.thread.join(timeout=5)
    assert not worker.busy
    result = worker.results.get_nowait()
    assert result.error is None and result.move in Board().legal_moves()
    worker.start(2, Board(), "mcts-random", 1000)
    worker.cancel()
    assert worker.thread is not None
    worker.thread.join(timeout=5)
    assert not worker.busy


def test_worker_reports_error_without_losing_thread() -> None:
    worker = SearchWorker()
    worker.start(1, Board(), "unknown", 100)
    assert worker.thread is not None
    worker.thread.join(timeout=5)
    assert not worker.busy
    assert "Unknown agent" in worker.results.get_nowait().error


def test_worker_never_runs_two_searches() -> None:
    worker = SearchWorker()
    worker.start(1, Board(), "minimax", 1000)
    deadline = time.monotonic() + 1
    while not worker.busy and time.monotonic() < deadline:
        time.sleep(0.001)
    assert worker.busy
    with pytest.raises(RuntimeError, match="already running"):
        worker.start(2, Board(), "minimax", 100)
    worker.cancel()
    assert worker.thread is not None
    worker.thread.join(timeout=5)
    assert not worker.busy


def test_invalid_mode_does_not_change_session() -> None:
    c = GameController()
    generation = c.generation
    with pytest.raises(ValueError):
        c.reset("not a mode", Player.FIRST, "random")
    assert c.generation == generation and c.mode in MODES
