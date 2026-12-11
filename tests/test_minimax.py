"""Minimax correctness, evaluation, and deterministic timeout tests."""

import math
import random
import time

import pytest

from connect4_ai.agents.minimax import WIN_SCORE, MinimaxAgent, _Search
from connect4_ai.board import Board
from connect4_ai.evaluation import EvaluationWeights, evaluate
from connect4_ai.game import Player


def position(moves: list[int] | tuple[int, ...]) -> Board:
    board = Board()
    for move in moves:
        board = board.apply_move(move)
    return board


def exhaustive(board: Board, depth: int, perspective: Player) -> int:
    if board.is_terminal:
        return (
            0
            if board.winner is None
            else (WIN_SCORE if board.winner is perspective else -WIN_SCORE)
        )
    if depth == 0:
        return evaluate(board, perspective, EvaluationWeights())
    values = [
        exhaustive(board.apply_move(move), depth - 1, perspective)
        for move in board.legal_moves()
    ]
    return (max if board.current_player is perspective else min)(values)


@pytest.mark.parametrize(
    "moves,depth",
    [
        ([], 4),
        ([3, 2, 4, 1], 4),
        ([0, 6, 1, 6, 2, 5], 3),
        ([6, 0, 6, 1, 5, 2], 3),
    ],
)
def test_alpha_beta_matches_exhaustive(moves: list[int], depth: int) -> None:
    board = position(moves)
    perspective = board.current_player
    expected = exhaustive(board, depth, perspective)
    search = _Search(perspective, EvaluationWeights(), math.inf, lambda: 0.0)
    move, score = search.root(board, depth)
    assert score == expected
    assert move in board.legal_moves()
    assert exhaustive(board.apply_move(move), depth - 1, perspective) == expected
    assert search.cutoffs > 0


def test_wins_and_blocks() -> None:
    agent = MinimaxAgent(max_depth=2)
    rng = random.Random(1)
    win = position([0, 6, 1, 6, 2, 5])
    assert agent.choose_move(win, time_limit_ms=1000, rng=rng) == 3
    block = position([6, 0, 6, 1, 5, 2])
    assert agent.choose_move(block, time_limit_ms=1000, rng=rng) == 3


def test_multiple_wins_and_full_column() -> None:
    agent = MinimaxAgent(max_depth=2)
    board = position([1, 6, 2, 6, 3, 5])
    assert agent.choose_move(board, time_limit_ms=1000, rng=random.Random(1)) in (0, 4)
    board = position([3] * 6)
    assert agent.choose_move(board, time_limit_ms=1000, rng=random.Random(1)) != 3


def test_terminal_and_nearly_full(draw_moves: tuple[int, ...]) -> None:
    agent = MinimaxAgent(max_depth=2)
    board = position(draw_moves[:-1])
    assert (
        agent.choose_move(board, time_limit_ms=1000, rng=random.Random(0))
        == draw_moves[-1]
    )
    with pytest.raises(ValueError, match="terminal"):
        agent.choose_move(
            board.apply_move(draw_moves[-1]), time_limit_ms=100, rng=random.Random()
        )


def test_evaluation_perspective_and_weights() -> None:
    center = position([3])
    edge = position([0])
    weights = EvaluationWeights(center=10, two=0, three=0, playable_threat=0)
    assert evaluate(center, Player.FIRST, weights) == 10
    assert evaluate(edge, Player.FIRST, weights) == 0
    assert evaluate(center, Player.SECOND, weights) == -10
    board = position([0, 6, 1, 6, 2])
    threat = EvaluationWeights(center=0, two=0, three=0, playable_threat=10)
    assert evaluate(board, Player.FIRST, threat) > 0
    assert evaluate(board, Player.SECOND, threat) == -evaluate(
        board, Player.FIRST, threat
    )
    with pytest.raises(ValueError):
        EvaluationWeights(three=-1)
    with pytest.raises(ValueError, match="terminal"):
        evaluate(position([0, 1, 0, 1, 0, 1, 0]), Player.FIRST, weights)


def test_minimal_depth_and_tiny_timeout() -> None:
    agent = MinimaxAgent(max_depth=1)
    board = Board()
    assert (
        agent.choose_move(board, time_limit_ms=1000, rng=random.Random())
        in board.legal_moves()
    )
    assert agent.last_search is not None and agent.last_search.completed_depth == 1
    ticks = iter([0.0, 1.0, 1.0])
    timed = MinimaxAgent(clock=lambda: next(ticks))
    assert timed.choose_move(board, time_limit_ms=1, rng=random.Random()) == 3
    assert timed.last_search is not None and timed.last_search.completed_depth == 0
    assert timed.last_search.timed_out


def test_timeout_keeps_last_completed_iteration() -> None:
    calls = 0

    def clock() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls < 21 else 1.0

    board = Board()
    baseline = MinimaxAgent(max_depth=1)
    expected = baseline.choose_move(board, time_limit_ms=1000, rng=random.Random())
    agent = MinimaxAgent(clock=clock)
    assert agent.choose_move(board, time_limit_ms=1, rng=random.Random()) == expected
    assert agent.last_search is not None
    assert agent.last_search.completed_depth == 1 and agent.last_search.timed_out


@pytest.mark.parametrize("budget", [100, 500, 1000])
def test_real_move_budgets_are_cooperatively_respected(budget: int) -> None:
    agent = MinimaxAgent()
    start = time.monotonic()
    move = agent.choose_move(Board(), time_limit_ms=budget, rng=random.Random(1))
    elapsed = time.monotonic() - start
    assert move in Board().legal_moves()
    assert agent.last_search is not None
    assert agent.last_search.completed_depth >= 1
    assert elapsed < budget / 1000 + 1.0


def test_nearly_full_position_matches_exhaustive(draw_moves: tuple[int, ...]) -> None:
    board = position(draw_moves[:-5])
    depth = 5
    search = _Search(board.current_player, EvaluationWeights(), math.inf, lambda: 0.0)
    move, score = search.root(board, depth)
    assert score == exhaustive(board, depth, board.current_player)
    assert exhaustive(board.apply_move(move), depth - 1, board.current_player) == score


def test_heuristic_cannot_override_terminal_score() -> None:
    weights = EvaluationWeights(center=10**12, two=10**12, three=10**12)
    board = position([0, 6, 1, 6, 2, 5])
    agent = MinimaxAgent(weights=weights, max_depth=1)
    assert agent.choose_move(board, time_limit_ms=1000, rng=random.Random()) == 3


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_budget(budget: object) -> None:
    with pytest.raises(ValueError):
        MinimaxAgent().choose_move(Board(), time_limit_ms=budget, rng=random.Random())  # type: ignore[arg-type]
