"""Tests for the independent tactical rollout policy."""

import random

import pytest

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.rollouts import tactical_move, tactical_rollout
from connect4_ai.board import Board
from connect4_ai.game import Player


def position(moves: list[int]) -> Board:
    board = Board()
    for move in moves:
        board = board.apply_move(move)
    return board


def test_takes_win_before_blocking() -> None:
    board = position([0, 6, 1, 6, 2, 6])
    assert tactical_move(board, random.Random(1)) == 3


def test_blocks_opponent_vertical_win() -> None:
    board = position([0, 1, 0, 1, 2, 1])
    assert tactical_move(board, random.Random(3)) == 1


def test_multiple_threats_choose_a_legal_block() -> None:
    board = position([6, 1, 6, 2, 5, 3])
    assert tactical_move(board, random.Random(0)) in (0, 4)


def test_terminal_rollout_and_reject_terminal_move() -> None:
    board = position([0, 1, 0, 1, 0, 1, 0])
    assert tactical_rollout(board, random.Random(0), lambda: None) is Player.FIRST
    with pytest.raises(ValueError):
        tactical_move(board, random.Random(0))


def test_tactical_terminal_draw(draw_moves: tuple[int, ...]) -> None:
    board = position(list(draw_moves))
    assert board.is_terminal and board.winner is None
    assert tactical_rollout(board, random.Random(1), lambda: None) is None


def test_seeded_tactical_search_is_legal_and_reproducible() -> None:
    a = MCTSAgent(rollout=tactical_rollout)
    b = MCTSAgent(rollout=tactical_rollout)
    board = Board()
    first = a.choose_move_iterations(board, iterations=10, rng=random.Random(44))
    second = b.choose_move_iterations(board, iterations=10, rng=random.Random(44))
    assert first == second and first in board.legal_moves()
    assert a.last_search is not None and b.last_search is not None
    assert a.last_search.root_children == b.last_search.root_children
    assert board == Board()


def test_tactical_scan_honours_deadline() -> None:
    def stop() -> None:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        tactical_move(Board(), random.Random(0), stop)
