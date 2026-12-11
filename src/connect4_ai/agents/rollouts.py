"""Baseline random rollout policy for tree search."""

import random
from collections.abc import Callable

from connect4_ai.board import Board, _wins_from
from connect4_ai.game import Player


def random_rollout(
    state: Board, rng: random.Random, check_time: Callable[[], None]
) -> Player | None:
    """Play legal random moves to completion, returning the winner or a draw."""
    while not state.is_terminal:
        check_time()
        state = state.apply_move(rng.choice(state.legal_moves()))
    return state.winner


def tactical_move(
    state: Board, rng: random.Random, check_time: Callable[[], None] = lambda: None
) -> int:
    """Choose an immediate win, otherwise block a threat, otherwise random.

    With multiple unblockable threats, one threat is blocked at random; no
    legal move can block them all. The original state is never modified.
    """
    moves = state.legal_moves()
    if not moves:
        raise ValueError("no legal moves in terminal position")
    player = state.current_player
    opponent = Player.SECOND if player is Player.FIRST else Player.FIRST
    wins = []
    for move in moves:
        check_time()
        if state.apply_move(move).winner is player:
            wins.append(move)
    if wins:
        return rng.choice(wins)
    threats = []
    for move in moves:
        check_time()
        row = next(
            r for r in range(len(state.grid) - 1, -1, -1) if state.grid[r][move] is None
        )
        grid = list(state.grid)
        cells = list(grid[row])
        cells[move] = opponent
        grid[row] = tuple(cells)
        if _wins_from(tuple(grid), row, move):
            threats.append(move)
    return rng.choice(threats or moves)


def tactical_rollout(
    state: Board, rng: random.Random, check_time: Callable[[], None]
) -> Player | None:
    """Roll out with immediate tactical checks at every move."""
    while not state.is_terminal:
        check_time()
        state = state.apply_move(tactical_move(state, rng, check_time))
    return state.winner
