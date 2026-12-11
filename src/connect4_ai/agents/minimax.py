"""Time-limited iterative-deepening minimax with alpha-beta pruning."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from connect4_ai.board import Board
from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS
from connect4_ai.evaluation import EvaluationWeights, evaluate
from connect4_ai.game import GameState, Move, Player

WIN_SCORE = 1_000_000_000
HEURISTIC_LIMIT = WIN_SCORE - 1


@dataclass(frozen=True, slots=True)
class SearchStats:
    """All work includes the incomplete iteration, if one timed out."""

    completed_depth: int
    nodes: int
    cutoffs: int
    elapsed_ms: float
    timed_out: bool


class _Timeout(Exception):
    pass


class MinimaxAgent:
    """Search deterministically with center-first ties; RNG is not used."""

    name = "minimax"

    def __init__(
        self,
        *,
        weights: EvaluationWeights | None = None,
        max_depth: int = BOARD_ROWS * BOARD_COLUMNS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        self.weights = weights if weights is not None else EvaluationWeights()
        self.max_depth = max_depth
        self.clock = clock
        self.last_search: SearchStats | None = None

    def choose_move(
        self, state: GameState, *, time_limit_ms: int, rng: random.Random
    ) -> Move:
        """Return the last fully searched iteration or a legal center-first fallback.

        Timing starts before root move generation and includes all agent work,
        including evaluation. Deadlines are cooperative rather than hard limits.
        """
        start = self.clock()
        self.last_search = None
        if not isinstance(state, Board):
            raise TypeError("minimax requires a Connect Four Board")
        if type(time_limit_ms) is not int or time_limit_ms <= 0:
            raise ValueError("time_limit_ms must be a positive integer")
        moves = _ordered_moves(state)
        if not moves:
            raise ValueError("cannot search a terminal position")
        deadline = start + time_limit_ms / 1000
        best = moves[0]
        completed = nodes = cutoffs = 0
        timed_out = False
        perspective = state.current_player
        for depth in range(
            1, min(self.max_depth, BOARD_ROWS * BOARD_COLUMNS - state.move_count) + 1
        ):
            search = _Search(perspective, self.weights, deadline, self.clock)
            try:
                move, _ = search.root(state, depth)
                search.check_time()
            except _Timeout:
                timed_out = True
            else:
                best, completed = move, depth
            nodes += search.nodes
            cutoffs += search.cutoffs
            if timed_out:
                break
        self.last_search = SearchStats(
            completed, nodes, cutoffs, (self.clock() - start) * 1000, timed_out
        )
        return best


def _ordered_moves(board: Board) -> tuple[Move, ...]:
    return tuple(
        sorted(board.legal_moves(), key=lambda c: (abs(c - BOARD_COLUMNS // 2), c))
    )


class _Search:
    def __init__(
        self,
        perspective: Player,
        weights: EvaluationWeights,
        deadline: float,
        clock: Callable[[], float],
    ) -> None:
        self.perspective = perspective
        self.weights = weights
        self.deadline = deadline
        self.clock = clock
        self.nodes = 0
        self.cutoffs = 0

    def check_time(self) -> None:
        if self.clock() >= self.deadline:
            raise _Timeout

    def root(self, board: Board, depth: int) -> tuple[Move, int]:
        self.check_time()
        best_move = _ordered_moves(board)[0]
        best_score = -WIN_SCORE - 1
        alpha, beta = -WIN_SCORE - 1, WIN_SCORE + 1
        for move in _ordered_moves(board):
            self.check_time()
            score = self.value(board.apply_move(move), depth - 1, alpha, beta)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, best_score)
        return best_move, best_score

    def value(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        self.check_time()
        self.nodes += 1
        if board.is_terminal:
            if board.winner is None:
                return 0
            return WIN_SCORE if board.winner is self.perspective else -WIN_SCORE
        if depth == 0:
            score = evaluate(board, self.perspective, self.weights)
            return max(-HEURISTIC_LIMIT, min(HEURISTIC_LIMIT, score))
        maximizing = board.current_player is self.perspective
        result = -WIN_SCORE - 1 if maximizing else WIN_SCORE + 1
        for move in _ordered_moves(board):
            self.check_time()
            score = self.value(board.apply_move(move), depth - 1, alpha, beta)
            if maximizing:
                result = max(result, score)
                alpha = max(alpha, result)
            else:
                result = min(result, score)
                beta = min(beta, result)
            if alpha >= beta:
                self.cutoffs += 1
                break
        return result
