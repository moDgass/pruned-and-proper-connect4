"""Static, root-player-relative evaluation for nonterminal positions."""

from dataclasses import dataclass

from connect4_ai.board import Board
from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS
from connect4_ai.game import Player


@dataclass(frozen=True, slots=True)
class EvaluationWeights:
    """Illustrative weights, not experimentally optimized."""

    center: int = 3
    two: int = 4
    three: int = 30
    playable_threat: int = 50

    def __post_init__(self) -> None:
        if any(
            type(w) is not int or w < 0
            for w in (self.center, self.two, self.three, self.playable_threat)
        ):
            raise ValueError("evaluation weights must be nonnegative integers")


def evaluate(board: Board, perspective: Player, weights: EvaluationWeights) -> int:
    """Score a nonterminal position from perspective; positive favors that player.

    Open windows score for each side, with an extra bonus for a three-piece
    window whose empty cell is playable under gravity. Opponent contributions
    are subtracted. Terminal outcomes are handled by search, not this function.
    """
    if not isinstance(perspective, Player):
        raise ValueError("perspective must be a Player")
    if board.is_terminal:
        raise ValueError("terminal positions must be scored as game outcomes")
    opponent = Player.SECOND if perspective is Player.FIRST else Player.FIRST
    center = BOARD_COLUMNS // 2
    score = weights.center * sum(
        (cell is perspective) - (cell is opponent)
        for row in board.grid
        for cell in (row[center],)
    )
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLUMNS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row, end_col = row + 3 * dr, col + 3 * dc
                if not (0 <= end_row < BOARD_ROWS and 0 <= end_col < BOARD_COLUMNS):
                    continue
                cells = [(row + i * dr, col + i * dc) for i in range(4)]
                ours = sum(board.grid[r][c] is perspective for r, c in cells)
                theirs = sum(board.grid[r][c] is opponent for r, c in cells)
                if ours and theirs:
                    continue
                pieces = ours or theirs
                value = (
                    weights.two if pieces == 2 else weights.three if pieces == 3 else 0
                )
                if pieces == 3:
                    empty_row, empty_col = next(
                        (r, c) for r, c in cells if board.grid[r][c] is None
                    )
                    if (
                        empty_row == BOARD_ROWS - 1
                        or board.grid[empty_row + 1][empty_col]
                    ):
                        value += weights.playable_threat
                score += value if ours else -value
    return score
