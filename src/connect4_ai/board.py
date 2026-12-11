"""Immutable Connect Four positions and rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS, CONNECT_LENGTH
from connect4_ai.game import Move, Player

Cell = Player | None
Grid = tuple[tuple[Cell, ...], ...]


class _UnspecifiedPlayer(Enum):
    TOKEN = 0


@dataclass(frozen=True, slots=True, init=False)
class Board:
    """A legal position; rows run top to bottom and columns are zero-based.

    Construct an empty board with ``Board()`` and reach other positions by
    applying moves. On a terminal board, ``current_player`` is the player who
    would have moved next, although no further move is legal.
    """

    grid: Grid
    current_player: Player
    winner: Player | None
    move_count: int
    _terminal: bool = field(repr=False)

    def __init__(self) -> None:
        object.__setattr__(
            self, "grid", tuple((None,) * BOARD_COLUMNS for _ in range(BOARD_ROWS))
        )
        object.__setattr__(self, "current_player", Player.FIRST)
        object.__setattr__(self, "winner", None)
        object.__setattr__(self, "move_count", 0)
        object.__setattr__(self, "_terminal", False)

    @property
    def is_terminal(self) -> bool:
        """Whether the game ended in a win or a draw."""
        return self._terminal

    def legal_moves(self) -> tuple[Move, ...]:
        """Return nonfull column indices, or no moves after the game ends."""
        if self.is_terminal:
            return ()
        return tuple(col for col in range(BOARD_COLUMNS) if self.grid[0][col] is None)

    def apply_move(
        self,
        move: Move,
        *,
        player: Player | _UnspecifiedPlayer = _UnspecifiedPlayer.TOKEN,
    ) -> Board:
        """Return a new position, rejecting illegal moves and incorrect players.

        ``player`` may be omitted to use the current player. Explicit values
        must be a ``Player`` member and match the current turn.
        """
        if player is not _UnspecifiedPlayer.TOKEN and not isinstance(player, Player):
            raise ValueError("player must be a Player member")
        if player is not _UnspecifiedPlayer.TOKEN and player is not self.current_player:
            raise ValueError("player is not the current player")
        if self.is_terminal:
            raise ValueError("cannot move after the game has ended")
        if type(move) is not int or not 0 <= move < BOARD_COLUMNS:
            raise ValueError("column must be an integer from 0 to 6")
        if self.grid[0][move] is not None:
            raise ValueError("column is full")

        row = next(
            r for r in range(BOARD_ROWS - 1, -1, -1) if self.grid[r][move] is None
        )
        new_row = list(self.grid[row])
        new_row[move] = self.current_player
        rows = list(self.grid)
        rows[row] = tuple(new_row)
        grid = tuple(rows)

        winner = self.current_player if _wins_from(grid, row, move) else None
        count = self.move_count + 1
        result = object.__new__(Board)
        object.__setattr__(result, "grid", grid)
        object.__setattr__(
            result,
            "current_player",
            Player.SECOND if self.current_player is Player.FIRST else Player.FIRST,
        )
        object.__setattr__(result, "winner", winner)
        object.__setattr__(result, "move_count", count)
        object.__setattr__(
            result,
            "_terminal",
            winner is not None or count == BOARD_ROWS * BOARD_COLUMNS,
        )
        return result

    def render(self) -> str:
        """Return a human-readable board with one-based column labels."""
        symbols = {None: ".", Player.FIRST: "X", Player.SECOND: "O"}
        lines = [" ".join(symbols[cell] for cell in row) for row in self.grid]
        lines.append(" ".join(str(col + 1) for col in range(BOARD_COLUMNS)))
        return "\n".join(lines)


def _wins_from(grid: Grid, row: int, col: int) -> bool:
    piece = grid[row][col]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for direction in (-1, 1):
            r, c = row + direction * dr, col + direction * dc
            while (
                0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLUMNS and grid[r][c] == piece
            ):
                count += 1
                r += direction * dr
                c += direction * dc
        if count >= CONNECT_LENGTH:
            return True
    return False
