"""Rule examples and independent randomized game invariants."""

import random
from dataclasses import FrozenInstanceError

import pytest

from connect4_ai.board import Board
from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS
from connect4_ai.game import Player


def position(moves: tuple[int, ...] | list[int]) -> Board:
    board = Board()
    for move in moves:
        board = board.apply_move(move)
    return board


def reference_winners(board: Board) -> set[Player]:
    """Scan every four-cell window, independently of the last-move check."""
    winners: set[Player] = set()
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLUMNS):
            player = board.grid[row][col]
            if player is None:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row, end_col = row + 3 * dr, col + 3 * dc
                if 0 <= end_row < BOARD_ROWS and 0 <= end_col < BOARD_COLUMNS:
                    if all(
                        board.grid[row + i * dr][col + i * dc] is player
                        for i in range(4)
                    ):
                        winners.add(player)
    return winners


def test_empty_board_dimensions_and_legal_moves() -> None:
    board = Board()
    assert len(board.grid) == 6
    assert all(len(row) == 7 for row in board.grid)
    assert all(cell is None for row in board.grid for cell in row)
    assert board.legal_moves() == tuple(range(7))
    assert board.current_player is Player.FIRST
    assert board.move_count == 0
    assert board.winner is None
    assert not board.is_terminal


def test_gravity_stacking_and_both_edges() -> None:
    board = position([0, 0, 6, 6])
    assert board.grid[5][0] is Player.FIRST
    assert board.grid[4][0] is Player.SECOND
    assert board.grid[5][6] is Player.FIRST
    assert board.grid[4][6] is Player.SECOND
    assert board.grid[3][0] is None
    assert board.current_player is Player.FIRST


def test_full_column_rejected_without_affecting_other_columns() -> None:
    board = position([0] * 6)
    assert board.legal_moves() == (1, 2, 3, 4, 5, 6)
    with pytest.raises(ValueError, match="full"):
        board.apply_move(0)
    assert board.move_count == 6
    assert board.apply_move(6).grid[5][6] is Player.FIRST


@pytest.mark.parametrize("move", [-1, 7, 100, -100, 1.0, True, None, "1"])
def test_invalid_column_types_and_bounds(move: object) -> None:
    with pytest.raises(ValueError, match="column"):
        Board().apply_move(move)  # type: ignore[arg-type]


@pytest.mark.parametrize("player", ["first", "invalid", 1, False, None])
def test_invalid_player_identity(player: object) -> None:
    with pytest.raises(ValueError, match="Player"):
        Board().apply_move(0, player=player)  # type: ignore[arg-type]


def test_explicit_player_must_match_turn() -> None:
    board = Board().apply_move(0, player=Player.FIRST)
    assert board.current_player is Player.SECOND
    with pytest.raises(ValueError, match="current player"):
        board.apply_move(1, player=Player.FIRST)
    assert board.apply_move(1, player=Player.SECOND).current_player is Player.FIRST


@pytest.mark.parametrize(
    "moves",
    [
        (0, 0, 1, 1, 2, 2, 3),
        (3, 0, 4, 0, 5, 1, 6),
        (0, 1, 0, 1, 0, 1, 0),
        (6, 5, 6, 5, 6, 5, 6),
        (0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3, 3),
        (6, 5, 5, 4, 2, 4, 4, 3, 2, 3, 1, 3, 3),
        (0, 6, 1, 6, 3, 5, 2),
    ],
)
def test_wins_and_terminal_enforcement(moves: tuple[int, ...]) -> None:
    board = position(moves)
    assert board.winner is Player.FIRST
    assert reference_winners(board) == {Player.FIRST}
    assert board.is_terminal
    assert board.legal_moves() == ()
    with pytest.raises(ValueError, match="ended"):
        board.apply_move(4)


def test_second_player_can_win() -> None:
    board = position([0, 6, 1, 6, 0, 6, 1, 6])
    assert board.winner is Player.SECOND
    assert board.is_terminal
    assert reference_winners(board) == {Player.SECOND}


def test_full_board_draw(draw_moves: tuple[int, ...]) -> None:
    board = position(draw_moves)
    assert board.move_count == 42
    assert board.is_terminal and board.winner is None
    assert board.legal_moves() == ()
    assert reference_winners(board) == set()
    with pytest.raises(ValueError, match="ended"):
        board.apply_move(0)


def test_parent_and_sibling_positions_are_immutable() -> None:
    parent = Board()
    left = parent.apply_move(0)
    right = parent.apply_move(6)
    assert parent.move_count == 0
    assert parent.grid[5] == (None,) * 7
    assert left.grid[5][0] is Player.FIRST and left.grid[5][6] is None
    assert right.grid[5][6] is Player.FIRST and right.grid[5][0] is None
    with pytest.raises(FrozenInstanceError):
        parent.move_count = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        parent.grid[0][0] = Player.FIRST  # type: ignore[index]


def test_render_has_symbols_and_column_labels() -> None:
    lines = position([0, 6]).render().splitlines()
    assert len(lines) == 7
    assert lines[5] == "X . . . . . O"
    assert lines[6] == "1 2 3 4 5 6 7"


def test_500_seeded_complete_games_against_independent_invariants() -> None:
    for seed in range(500):
        rng = random.Random(seed)
        board = Board()
        try:
            while True:
                count_first = sum(
                    cell is Player.FIRST for row in board.grid for cell in row
                )
                count_second = sum(
                    cell is Player.SECOND for row in board.grid for cell in row
                )
                assert count_first + count_second == board.move_count
                assert count_first in (count_second, count_second + 1)
                assert board.current_player is (
                    Player.FIRST if count_first == count_second else Player.SECOND
                )
                for col in range(BOARD_COLUMNS):
                    occupied = False
                    for row in range(BOARD_ROWS):
                        if board.grid[row][col] is not None:
                            occupied = True
                        elif occupied:
                            raise AssertionError(f"floating piece in column {col}")
                winners = reference_winners(board)
                assert len(winners) <= 1
                assert board.winner == next(iter(winners), None)
                assert board.is_terminal == (bool(winners) or board.move_count == 42)
                expected = (
                    ()
                    if board.is_terminal
                    else tuple(col for col in range(7) if board.grid[0][col] is None)
                )
                assert board.legal_moves() == expected
                if board.is_terminal:
                    with pytest.raises(ValueError, match="ended"):
                        board.apply_move(0)
                    break
                before = board
                col = rng.choice(expected)
                board = before.apply_move(col)
                differences = [
                    (r, c)
                    for r in range(6)
                    for c in range(7)
                    if before.grid[r][c] != board.grid[r][c]
                ]
                assert len(differences) == 1
                row, changed_col = differences[0]
                assert changed_col == col
                assert before.grid[row][col] is None
                assert board.grid[row][col] is before.current_player
                assert row == 5 or before.grid[row + 1][col] is not None
        except (AssertionError, ValueError) as exc:
            raise AssertionError(f"randomized game failed at seed {seed}") from exc
