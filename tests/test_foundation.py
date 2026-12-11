"""Smoke tests for project-wide setup contracts."""

from connect4_ai.config import (
    BOARD_COLUMNS,
    BOARD_ROWS,
    CONNECT_LENGTH,
    MOVE_BUDGETS_MS,
    PAIRED_STARTING_POSITIONS,
)
from connect4_ai.game import Player
from connect4_ai.matches import MatchRecord


def test_project_experiment_configuration() -> None:
    assert (BOARD_ROWS, BOARD_COLUMNS, CONNECT_LENGTH) == (6, 7, 4)
    assert MOVE_BUDGETS_MS == (100, 500, 1_000)
    assert PAIRED_STARTING_POSITIONS == 50


def test_match_record_captures_reproducibility_and_result() -> None:
    record = MatchRecord(
        match_id="smoke-001",
        seed=7,
        time_limit_ms=100,
        first_agent="agent-a",
        second_agent="agent-b",
        winner=Player.FIRST,
        moves=(3, 2, 3, 2),
    )

    assert record.seed == 7
    assert record.winner is Player.FIRST
    assert record.moves == (3, 2, 3, 2)
