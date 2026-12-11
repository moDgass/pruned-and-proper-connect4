"""Agent match execution and replay tests."""

from dataclasses import replace

import pytest

from connect4_ai.agents.random_agent import RandomAgent
from connect4_ai.game import GameState, Move, Player
from connect4_ai.matches import MatchRecord, play_match, replay_match


def test_random_match_is_replayable_and_seeded() -> None:
    first, second = RandomAgent("first"), RandomAgent("second")
    record = play_match(first, second, match_id="game-1", seed=344, time_limit_ms=100)
    assert record == play_match(
        first, second, match_id="game-1", seed=344, time_limit_ms=100
    )
    board = replay_match(record)
    assert board.is_terminal and board.winner is record.winner
    assert board.move_count == len(record.moves)
    assert (record.first_agent, record.second_agent) == ("first", "second")


def test_replay_draw(draw_moves: tuple[int, ...]) -> None:
    record = MatchRecord("draw", 0, 100, "first", "second", None, draw_moves)
    board = replay_match(record)
    assert board.is_terminal and board.winner is None and board.move_count == 42


def test_replay_rejects_incomplete_tampered_and_extra_moves() -> None:
    record = play_match(
        RandomAgent(), RandomAgent(), match_id="test", seed=1, time_limit_ms=100
    )
    with pytest.raises(ValueError, match="complete"):
        replay_match(replace(record, moves=record.moves[:-1]))
    wrong_winner = Player.SECOND if record.winner is Player.FIRST else Player.FIRST
    with pytest.raises(ValueError, match="winner"):
        replay_match(replace(record, winner=wrong_winner))
    with pytest.raises(ValueError, match="ended"):
        replay_match(replace(record, moves=record.moves + (0,)))
    with pytest.raises(ValueError, match="column"):
        replay_match(replace(record, moves=(7,)))


@pytest.mark.parametrize(
    "seed,limit", [(True, 1), ("1", 1), (0, 0), (0, -1), (0, True)]
)
def test_invalid_match_configuration(seed: object, limit: object) -> None:
    with pytest.raises(ValueError):
        play_match(
            RandomAgent(),
            RandomAgent(),
            match_id="bad",
            seed=seed,  # type: ignore[arg-type]
            time_limit_ms=limit,  # type: ignore[arg-type]
        )


def test_invalid_agent_move_is_rejected() -> None:
    class BadAgent:
        name = "bad"

        def choose_move(
            self, state: GameState, *, time_limit_ms: int, rng: object
        ) -> Move:
            return 7

    with pytest.raises(ValueError, match="column"):
        play_match(BadAgent(), RandomAgent(), match_id="bad", seed=1, time_limit_ms=100)


def test_random_agent_rejects_terminal_state() -> None:
    import random

    record = play_match(
        RandomAgent(), RandomAgent(), match_id="test", seed=2, time_limit_ms=100
    )
    with pytest.raises(ValueError, match="no legal moves"):
        RandomAgent().choose_move(
            replay_match(record), time_limit_ms=100, rng=random.Random(1)
        )
