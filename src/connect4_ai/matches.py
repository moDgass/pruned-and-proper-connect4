"""Match execution and replay using the shared rules."""

import random
from dataclasses import dataclass

from connect4_ai.agents.base import Agent
from connect4_ai.board import Board
from connect4_ai.game import Move, Player


@dataclass(frozen=True, slots=True)
class MatchRecord:
    """Outcome and replayable move sequence for one completed game."""

    match_id: str
    seed: int
    time_limit_ms: int
    first_agent: str
    second_agent: str
    winner: Player | None
    moves: tuple[Move, ...]


def play_match(
    first: Agent,
    second: Agent,
    *,
    match_id: str,
    seed: int,
    time_limit_ms: int,
) -> MatchRecord:
    """Play from an empty board, propagating illegal agent moves as errors.

    The time budget is supplied to agents but is not enforced by this runner.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(time_limit_ms) is not int or time_limit_ms <= 0:
        raise ValueError("time_limit_ms must be a positive integer")
    state = Board()
    rng = random.Random(seed)
    history: list[Move] = []
    while not state.is_terminal:
        agent = first if state.current_player is Player.FIRST else second
        move = agent.choose_move(state, time_limit_ms=time_limit_ms, rng=rng)
        state = state.apply_move(move)
        history.append(move)
    return MatchRecord(
        match_id=match_id,
        seed=seed,
        time_limit_ms=time_limit_ms,
        first_agent=first.name,
        second_agent=second.name,
        winner=state.winner,
        moves=tuple(history),
    )


def replay_match(record: MatchRecord) -> Board:
    """Replay a complete match, rejecting illegal or inconsistent records."""
    state = Board()
    for move in record.moves:
        state = state.apply_move(move)
    if not state.is_terminal:
        raise ValueError("record does not contain a complete game")
    if record.winner is not state.winner:
        raise ValueError("record winner does not match the replayed game")
    return state
