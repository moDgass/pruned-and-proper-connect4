"""A reproducible random-move baseline."""

import random

from connect4_ai.game import GameState, Move


class RandomAgent:
    """Select uniformly from the legal moves using the supplied RNG."""

    def __init__(self, name: str = "random") -> None:
        self.name = name

    def choose_move(
        self,
        state: GameState,
        *,
        time_limit_ms: int,
        rng: random.Random,
    ) -> Move:
        """Return a legal move, raising if the position is terminal."""
        moves = state.legal_moves()
        if not moves:
            raise ValueError("cannot choose a move when no legal moves exist")
        return rng.choice(moves)
