"""Common agent contract."""

import random
from typing import Protocol

from connect4_ai.game import GameState, Move


class Agent(Protocol):
    """An agent chooses one legal move within a per-move time budget."""

    @property
    def name(self) -> str:
        """Return a stable display name for records and reports."""

    def choose_move(
        self,
        state: GameState,
        *,
        time_limit_ms: int,
        rng: random.Random,
    ) -> Move:
        """Choose a move using the supplied budget and reproducible RNG."""
