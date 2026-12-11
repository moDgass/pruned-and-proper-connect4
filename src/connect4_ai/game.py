"""Shared game-state and player contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, TypeAlias

Move: TypeAlias = int


class Player(StrEnum):
    """The two sides in a Connect Four game."""

    FIRST = "first"
    SECOND = "second"


class GameState(Protocol):
    """Read-only interface required by agents and match orchestration."""

    @property
    def current_player(self) -> Player:
        """Return the player whose turn it is."""

    @property
    def winner(self) -> Player | None:
        """Return the winner, or ``None`` if there is no winner."""

    @property
    def is_terminal(self) -> bool:
        """Return whether the game has ended in a win or draw."""

    def legal_moves(self) -> tuple[Move, ...]:
        """Return legal column indices in a stable order."""

    def apply_move(self, move: Move) -> GameState:
        """Return the state produced by applying a legal move."""
