"""Display-independent game, replay, and asynchronous search controller."""

from __future__ import annotations

import json
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from connect4_ai.agents.mcts import MCTSAgent, MCTSStats
from connect4_ai.agents.minimax import MinimaxAgent, SearchStats
from connect4_ai.agents.rollouts import tactical_rollout
from connect4_ai.board import Board
from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS, CONNECT_LENGTH
from connect4_ai.game import Player

RED = "#ef535b"
YELLOW = "#f6c344"
COLORS = {Player.FIRST: RED, Player.SECOND: YELLOW}
MODES = (
    "Human vs Minimax",
    "Human vs MCTS",
    "Minimax vs MCTS",
    "MCTS vs Minimax",
    "Random vs Tactical MCTS",
    "Human vs Human",
    "Saved replay",
)


def column_at(x: float, left: float, cell: float) -> int | None:
    """Map canvas x coordinate to a zero-based column within the board."""
    if cell <= 0 or x < left or x >= left + BOARD_COLUMNS * cell:
        return None
    return int((x - left) // cell)


def winning_cells(board: Board) -> set[tuple[int, int]]:
    """Locate winning lines for highlighting after the engine declares a winner."""
    if board.winner is None:
        return set()
    result: set[tuple[int, int]] = set()
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLUMNS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(row + dr * i, col + dc * i) for i in range(CONNECT_LENGTH)]
                if all(
                    0 <= r < BOARD_ROWS
                    and 0 <= c < BOARD_COLUMNS
                    and board.grid[r][c] is board.winner
                    for r, c in cells
                ):
                    result.update(cells)
    return result


@dataclass(frozen=True)
class Replay:
    """Validated saved opening and subsequent moves."""

    name: str
    opening: tuple[int, ...]
    moves: tuple[int, ...]
    seats: dict[str, str]
    winner: str | None


def load_replays(path: Path) -> dict[str, Replay]:
    """Load and replay each example completely before offering it in the GUI."""
    records = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for item in records:
        game = item["game"]
        board = Board()
        for column in game["opening"]:
            board = board.apply_move(column)
        if board.is_terminal:
            raise ValueError(f"{item['id']}: terminal opening")
        for move in game["moves"]:
            if move["player"] != board.current_player.value:
                raise ValueError(f"{item['id']}: incorrect player")
            if move["agent"] != game["seats"][move["player"]]:
                raise ValueError(f"{item['id']}: incorrect agent")
            board = board.apply_move(move["column"])
        winner = board.winner.value if board.winner else None
        if not board.is_terminal or winner != game["winner"]:
            raise ValueError(f"{item['id']}: incorrect outcome")
        if (game["seats"][winner] if winner else None) != game["winner_agent"]:
            raise ValueError(f"{item['id']}: incorrect winning agent")
        name = item["id"]
        if name in result:
            raise ValueError(f"Duplicate replay name: {name}")
        result[name] = Replay(
            name,
            tuple(game["opening"]),
            tuple(move["column"] for move in game["moves"]),
            dict(game["seats"]),
            winner,
        )
    if not result:
        raise ValueError("No saved replays found")
    return result


class SearchCancelled(Exception):
    """Search was invalidated by a new session or window closure."""


@dataclass(frozen=True)
class SearchResult:
    generation: int
    board: Board
    move: int | None
    stats: SearchStats | MCTSStats | None
    error: str | None


class SearchWorker:
    """At most one cancellable daemon search, with a main-thread result queue."""

    def __init__(self) -> None:
        self.results: queue.SimpleQueue[SearchResult] = queue.SimpleQueue()
        self.thread: threading.Thread | None = None
        self.cancel_event = threading.Event()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def cancel(self) -> None:
        self.cancel_event.set()

    def start(self, generation: int, board: Board, agent: str, budget: int) -> None:
        if self.busy:
            raise RuntimeError("Search already running")
        self.cancel_event = threading.Event()
        cancelled = self.cancel_event

        def clock() -> float:
            if cancelled.is_set():
                raise SearchCancelled
            return time.monotonic()

        def run() -> None:
            try:
                if agent == "minimax":
                    search = MinimaxAgent(clock=clock)
                elif agent == "mcts-tactical":
                    search = MCTSAgent(clock=clock, rollout=tactical_rollout)
                elif agent == "mcts-random":
                    search = MCTSAgent(clock=clock)
                else:
                    raise ValueError(f"Unknown agent: {agent}")
                move = search.choose_move(
                    board, time_limit_ms=budget, rng=random.Random()
                )
                self.results.put(
                    SearchResult(generation, board, move, search.last_search, None)
                )
            except SearchCancelled:
                pass
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.results.put(SearchResult(generation, board, None, None, message))

        self.thread = threading.Thread(target=run, daemon=True, name="connect4-search")
        self.thread.start()


class GameController:
    """State transitions independent of Tk and rendering."""

    def __init__(self) -> None:
        self.board = Board()
        self.generation = 0
        self.mode = MODES[0]
        self.seats: dict[Player, str] = {}
        self.replay: Replay | None = None
        self.replay_index = 0
        self.paused = False
        self.error: str | None = None
        self.reset(MODES[0], Player.FIRST, "random")

    def reset(
        self, mode: str, human: Player, rollout: str, replay: Replay | None = None
    ) -> None:
        if mode not in MODES or rollout not in {"random", "tactical"}:
            raise ValueError("Invalid mode or rollout policy")
        if mode == "Saved replay" and replay is None:
            raise ValueError("Select an available replay")
        ai = f"mcts-{rollout}"
        if mode in {"Human vs Minimax", "Human vs MCTS"}:
            other = Player.SECOND if human is Player.FIRST else Player.FIRST
            seats = {
                human: "human",
                other: "minimax" if mode.endswith("Minimax") else ai,
            }
        else:
            seats = {
                "Minimax vs MCTS": ("minimax", ai),
                "MCTS vs Minimax": (ai, "minimax"),
                "Random vs Tactical MCTS": ("mcts-random", "mcts-tactical"),
                "Human vs Human": ("human", "human"),
                "Saved replay": ("replay", "replay"),
            }[mode]
            seats = dict(zip((Player.FIRST, Player.SECOND), seats, strict=True))
        board = Board()
        if replay:
            for column in replay.opening:
                board = board.apply_move(column)
        self.generation += 1
        self.board, self.mode, self.seats = board, mode, seats
        self.replay, self.replay_index = replay, 0
        self.paused, self.error = False, None

    @property
    def next_agent(self) -> str | None:
        if self.board.is_terminal or self.paused or self.error or self.replay:
            return None
        agent = self.seats[self.board.current_player]
        return None if agent == "human" else agent

    def human_move(self, column: int) -> Board:
        if (
            self.replay
            or self.paused
            or self.seats[self.board.current_player] != "human"
        ):
            raise ValueError("It is not a human turn")
        return self.board.apply_move(column)

    def commit(self, board: Board) -> None:
        self.board = board

    def accept_result(self, result: SearchResult) -> Board | None:
        if result.generation != self.generation or result.board != self.board:
            return None
        if result.error is not None:
            self.error = result.error
            return None
        if result.move not in self.board.legal_moves():
            self.error = "AI returned an illegal move"
            return None
        return self.board.apply_move(result.move)

    def replay_step(self) -> Board:
        if self.replay is None or self.replay_index >= len(self.replay.moves):
            raise ValueError("No replay move available")
        result = self.board.apply_move(self.replay.moves[self.replay_index])
        self.replay_index += 1
        if self.replay_index == len(self.replay.moves):
            winner = result.winner.value if result.winner else None
            if not result.is_terminal or winner != self.replay.winner:
                raise ValueError("Replay outcome does not match the saved record")
        return result
