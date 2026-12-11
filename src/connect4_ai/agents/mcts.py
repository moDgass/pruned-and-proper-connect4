"""Monte Carlo tree search with UCT and random rollouts."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from connect4_ai.agents.rollouts import random_rollout
from connect4_ai.board import Board
from connect4_ai.game import GameState, Move, Player


def _opponent(player: Player) -> Player:
    return Player.SECOND if player is Player.FIRST else Player.FIRST


@dataclass(slots=True)
class Node:
    """Node reward is for the player who made the move leading to it.

    At the root this is the opponent of the player to move. A win is 1, a loss
    0, and a draw 0.5. Thus each parent maximizes its children's mean rewards.
    """

    state: Board
    parent: Node | None = None
    move: Move | None = None
    children: dict[Move, Node] = field(default_factory=dict)
    untried: list[Move] = field(init=False)
    visits: int = 0
    reward: float = 0.0

    def __post_init__(self) -> None:
        self.untried = list(self.state.legal_moves())

    @property
    def player_just_moved(self) -> Player:
        return _opponent(self.state.current_player)

    def expand(self, rng: random.Random) -> Node:
        """Expand one untried action without modifying the parent state."""
        if not self.untried:
            raise ValueError("node has no untried legal moves")
        move = self.untried.pop(rng.randrange(len(self.untried)))
        child = Node(self.state.apply_move(move), parent=self, move=move)
        self.children[move] = child
        return child

    def backpropagate(self, winner: Player | None) -> None:
        """Update each ancestor from its own preceding mover's perspective."""
        node: Node | None = self
        while node is not None:
            node.visits += 1
            node.reward += (
                0.5 if winner is None else float(winner is node.player_just_moved)
            )
            node = node.parent


def uct_score(parent_visits: int, child_visits: int, reward: float, c: float) -> float:
    """Return UCT value; unvisited children have priority."""
    if child_visits == 0:
        return math.inf
    if parent_visits < 1:
        raise ValueError("visited children require a visited parent")
    return reward / child_visits + c * math.sqrt(math.log(parent_visits) / child_visits)


def select(root: Node, exploration: float) -> Node:
    """Follow UCT through fully expanded nodes, stopping at a leaf or terminal."""
    node = root
    while not node.state.is_terminal and not node.untried:
        node = max(
            node.children.values(),
            key=lambda child: uct_score(
                node.visits, child.visits, child.reward, exploration
            ),
        )
    return node


@dataclass(frozen=True, slots=True)
class ChildStats:
    move: Move
    visits: int
    mean_reward: float | None


@dataclass(frozen=True, slots=True)
class MCTSStats:
    simulations: int
    nodes_expanded: int
    max_tree_depth: int
    root_children: tuple[ChildStats, ...]
    elapsed_ms: float
    selected_move: Move
    timed_out: bool


class _Timeout(Exception):
    pass


class MCTSAgent:
    """UCT agent; a new tree is built for every move."""

    name = "mcts"

    def __init__(
        self,
        *,
        exploration: float = math.sqrt(2),
        diagnostics: bool = True,
        clock: Callable[[], float] = time.monotonic,
        rollout: Callable[
            [Board, random.Random, Callable[[], None]], Player | None
        ] = random_rollout,
    ) -> None:
        if not math.isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and nonnegative")
        self.exploration = exploration
        self.diagnostics = diagnostics
        self.clock = clock
        self.rollout = rollout
        self.last_search: MCTSStats | None = None

    def choose_move(
        self, state: GameState, *, time_limit_ms: int, rng: random.Random
    ) -> Move:
        """Search under a cooperative time budget; zero allows a legal fallback."""
        start = self.clock()
        self.last_search = None
        if not isinstance(state, Board):
            raise TypeError("MCTS requires a Connect Four Board")
        if type(time_limit_ms) is not int or time_limit_ms < 0:
            raise ValueError("time_limit_ms must be a nonnegative integer")
        deadline = start + time_limit_ms / 1000

        def check_time() -> None:
            if self.clock() >= deadline:
                raise _Timeout

        return self._run(state, rng, start, check_time, None)

    def choose_move_iterations(
        self, state: Board, *, iterations: int, rng: random.Random
    ) -> Move:
        """Run an exact number of simulations for reproducible experiments/tests."""
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        self.last_search = None
        start = self.clock()
        return self._run(state, rng, start, lambda: None, iterations)

    def _run(
        self,
        state: Board,
        rng: random.Random,
        start: float,
        check_time: Callable[[], None],
        iterations: int | None,
    ) -> Move:
        root = Node(state)
        if not root.untried:
            raise ValueError("cannot search a terminal position")
        fallback = min(root.untried, key=lambda move: (abs(move - 3), move))
        expanded = max_depth = simulations = 0
        timed_out = False
        while iterations is None or simulations < iterations:
            try:
                check_time()
                node = select(root, self.exploration)
                check_time()
                if node.untried:
                    node = node.expand(rng)
                    expanded += 1
                    if self.diagnostics:
                        depth = 0
                        ancestor = node
                        while ancestor.parent is not None:
                            depth += 1
                            ancestor = ancestor.parent
                        max_depth = max(max_depth, depth)
                winner = self.rollout(node.state, rng, check_time)
                check_time()
                node.backpropagate(winner)
                simulations += 1
            except _Timeout:
                timed_out = True
                break
        visited = [
            (move, child) for move, child in root.children.items() if child.visits
        ]
        # Ties are resolved by move number, never by the UCT exploration term.
        selected = (
            max(visited, key=lambda item: (item[1].visits, -item[0]))[0]
            if visited
            else fallback
        )
        if self.diagnostics:
            self.last_search = MCTSStats(
                simulations=simulations,
                nodes_expanded=expanded,
                max_tree_depth=max_depth,
                root_children=tuple(
                    ChildStats(
                        move,
                        child.visits,
                        child.reward / child.visits if child.visits else None,
                    )
                    for move, child in sorted(root.children.items())
                ),
                elapsed_ms=(self.clock() - start) * 1000,
                selected_move=selected,
                timed_out=timed_out,
            )
        return selected
