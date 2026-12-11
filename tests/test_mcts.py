"""UCT tree, reward, simulation and agent integration tests."""

import math
import random
import time

import pytest

from connect4_ai.agents.mcts import MCTSAgent, Node, select, uct_score
from connect4_ai.agents.minimax import MinimaxAgent
from connect4_ai.agents.random_agent import RandomAgent
from connect4_ai.agents.rollouts import random_rollout
from connect4_ai.board import Board
from connect4_ai.game import Player
from connect4_ai.matches import play_match, replay_match


def position(moves: list[int] | tuple[int, ...]) -> Board:
    state = Board()
    for move in moves:
        state = state.apply_move(move)
    return state


def test_node_expands_each_action_once_without_mutation() -> None:
    node = Node(Board())
    assert node.visits == 0 and node.reward == 0 and len(node.untried) == 7
    assert node.player_just_moved is Player.SECOND
    rng = random.Random(12)
    children = [node.expand(rng) for _ in range(7)]
    assert len({child.move for child in children}) == 7
    assert set(node.children) == set(range(7))
    assert node.state == Board()
    for child in children:
        assert child.parent is node
        assert child.player_just_moved is Player.FIRST
        assert child.state == node.state.apply_move(child.move)
    with pytest.raises(ValueError):
        node.expand(rng)


def test_uct_formula_and_zero_visits() -> None:
    assert math.isinf(uct_score(0, 0, 0, math.sqrt(2)))
    assert uct_score(100, 10, 7, 1.5) == pytest.approx(
        0.7 + 1.5 * math.sqrt(math.log(100) / 10)
    )
    with pytest.raises(ValueError):
        uct_score(0, 1, 0, 1)


def test_selection_uses_child_mover_perspective_and_exploration() -> None:
    root = Node(Board())
    rng = random.Random(3)
    children = [root.expand(rng) for _ in range(7)]
    root.visits = 70
    for child in children:
        child.visits = 10
        child.reward = 2
    children[4].reward = 9
    assert select(root, 0) is children[4]
    children[2].visits = 0
    assert select(root, math.sqrt(2)) is children[2]


def test_opponent_node_selects_opponents_best_child() -> None:
    root = Node(Board())
    parent = root.expand(random.Random(0))
    children = [parent.expand(random.Random(i)) for i in range(7)]
    parent.visits = 70
    for child in children:
        child.visits = 10
        child.reward = 0
    children[3].reward = 10
    assert children[3].player_just_moved is Player.SECOND
    assert select(parent, 0) is children[3]


@pytest.mark.parametrize(
    "winner,expected",
    [(Player.FIRST, (0, 1, 0)), (Player.SECOND, (1, 0, 1)), (None, (0.5, 0.5, 0.5))],
)
def test_backpropagation_alternating_perspectives(winner, expected) -> None:
    root = Node(Board())
    first = root.expand(random.Random(0))
    second = first.expand(random.Random(1))
    second.backpropagate(winner)
    assert (root.visits, first.visits, second.visits) == (1, 1, 1)
    assert (root.reward, first.reward, second.reward) == expected


def test_terminal_selection_and_rollout() -> None:
    board = position([0, 1, 0, 1, 0, 1, 0])
    node = Node(board)
    assert not node.untried
    assert select(node, math.sqrt(2)) is node
    assert random_rollout(board, random.Random(0), lambda: None) is Player.FIRST
    with pytest.raises(ValueError):
        node.expand(random.Random())


def test_rollout_is_seeded_and_does_not_mutate_position() -> None:
    board = position([3, 2, 4, 1])
    before = board.grid
    one = random_rollout(board, random.Random(9), lambda: None)
    two = random_rollout(board, random.Random(9), lambda: None)
    assert one == two and one in (Player.FIRST, Player.SECOND, None)
    assert board.grid == before and board.move_count == 4


def test_iteration_budget_reproducibility_and_tree_invariants() -> None:
    board = Board()
    a, b = MCTSAgent(), MCTSAgent()
    one = a.choose_move_iterations(board, iterations=120, rng=random.Random(44))
    two = b.choose_move_iterations(board, iterations=120, rng=random.Random(44))
    assert one == two
    assert a.last_search is not None and b.last_search is not None
    assert a.last_search.root_children == b.last_search.root_children
    assert a.last_search.simulations == 120
    assert a.last_search.nodes_expanded == 120
    assert a.last_search.max_tree_depth >= 2
    assert sum(child.visits for child in a.last_search.root_children) == 120
    assert one == min(
        child.move
        for child in a.last_search.root_children
        if child.visits == max(c.visits for c in a.last_search.root_children)
    )


def test_immediate_wins_controlled_iterations() -> None:
    board = position([0, 6, 1, 6, 2, 5])
    agent = MCTSAgent()
    move = agent.choose_move_iterations(board, iterations=1500, rng=random.Random(10))
    assert move == 3


def test_zero_iterations_zero_time_and_disabled_diagnostics() -> None:
    agent = MCTSAgent()
    board = position([3] * 6)
    assert (
        agent.choose_move_iterations(board, iterations=0, rng=random.Random())
        in board.legal_moves()
    )
    assert agent.last_search is not None and agent.last_search.simulations == 0
    assert (
        agent.choose_move(board, time_limit_ms=0, rng=random.Random())
        in board.legal_moves()
    )
    assert agent.last_search is not None and agent.last_search.timed_out
    disabled = MCTSAgent(diagnostics=False)
    assert (
        disabled.choose_move_iterations(board, iterations=10, rng=random.Random(1))
        in board.legal_moves()
    )
    assert disabled.last_search is None


def test_interrupted_rollout_does_not_count_as_simulation() -> None:
    calls = 0

    def clock() -> float:
        nonlocal calls
        calls += 1
        return 0 if calls < 5 else 1

    agent = MCTSAgent(clock=clock)
    move = agent.choose_move(Board(), time_limit_ms=1, rng=random.Random(0))
    stats = agent.last_search
    assert move == 3
    assert stats is not None and stats.timed_out
    assert stats.simulations == 0 and stats.nodes_expanded == 1
    assert stats.root_children[0].visits == 0
    assert stats.root_children[0].mean_reward is None


@pytest.mark.parametrize("budget", [100, 500, 1000])
def test_timed_search(budget: int) -> None:
    agent = MCTSAgent()
    start = time.monotonic()
    move = agent.choose_move(Board(), time_limit_ms=budget, rng=random.Random(5))
    assert time.monotonic() - start < budget / 1000 + 1
    assert move in Board().legal_moves()
    assert agent.last_search is not None and agent.last_search.simulations > 0
    assert agent.last_search.selected_move == move


def test_terminal_and_invalid_configuration() -> None:
    agent = MCTSAgent()
    with pytest.raises(ValueError):
        agent.choose_move(
            position([0, 1, 0, 1, 0, 1, 0]), time_limit_ms=1, rng=random.Random()
        )
    for value in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            MCTSAgent(exploration=value)
    with pytest.raises(ValueError):
        agent.choose_move(Board(), time_limit_ms=-1, rng=random.Random())
    with pytest.raises(ValueError):
        agent.choose_move_iterations(Board(), iterations=-1, rng=random.Random())


@pytest.mark.parametrize("opponent", [RandomAgent, MCTSAgent, MinimaxAgent])
def test_complete_matches(opponent) -> None:
    record = play_match(
        MCTSAgent(), opponent(), match_id="mcts", seed=3, time_limit_ms=5
    )
    assert replay_match(record).is_terminal
