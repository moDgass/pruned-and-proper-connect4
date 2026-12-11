"""Controlled rollout cost measurements on identical recorded positions."""

import argparse
import json
import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.rollouts import random_rollout, tactical_move, tactical_rollout
from connect4_ai.board import Board, _wins_from
from connect4_ai.game import Player
from connect4_ai.tournament import _board_from_moves, validate_file


def measure_policy(
    policy: Callable[[Board, random.Random, Callable[[], None]], Player | None],
    measured: list[int],
) -> Callable[[Board, random.Random, Callable[[], None]], Player | None]:
    def timed(
        state: Board, rng: random.Random, check_time: Callable[[], None]
    ) -> Player | None:
        start = time.perf_counter_ns()
        try:
            return policy(state, rng, check_time)
        finally:
            measured[0] += time.perf_counter_ns() - start

    return timed


def profile(positions: list[Board], repetitions: int = 20) -> dict[str, Any]:
    """Measure separate tactical scan phases and seeded full rollouts."""
    wins_ns = blocks_ns = win_scans = block_scans = 0
    for state in positions:
        opponent = (
            Player.SECOND if state.current_player is Player.FIRST else Player.FIRST
        )
        for _ in range(repetitions):
            start = time.perf_counter_ns()
            wins = [c for c in state.legal_moves() if state.apply_move(c).winner]
            wins_ns += time.perf_counter_ns() - start
            win_scans += 1
            if wins:
                continue
            start = time.perf_counter_ns()
            for col in state.legal_moves():
                row = next(r for r in range(5, -1, -1) if state.grid[r][col] is None)
                grid = list(state.grid)
                cells = list(grid[row])
                cells[col] = opponent
                grid[row] = tuple(cells)
                _wins_from(tuple(grid), row, col)
            blocks_ns += time.perf_counter_ns() - start
            block_scans += 1
    policies = {}
    for name, policy in (("random", random_rollout), ("tactical", tactical_rollout)):
        elapsed, lengths, search_elapsed, inside = [], [], [], []
        for i, initial in enumerate(positions):
            for j in range(repetitions):
                rng = random.Random(10000 + i * repetitions + j)
                state = initial
                start = time.perf_counter_ns()
                policy(state, rng, lambda: None)
                elapsed.append(time.perf_counter_ns() - start)
                # Replay the same RNG stream to measure length without timing it.
                rng = random.Random(10000 + i * repetitions + j)
                while not state.is_terminal:
                    move = (
                        rng.choice(state.legal_moves())
                        if name == "random"
                        else tactical_move(state, rng)
                    )
                    state = state.apply_move(move)
                lengths.append(state.move_count - initial.move_count)

            measured = [0]
            agent = MCTSAgent(rollout=measure_policy(policy, measured))
            start = time.perf_counter_ns()
            agent.choose_move_iterations(
                initial, iterations=20, rng=random.Random(9000 + i)
            )
            total = time.perf_counter_ns() - start
            search_elapsed.append(total)
            inside.append(measured[0])
        policies[name] = {
            "rollouts": len(elapsed),
            "mean_rollout_ms": statistics.fmean(elapsed) / 1e6,
            "mean_rollout_plies": statistics.fmean(lengths),
            "mean_ms_per_rollout_ply": sum(elapsed) / sum(lengths) / 1e6,
            "mcts_search_total_ms": sum(search_elapsed) / 1e6,
            "mcts_rollout_inclusive_ms": sum(inside) / 1e6,
            "mcts_non_rollout_ms": (sum(search_elapsed) - sum(inside)) / 1e6,
            "mcts_iterations_per_position": 20,
        }
    return {
        "positions": len(positions),
        "repetitions": repetitions,
        "win_scans": win_scans,
        "mean_win_scan_ms": wins_ns / win_scans / 1e6,
        "block_scans": block_scans,
        "mean_block_scan_ms": blocks_ns / block_scans / 1e6 if block_scans else None,
        "policies": policies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=10)
    args = parser.parse_args()
    validate_file(args.baseline)
    with args.baseline.open(encoding="utf-8") as file:
        manifest = json.loads(file.readline())
    if not 1 <= args.positions <= len(manifest["openings"]) or args.repetitions < 1:
        parser.error("invalid positions or repetitions")
    positions = [
        _board_from_moves(moves) for moves in manifest["openings"][: args.positions]
    ]
    result = profile(positions, args.repetitions)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
