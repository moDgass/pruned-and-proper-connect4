"""Short diagnostic MCTS matches; not the final tournament."""

import argparse
import json
import platform
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.minimax import MinimaxAgent
from connect4_ai.agents.random_agent import RandomAgent
from connect4_ai.board import Board
from connect4_ai.config import MOVE_BUDGETS_MS


def run_pilots(seed: int) -> dict:
    """Run one game per opponent and budget, preserving each move's metrics."""
    games = []
    for budget_index, budget in enumerate(MOVE_BUDGETS_MS):
        for opponent_index, opponent_name in enumerate(("random", "mcts", "minimax")):
            game_seed = seed + budget_index * 3 + opponent_index
            rng = random.Random(game_seed)
            primary = MCTSAgent()
            opponent = {
                "random": RandomAgent,
                "mcts": MCTSAgent,
                "minimax": MinimaxAgent,
            }[opponent_name]()
            agents = (
                (primary, opponent) if budget_index % 2 == 0 else (opponent, primary)
            )
            primary_seat = "first" if budget_index % 2 == 0 else "second"
            board = Board()
            moves = []
            while not board.is_terminal:
                agent = agents[0 if board.current_player.value == "first" else 1]
                start = time.monotonic()
                move = agent.choose_move(board, time_limit_ms=budget, rng=rng)
                elapsed_ms = (time.monotonic() - start) * 1000
                if type(move) is not int or move not in board.legal_moves():
                    raise ValueError(f"illegal move {move!r} in game {game_seed}")
                stats = agent.last_search if isinstance(agent, MCTSAgent) else None
                moves.append(
                    {
                        "player": board.current_player.value,
                        "agent": agent.name,
                        "column": move,
                        "elapsed_ms": elapsed_ms,
                        "mcts": asdict(stats) if stats else None,
                    }
                )
                board = board.apply_move(move)
            games.append(
                {
                    "seed": game_seed,
                    "budget_ms": budget,
                    "opponent": opponent_name,
                    "primary_seat": primary_seat,
                    "winner": board.winner.value if board.winner else None,
                    "moves": moves,
                }
            )
    summary = []
    for game in games:
        primary_moves = [
            move for move in game["moves"] if move["player"] == game["primary_seat"]
        ]
        summary.append(
            {
                "budget_ms": game["budget_ms"],
                "opponent": game["opponent"],
                "primary_seat": game["primary_seat"],
                "winner": game["winner"],
                "moves": len(game["moves"]),
                "simulations_total": sum(
                    move["mcts"]["simulations"] for move in primary_moves
                ),
                "simulations_median": statistics.median(
                    move["mcts"]["simulations"] for move in primary_moves
                ),
                "median_ms": statistics.median(
                    move["elapsed_ms"] for move in primary_moves
                ),
                "max_ms": max(move["elapsed_ms"] for move in primary_moves),
            }
        )
    return {
        "seed": seed,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "illegal_moves": 0,
        "summary": summary,
        "games": games,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output", type=Path, default=Path("results") / "mcts_pilot.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    result = run_pilots(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
