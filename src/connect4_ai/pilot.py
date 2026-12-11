"""Reproducible pilot matches between alpha-beta and random play."""

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

from connect4_ai.agents.minimax import MinimaxAgent
from connect4_ai.agents.random_agent import RandomAgent
from connect4_ai.board import Board
from connect4_ai.game import Player


def run_pilot(games_per_side: int, budget_ms: int, seed: int) -> dict:
    """Run seeded empty-board games, recording every move and search statistic."""
    if games_per_side < 1 or budget_ms < 1:
        raise ValueError("games per side and budget must be positive")
    games = []
    for seat in (Player.FIRST, Player.SECOND):
        for game_index in range(games_per_side):
            game_seed = seed + game_index
            rng = random.Random(game_seed)
            agent = MinimaxAgent()
            random_agent = RandomAgent()
            board = Board()
            moves = []
            while not board.is_terminal:
                is_minimax = board.current_player is seat
                actor = agent if is_minimax else random_agent
                start = time.monotonic()
                move = actor.choose_move(board, time_limit_ms=budget_ms, rng=rng)
                elapsed_ms = (time.monotonic() - start) * 1000
                if move not in board.legal_moves() or type(move) is not int:
                    raise ValueError(f"illegal move {move!r} in game {game_seed}")
                stats = agent.last_search if is_minimax else None
                moves.append(
                    {
                        "player": board.current_player.value,
                        "column": move,
                        "elapsed_ms": elapsed_ms,
                        "completed_depth": stats.completed_depth if stats else None,
                        "nodes": stats.nodes if stats else None,
                        "cutoffs": stats.cutoffs if stats else None,
                        "timed_out": stats.timed_out if stats else None,
                    }
                )
                board = board.apply_move(move)
            games.append(
                {
                    "seed": game_seed,
                    "minimax_seat": seat.value,
                    "winner": board.winner.value if board.winner else None,
                    "moves": moves,
                }
            )
    search_moves = [
        move
        for game in games
        for move in game["moves"]
        if move["player"] == game["minimax_seat"]
    ]
    return {
        "config": {
            "games_per_side": games_per_side,
            "budget_ms": budget_ms,
            "base_seed": seed,
            "python": sys.version,
            "platform": platform.platform(),
        },
        "summary": {
            "games": len(games),
            "wins": sum(game["winner"] == game["minimax_seat"] for game in games),
            "losses": sum(
                game["winner"] is not None and game["winner"] != game["minimax_seat"]
                for game in games
            ),
            "draws": sum(game["winner"] is None for game in games),
            "illegal_moves": 0,
            "minimax_moves": len(search_moves),
            "median_move_ms": statistics.median(
                move["elapsed_ms"] for move in search_moves
            ),
            "max_move_ms": max(move["elapsed_ms"] for move in search_moves),
            "median_completed_depth": statistics.median(
                move["completed_depth"] for move in search_moves
            ),
            "nodes": sum(move["nodes"] for move in search_moves),
            "cutoffs": sum(move["cutoffs"] for move in search_moves),
        },
        "games": games,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-per-side", type=int, default=10)
    parser.add_argument("--budget-ms", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output", type=Path, default=Path("results") / "minimax_pilot.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    result = run_pilot(args.games_per_side, args.budget_ms, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
