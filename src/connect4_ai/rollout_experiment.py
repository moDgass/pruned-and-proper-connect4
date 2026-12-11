"""Separate paired random-versus-tactical MCTS experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.rollouts import tactical_move
from connect4_ai.board import Board
from connect4_ai.game import Player
from connect4_ai.tournament import _board_from_moves, _seed, validate_file


class MeasuredTacticalRollout:
    """Measure tactical selection time, including interrupted rollouts."""

    def __init__(self) -> None:
        self.calls = 0
        self.elapsed_ns = 0

    def __call__(
        self, state: Board, rng: random.Random, check_time: Any
    ) -> Player | None:
        while not state.is_terminal:
            check_time()
            start = time.perf_counter_ns()
            try:
                move = tactical_move(state, rng, check_time)
            finally:
                self.elapsed_ns += time.perf_counter_ns() - start
                self.calls += 1
            state = state.apply_move(move)
        return state.winner


def play(
    budget: int, pair: int, swap: bool, opening: list[int], seed: int
) -> dict[str, Any]:
    board = _board_from_moves(opening)
    policy = MeasuredTacticalRollout()
    agents = {"random": MCTSAgent(), "tactical": MCTSAgent(rollout=policy)}
    seats = {
        "first": "tactical" if swap else "random",
        "second": "random" if swap else "tactical",
    }
    seeds = {
        name: _seed(seed, "rollout", budget, pair, int(swap), name) for name in agents
    }
    rngs = {name: random.Random(value) for name, value in seeds.items()}
    moves = []
    while not board.is_terminal:
        name = seats[board.current_player.value]
        agent = agents[name]
        policy.calls = policy.elapsed_ns = 0
        start = time.monotonic()
        move = agent.choose_move(board, time_limit_ms=budget, rng=rngs[name])
        elapsed = (time.monotonic() - start) * 1000
        if move not in board.legal_moves() or agent.last_search is None:
            raise RuntimeError("agent returned illegal move or missing diagnostics")
        moves.append(
            {
                "player": board.current_player.value,
                "agent": name,
                "column": move,
                "elapsed_ms": elapsed,
                "search": asdict(agent.last_search),
                "tactical_calls": policy.calls if name == "tactical" else 0,
                "tactical_ms": policy.elapsed_ns / 1e6 if name == "tactical" else 0,
            }
        )
        board = board.apply_move(move)
    winner = board.winner.value if board.winner else None
    return {
        "type": "game",
        "budget_ms": budget,
        "pair": pair,
        "swap": swap,
        "opening": opening,
        "seats": seats,
        "agent_seeds": seeds,
        "moves": moves,
        "winner": winner,
        "winner_agent": seats[winner] if winner else None,
    }


def validate(records: list[dict[str, Any]], *, require_complete: bool = True) -> None:
    """Replay every scheduled game and verify pair, seat, seed, and outcome."""
    manifest = records[0]
    if manifest.get("type") != "manifest" or (
        require_complete and records[-1].get("type") != "complete"
    ):
        raise ValueError("incomplete experiment")
    openings, budgets, seed = (
        manifest["openings"],
        manifest["budgets_ms"],
        manifest["seed"],
    )
    expected = {
        (b, p, s) for b in budgets for p in range(len(openings)) for s in (False, True)
    }
    seen = set()
    games = records[1:-1] if require_complete else records[1:]
    for game in games:
        if game.get("type") != "game" or type(game.get("swap")) is not bool:
            raise ValueError("invalid game record")
        key = (game["budget_ms"], game["pair"], game["swap"])
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate game: {key}")
        seen.add(key)
        budget, pair, swap = key
        seats = {
            "first": "tactical" if swap else "random",
            "second": "random" if swap else "tactical",
        }
        seeds = {
            name: _seed(seed, "rollout", budget, pair, int(swap), name)
            for name in seats.values()
        }
        if (
            game["opening"] != openings[pair]
            or game["seats"] != seats
            or game["agent_seeds"] != seeds
        ):
            raise ValueError("invalid opening, seats or seeds")
        board = _board_from_moves(game["opening"])
        if board.is_terminal:
            raise ValueError("opening is terminal")
        for move in game["moves"]:
            if (
                move["player"] != board.current_player.value
                or move["agent"] != seats[board.current_player.value]
            ):
                raise ValueError("incorrect player or agent")
            if not 0 <= move["elapsed_ms"] < float("inf") or move["tactical_ms"] < 0:
                raise ValueError("invalid timing")
            board = board.apply_move(move["column"])
        winner = board.winner.value if board.winner else None
        if (
            not board.is_terminal
            or game["winner"] != winner
            or game["winner_agent"] != (seats[winner] if winner else None)
        ):
            raise ValueError("invalid game result")
    if require_complete and (seen != expected or records[-1]["games"] != len(expected)):
        raise ValueError(f"missing {len(expected - seen)} games")


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize validated comparison games; timing overhead is inclusive."""
    validate(records)
    result = []
    for budget in records[0]["budgets_ms"]:
        games = [g for g in records[1:-1] if g["budget_ms"] == budget]
        summary: dict[str, Any] = {
            "budget_ms": budget,
            "games": len(games),
            "wins": {
                name: sum(g["winner_agent"] == name for g in games)
                for name in ("random", "tactical")
            },
            "draws": sum(g["winner_agent"] is None for g in games),
            "pairs": [
                {"pair": g["pair"], "swap": g["swap"], "winner": g["winner_agent"]}
                for g in games
            ],
        }
        for name in ("random", "tactical"):
            moves = [m for g in games for m in g["moves"] if m["agent"] == name]
            summary[name] = {
                "moves": len(moves),
                "median_ms": statistics.median(m["elapsed_ms"] for m in moves),
                "median_simulations": statistics.median(
                    m["search"]["simulations"] for m in moves
                ),
                "over_budget": sum(m["elapsed_ms"] > budget for m in moves),
                "over_10_ms": sum(m["elapsed_ms"] > budget + 10 for m in moves),
                "max_overrun_ms": max(m["elapsed_ms"] - budget for m in moves),
                "tactical_selection_ms": sum(m["tactical_ms"] for m in moves),
                "tactical_selection_calls": sum(m["tactical_calls"] for m in moves),
            }
        result.append(summary)
    return result


def run(baseline: Path, output: Path, pairs: int, seed: int) -> None:
    validate_file(baseline)
    with baseline.open(encoding="utf-8") as file:
        baseline_manifest = json.loads(file.readline())
    if not 1 <= pairs <= len(baseline_manifest["openings"]):
        raise ValueError("invalid opening count")
    manifest = {
        "type": "manifest",
        "schema": 1,
        "seed": seed,
        "budgets_ms": [100, 500, 1000],
        "openings": baseline_manifest["openings"][:pairs],
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "description": "MCTS random versus tactical; independent seeds, swapped seats",
        "source_sha256": {
            str(path.relative_to(Path(__file__).parent)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(Path(__file__).parent.rglob("*.py"))
        },
    }
    records = [manifest]
    with output.open("x", encoding="utf-8") as file:

        def write(record: dict[str, Any]) -> None:
            file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
            file.flush()

        write(manifest)
        for budget in manifest["budgets_ms"]:
            for pair, opening in enumerate(manifest["openings"]):
                for swap in (False, True):
                    game = play(budget, pair, swap, opening, seed)
                    records.append(game)
                    write(game)
                    print(
                        f"completed budget={budget} pair={pair} swap={swap}", flush=True
                    )
        completion = {"type": "complete", "games": len(records) - 1}
        validate(records + [completion])
        write(completion)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--baseline", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--pairs", type=int, default=2)
    runner.add_argument("--seed", type=int, default=2027)
    checker = sub.add_parser("validate")
    checker.add_argument("path", type=Path)
    summary = sub.add_parser("summary")
    summary.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.baseline, args.output, args.pairs, args.seed)
    else:
        with args.path.open(encoding="utf-8") as file:
            records = [json.loads(line) for line in file]
        validate(records)
        if args.command == "summary":
            print(json.dumps(summarize(records), indent=2))
        else:
            print(f"Validated {len(records) - 2} games")


if __name__ == "__main__":
    main()
