"""Reproduce the post-hoc, pair-preserving tactical timing sensitivity analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from connect4_ai.analysis import paired_interval, percentile
from connect4_ai.rollout_experiment import validate

EXTREME_EXCESS_MS = 1000


def summarize(games: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    pairs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        pairs[game["pair"]].append(game)
    if not pairs or any(
        len(pair) != 2 or {game["swap"] for game in pair} != {False, True}
        for pair in pairs.values()
    ):
        raise ValueError("each retained opening must have both seat assignments")
    scores = [
        sum(
            1
            if game["winner_agent"] == "tactical"
            else 0.5
            if game["winner_agent"] is None
            else 0
            for game in pair
        )
        / 2
        for _, pair in sorted(pairs.items())
    ]
    wins = Counter(game["winner_agent"] or "draw" for game in games)
    timing = {}
    for name in ("random", "tactical"):
        moves = [
            move for game in games for move in game["moves"] if move["agent"] == name
        ]
        elapsed = [move["elapsed_ms"] for move in moves]
        excess = [max(0.0, value - budget) for value in elapsed]
        timing[name] = {
            "moves": len(moves),
            "mean_elapsed_ms": statistics.fmean(elapsed),
            "median_elapsed_ms": statistics.median(elapsed),
            "p95_excess_ms": percentile(excess, 0.95),
            "p99_excess_ms": percentile(excess, 0.99),
            "max_excess_ms": max(excess),
            "total_excess_ms": sum(excess),
            "excess_over_10_ms": sum(value > 10 for value in excess),
            "excess_over_1000_ms": sum(value > 1000 for value in excess),
        }
    return {
        "games": len(games),
        "pairs": len(pairs),
        "tactical_wins": wins["tactical"],
        "tactical_losses": wins["random"],
        "draws": wins["draw"],
        "tactical_score": statistics.fmean(scores),
        "paired_bootstrap_95": paired_interval(scores),
        "timing": timing,
    }


def analyze(records: list[dict[str, Any]]) -> dict[str, Any]:
    validate(records)
    games = records[1:-1]
    extreme = []
    excluded_pairs: set[tuple[int, int]] = set()
    for game in games:
        budget = game["budget_ms"]
        for number, move in enumerate(game["moves"], 1):
            excess = move["elapsed_ms"] - budget
            if excess > EXTREME_EXCESS_MS:
                excluded_pairs.add((budget, game["pair"]))
                extreme.append(
                    {
                        "budget_ms": budget,
                        "pair": game["pair"],
                        "swap": game["swap"],
                        "move_after_opening": number,
                        "board_ply": len(game["opening"]) + number,
                        "agent": move["agent"],
                        "column_one_based": move["column"] + 1,
                        "elapsed_ms": move["elapsed_ms"],
                        "excess_ms": excess,
                        "search_elapsed_ms": move["search"]["elapsed_ms"],
                        "simulations": move["search"]["simulations"],
                        "tactical_selection_ms": move["tactical_ms"],
                        "winner_agent": game["winner_agent"],
                    }
                )
    excluded_games = [
        {
            "budget_ms": game["budget_ms"],
            "pair": game["pair"],
            "swap": game["swap"],
            "winner_agent": game["winner_agent"],
        }
        for game in games
        if (game["budget_ms"], game["pair"]) in excluded_pairs
    ]
    results = []
    for budget in records[0]["budgets_ms"]:
        group = [game for game in games if game["budget_ms"] == budget]
        retained = [
            game for game in group if (budget, game["pair"]) not in excluded_pairs
        ]
        results.append(
            {
                "budget_ms": budget,
                "all_games": summarize(group, budget),
                "excluding_affected_pairs": summarize(retained, budget),
            }
        )
    return {
        "method": (
            "Post-hoc: flag external move elapsed minus budget strictly above "
            "1000 ms, then exclude both seat assignments of each flagged "
            "opening at that budget only. Original analysis is unchanged. "
            "95% percentile bootstrap: 10000 resamples of pair-average tactical "
            "scores, seed 2026; win=1, draw=0.5, loss=0. Timing excess is "
            "max(0, elapsed minus budget); means are move-weighted."
        ),
        "extreme_excess_threshold_ms": EXTREME_EXCESS_MS,
        "extreme_moves": extreme,
        "excluded_games": excluded_games,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.input.read_bytes()
    records = [json.loads(line) for line in data.splitlines()]
    report = analyze(records)
    report["input_path"] = str(args.input)
    report["input_sha256"] = hashlib.sha256(data).hexdigest()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
