"""Pair-aware analysis of a replay-validated baseline tournament."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from connect4_ai.tournament import validate_file


def percentile(values: list[float], fraction: float) -> float:
    """Linear-interpolated empirical percentile."""
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def paired_interval(scores: list[float], seed: int = 2026) -> tuple[float, float]:
    """95% percentile bootstrap interval, resampling opening pairs."""
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(scores, k=len(scores))) for _ in range(10000)]
    return percentile(means, 0.025), percentile(means, 0.975)


def analyze(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Independently summarize wins, paired scores, search effort, and timing."""
    output = []
    for budget in sorted({game["budget_ms"] for game in games}):
        group = [game for game in games if game["budget_ms"] == budget]
        pairs: dict[int, list[str]] = defaultdict(list)
        for game in group:
            pairs[game["pair"]].append(game["winner_agent"] or "draw")
        if any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError("each opening must have exactly two games")
        scores = [
            sum(
                1 if result == "minimax" else 0.5 if result == "draw" else 0
                for result in pair
            )
            / 2
            for pair in pairs.values()
        ]
        categories = Counter("/".join(sorted(pair)) for pair in pairs.values())
        wins = Counter(game["winner_agent"] or "draw" for game in group)
        agents = {}
        for name in ("minimax", "mcts"):
            moves = [
                move
                for game in group
                for move in game["moves"]
                if move["agent"] == name
            ]
            times = [move["elapsed_ms"] for move in moves]
            overruns = [max(0.0, value - budget) for value in times]
            key = "completed_depth" if name == "minimax" else "simulations"
            agents[name] = {
                "moves": len(moves),
                "median_ms": statistics.median(times),
                "median_effort": statistics.median(
                    move["search"][key] for move in moves
                ),
                "over_budget": sum(value > budget for value in times),
                "over_10_ms": sum(value > 10 for value in overruns),
                "over_50_ms": sum(value > 50 for value in overruns),
                "over_100_ms": sum(value > 100 for value in overruns),
                "overrun_p95_ms": percentile(overruns, 0.95),
                "overrun_p99_ms": percentile(overruns, 0.99),
                "overrun_max_ms": max(overruns),
            }
        output.append(
            {
                "budget_ms": budget,
                "games": len(group),
                "pairs": len(pairs),
                "wins": dict(wins),
                "paired_categories": dict(categories),
                "minimax_score": statistics.fmean(scores),
                "paired_bootstrap_95": paired_interval(scores),
                "agents": agents,
            }
        )
    return output


def plot(
    games: list[dict[str, Any]], summaries: list[dict[str, Any]], out: Path
) -> None:
    """Write figures, with per-move distributions and per-pair outcome counts."""
    import matplotlib.pyplot as plt

    budgets = [s["budget_ms"] for s in summaries]
    fig, ax = plt.subplots()
    bottom = [0] * len(budgets)
    for label, key in (
        ("Minimax win", "minimax"),
        ("MCTS win", "mcts"),
        ("Draw", "draw"),
    ):
        counts = [s["wins"].get(key, 0) for s in summaries]
        ax.bar([str(b) for b in budgets], counts, bottom=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, counts, strict=True)]
    ax.set(title="Game outcomes by budget", xlabel="Budget (ms)", ylabel="Games")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "outcomes.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots()
    means = [s["minimax_score"] for s in summaries]
    bounds = [s["paired_bootstrap_95"] for s in summaries]
    ax.errorbar(
        budgets,
        means,
        yerr=[
            [m - b[0] for m, b in zip(means, bounds, strict=True)],
            [b[1] - m for m, b in zip(means, bounds, strict=True)],
        ],
        fmt="o-",
    )
    ax.set(
        title="Minimax score: 50 opening pairs per budget",
        xlabel="Budget (ms)",
        ylabel="Mean score (win=1, draw=0.5)",
    )
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "paired_score.png", dpi=150)
    plt.close(fig)

    for metric, title, ylabel in (
        ("elapsed_ms", "Move time distribution", "Elapsed time (ms)"),
        (
            "overrun",
            "Move time overrun distribution",
            "Overrun (ms, negative = under budget)",
        ),
        ("completed_depth", "Minimax completed depth", "Depth (plies)"),
        ("simulations", "MCTS completed simulations", "Simulations per move"),
    ):
        data, labels = [], []
        for budget in budgets:
            for name in ("minimax", "mcts"):
                if metric == "completed_depth" and name != "minimax":
                    continue
                if metric == "simulations" and name != "mcts":
                    continue
                moves = [
                    m
                    for g in games
                    if g["budget_ms"] == budget
                    for m in g["moves"]
                    if m["agent"] == name
                ]
                values = [
                    m["elapsed_ms"] - budget
                    if metric == "overrun"
                    else m["elapsed_ms"]
                    if metric == "elapsed_ms"
                    else m["search"][metric]
                    for m in moves
                ]
                data.append(values)
                labels.append(f"{budget}\n{name}\nn={len(values)}")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1), labels)
        ax.set(
            title=title + " (boxplots omit outliers)",
            ylabel=ylabel,
            xlabel="Budget (ms) / agent",
        )
        if metric == "overrun":
            ax.axhline(0, color="black", linewidth=0.7)
        fig.tight_layout()
        fig.savefig(out / f"{metric}.png", dpi=150)
        plt.close(fig)

    categories = sorted({key for s in summaries for key in s["paired_categories"]})
    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = [0] * len(budgets)
    for category in categories:
        counts = [s["paired_categories"].get(category, 0) for s in summaries]
        ax.bar([str(b) for b in budgets], counts, bottom=bottom, label=category)
        bottom = [a + b for a, b in zip(bottom, counts, strict=True)]
    ax.set(
        title="Outcomes within 50 seat-swapped opening pairs",
        xlabel="Budget (ms)",
        ylabel="Pairs",
    )
    ax.legend(title="Two game winners", fontsize="small")
    fig.tight_layout()
    fig.savefig(out / "paired_outcomes.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    validate_file(args.input)
    with args.input.open(encoding="utf-8") as file:
        games = [
            record for line in file if (record := json.loads(line))["type"] == "game"
        ]
    summaries = analyze(games)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2)
        file.write("\n")
    plot(games, summaries, args.output_dir)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
