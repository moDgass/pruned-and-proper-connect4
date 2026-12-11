"""Generate presentation charts from independently validated raw datasets."""

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from connect4_ai.analysis import analyze, paired_interval
from connect4_ai.rollout_experiment import validate as validate_rollouts
from connect4_ai.tournament import validate_file


def load(
    baseline: Path, comparison: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    validate_file(baseline)
    with baseline.open(encoding="utf-8") as file:
        base = [json.loads(line) for line in file]
    with comparison.open(encoding="utf-8") as file:
        tactical = [json.loads(line) for line in file]
    validate_rollouts(tactical)
    return base[1:-1], tactical[1:-1]


def generate(
    base: list[dict[str, Any]], tactical: list[dict[str, Any]], out: Path
) -> None:
    import matplotlib.pyplot as plt

    budgets = [100, 500, 1000]
    summaries = analyze(base)
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = [0, 0, 0]
    for label, key in (
        ("Alpha-beta win", "minimax"),
        ("MCTS win", "mcts"),
        ("Draw", "draw"),
    ):
        values = [s["wins"].get(key, 0) for s in summaries]
        ax.bar([str(b) for b in budgets], values, bottom=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    ax.set(
        title="Baseline outcomes (100 games per budget)",
        xlabel="Budget (ms)",
        ylabel="Games",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "baseline_outcomes.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    means = [s["minimax_score"] for s in summaries]
    bounds = [s["paired_bootstrap_95"] for s in summaries]
    ax.errorbar(
        budgets,
        means,
        yerr=[
            [v - ci[0] for v, ci in zip(means, bounds, strict=True)],
            [ci[1] - v for v, ci in zip(means, bounds, strict=True)],
        ],
        fmt="o-",
        capsize=5,
        label="95% paired bootstrap interval",
    )
    ax.axhline(0.5, color="grey", linestyle="--", label="Equal score")
    ax.set(
        title="Alpha-beta score (50 opening pairs per budget)",
        xlabel="Budget (ms)",
        ylabel="Mean score (win 1, draw 0.5)",
        ylim=(0, 1),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "baseline_score.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    cats = [
        ("Two alpha-beta wins", ("minimax/minimax",)),
        ("Split wins", ("mcts/minimax",)),
        ("Two MCTS wins", ("mcts/mcts",)),
        ("At least one draw", ("draw/minimax", "draw/mcts", "draw/draw")),
    ]
    bottom = [0, 0, 0]
    for label, keys in cats:
        values = [
            sum(s["paired_categories"].get(k, 0) for k in keys) for s in summaries
        ]
        ax.bar([str(b) for b in budgets], values, bottom=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    ax.set(
        title="Baseline paired outcomes (50 pairs per budget)",
        xlabel="Budget (ms)",
        ylabel="Opening pairs",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "paired_outcomes.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, label in (("minimax", "Alpha-beta"), ("mcts", "MCTS")):
        data = [s["agents"][name]["overrun_p99_ms"] for s in summaries]
        ax.plot(budgets, data, "o-", label=label)
    ax.set(
        title="Baseline move-time excess: 99th percentile",
        xlabel="Budget (ms)",
        ylabel="Excess over nominal budget (ms)",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "timing_overruns.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, label in (("random", "Random rollout"), ("tactical", "Tactical rollout")):
        values = [
            statistics.median(
                m["search"]["simulations"]
                for g in tactical
                if g["budget_ms"] == b
                for m in g["moves"]
                if m["agent"] == name
            )
            for b in budgets
        ]
        ax.plot(budgets, values, "o-", label=label)
    n = len([g for g in tactical if g["budget_ms"] == 100])
    ax.set(
        title=f"Rollout comparison ({n} games per budget)",
        xlabel="Budget (ms)",
        ylabel="Median completed simulations per move",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "rollout_throughput.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    means, intervals = [], []
    for budget in budgets:
        group = [g for g in tactical if g["budget_ms"] == budget]
        scores = [
            statistics.fmean(
                1
                if g["winner_agent"] == "tactical"
                else 0.5
                if g["winner_agent"] is None
                else 0
                for g in group
                if g["pair"] == pair
            )
            for pair in sorted({g["pair"] for g in group})
        ]
        means.append(statistics.fmean(scores))
        intervals.append(paired_interval(scores))
    ax.errorbar(
        budgets,
        means,
        yerr=[
            [m - ci[0] for m, ci in zip(means, intervals, strict=True)],
            [ci[1] - m for m, ci in zip(means, intervals, strict=True)],
        ],
        fmt="o-",
        capsize=5,
        label="95% paired bootstrap interval",
    )
    ax.axhline(0.5, color="grey", linestyle="--", label="Equal score")
    ax.set(
        title=f"Tactical score ({n // 2} opening pairs per budget)",
        xlabel="Budget (ms)",
        ylabel="Mean score (win 1, draw 0.5)",
        ylim=(0, 1),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out / "rollout_score.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    base, tactical = load(args.baseline, args.comparison)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    generate(base, tactical, args.output_dir)


if __name__ == "__main__":
    main()
