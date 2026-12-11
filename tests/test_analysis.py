"""Checks for paired summaries and reproducible uncertainty."""

import pytest

from connect4_ai.analysis import analyze, paired_interval, percentile


def test_percentiles_and_bootstrap_are_deterministic() -> None:
    assert percentile([0, 1, 2], 0.25) == 0.5
    assert paired_interval([0.5] * 5) == (0.5, 0.5)
    assert paired_interval([0, 1]) == paired_interval([0, 1])


def test_summary_uses_paired_scores() -> None:
    moves = [
        {"agent": "minimax", "elapsed_ms": 105, "search": {"completed_depth": 4}},
        {"agent": "mcts", "elapsed_ms": 90, "search": {"simulations": 200}},
    ]
    games = [
        {"budget_ms": 100, "pair": 0, "winner_agent": "minimax", "moves": moves},
        {"budget_ms": 100, "pair": 0, "winner_agent": "mcts", "moves": moves},
    ]
    summary = analyze(games)[0]
    assert summary["minimax_score"] == 0.5
    assert summary["paired_bootstrap_95"] == (0.5, 0.5)
    assert summary["paired_categories"] == {"mcts/minimax": 1}
    assert summary["agents"]["minimax"]["over_budget"] == 2
    with pytest.raises(ValueError):
        analyze(games[:1])
