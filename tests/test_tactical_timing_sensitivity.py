"""Checks for the pair-preserving timing sensitivity calculations."""

import pytest
from tools import tactical_timing_sensitivity as sensitivity
from tools.tactical_timing_sensitivity import summarize


def game(pair, swap, winner, random_time, tactical_time):
    return {
        "pair": pair,
        "swap": swap,
        "winner_agent": winner,
        "moves": [
            {"agent": "random", "elapsed_ms": random_time},
            {"agent": "tactical", "elapsed_ms": tactical_time},
        ],
    }


def test_paired_score_and_timing_summary():
    games = [
        game(0, False, "tactical", 1100, 1000),
        game(0, True, "random", 1200, 2000),
        game(1, False, None, 1000, 1000),
        game(1, True, "tactical", 1000, 1000),
    ]
    result = summarize(games, 1000)
    assert (result["games"], result["pairs"]) == (4, 2)
    assert (result["tactical_wins"], result["tactical_losses"], result["draws"]) == (
        2,
        1,
        1,
    )
    assert result["tactical_score"] == 0.625
    assert result["timing"]["random"]["total_excess_ms"] == 300
    assert result["timing"]["tactical"]["excess_over_1000_ms"] == 0
    assert result["paired_bootstrap_95"] == (0.5, 0.75)


def test_missing_or_duplicate_seat_rejected():
    with pytest.raises(ValueError, match="both seat assignments"):
        summarize([game(0, False, "tactical", 1000, 1000)], 1000)
    with pytest.raises(ValueError, match="both seat assignments"):
        summarize(
            [
                game(0, False, "tactical", 1000, 1000),
                game(0, False, "random", 1000, 1000),
            ],
            1000,
        )


def test_extreme_move_excludes_only_its_budget_and_both_seats(monkeypatch):
    monkeypatch.setattr(sensitivity, "validate", lambda records: None)
    games = []
    for budget in (100, 1000):
        for pair in (0, 1):
            for swap in (False, True):
                item = game(pair, swap, "random", budget, budget)
                item.update(budget_ms=budget, opening=[])
                for move in item["moves"]:
                    move.update(
                        column=0,
                        search={"elapsed_ms": budget, "simulations": 1},
                        tactical_ms=0,
                    )
                games.append(item)
    games[-1]["moves"][1]["elapsed_ms"] = 2000
    games[-2]["moves"][0]["elapsed_ms"] = 2001
    report = sensitivity.analyze(
        [{"budgets_ms": [100, 1000]}, *games, {"type": "complete"}]
    )
    assert len(report["extreme_moves"]) == 1
    assert report["extreme_moves"][0]["swap"] is False
    assert {
        (item["budget_ms"], item["pair"], item["swap"])
        for item in report["excluded_games"]
    } == {(1000, 1, False), (1000, 1, True)}
    assert report["results"][0]["excluding_affected_pairs"]["games"] == 4
    assert report["results"][1]["excluding_affected_pairs"]["games"] == 2
