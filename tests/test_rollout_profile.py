"""Sanity checks for controlled rollout measurements."""

from connect4_ai.board import Board
from connect4_ai.rollout_profile import profile


def test_profile_reports_both_policies_and_phase_counts() -> None:
    result = profile([Board()], repetitions=2)
    assert result["win_scans"] == result["block_scans"] == 2
    for name in ("random", "tactical"):
        policy = result["policies"][name]
        assert policy["rollouts"] == 2
        assert policy["mean_rollout_plies"] > 0
        assert policy["mean_ms_per_rollout_ply"] > 0
        assert policy["mcts_non_rollout_ms"] >= 0
