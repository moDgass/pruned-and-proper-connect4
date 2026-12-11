"""Replay a selected recorded game with the project's shared board engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from connect4_ai.board import Board


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "game_id",
        choices=("baseline_defense", "baseline_reversal", "tactical_anomaly"),
    )
    args = parser.parse_args()
    path = Path(__file__).parent / "replays" / "selected_games.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    game = next(item["game"] for item in records if item["id"] == args.game_id)
    board = Board()
    for column in game["opening"]:
        board = board.apply_move(column)
    if board.is_terminal:
        raise ValueError("Recorded opening is terminal")
    print(
        f"{args.game_id}: {game['budget_ms']} ms, "
        f"pair {game['pair']}, swap={game['swap']}"
    )
    print("Opening:")
    print(board.render())
    for index, move in enumerate(game["moves"], 1):
        if move["player"] != board.current_player.value:
            raise ValueError(f"Wrong player at move {index}")
        if move["agent"] != game["seats"][move["player"]]:
            raise ValueError(f"Wrong agent at move {index}")
        board = board.apply_move(move["column"])
        print(f"\nMove {index}: {move['agent']} -> column {move['column'] + 1}")
        print(board.render())
    winner = board.winner.value if board.winner else None
    if not board.is_terminal or winner != game["winner"]:
        raise ValueError("Recorded game result does not match replay")
    if (game["seats"][winner] if winner else None) != game["winner_agent"]:
        raise ValueError("Recorded winner agent does not match replay")
    print(f"\nWinner: {game['winner_agent'] or 'draw'} (replay validated)")


if __name__ == "__main__":
    main()
