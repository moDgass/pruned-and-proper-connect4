"""Two-player terminal interface."""

import argparse
import json
import random
from pathlib import Path

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.minimax import MinimaxAgent
from connect4_ai.board import Board
from connect4_ai.game import Player
from connect4_ai.rollout_experiment import validate as validate_rollout_experiment
from connect4_ai.tournament import validate_file


def replay(path: Path, budget: int, pair: int, swap: bool) -> None:
    """Replay one validated baseline or rollout-comparison game."""
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    if not records:
        raise ValueError("empty experiment file")
    if "config" in records[0]:
        validate_file(path)
    else:
        validate_rollout_experiment(records)
    games = [
        record
        for record in records
        if record.get("type") == "game"
        and record["budget_ms"] == budget
        and record["pair"] == pair
        and record["swap"] is swap
    ]
    if len(games) != 1:
        raise ValueError("no matching game")
    game = games[0]
    state = Board()
    for move in game["opening"]:
        state = state.apply_move(move)
    print(f"Opening: {game['opening']} (zero-based columns)")
    print(state.render())
    for move in game["moves"]:
        print(f"{move['player']} ({move['agent']}) plays column {move['column'] + 1}")
        state = state.apply_move(move["column"])
        print(state.render())
    print(f"Winner: {game['winner_agent'] or 'draw'}")


def _input(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return "q"


def main(argv: list[str] | None = None) -> None:
    """Play a human game; q or EOF exits cleanly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opponent", choices=("human", "mcts", "minimax"), default="human"
    )
    parser.add_argument("--human", choices=("first", "second"), default="first")
    parser.add_argument("--first", choices=("human", "mcts", "minimax"))
    parser.add_argument("--second", choices=("human", "mcts", "minimax"))
    parser.add_argument("--budget-ms", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--restart", action="store_true", help="offer a restart after a game"
    )
    parser.add_argument(
        "--replay", type=Path, help="replay a validated experiment JSONL file"
    )
    parser.add_argument("--replay-budget", type=int, default=100)
    parser.add_argument("--pair", type=int, default=0)
    parser.add_argument("--swap", action="store_true")
    args = parser.parse_args(argv)
    if args.budget_ms < 0:
        parser.error("--budget-ms must be nonnegative")
    if args.replay:
        replay(args.replay, args.replay_budget, args.pair, args.swap)
        return
    rng = random.Random(args.seed)
    agents = {"mcts": MCTSAgent(), "minimax": MinimaxAgent()}
    seats = {"first": "human", "second": "human"}
    if args.opponent != "human":
        seats["second" if args.human == "first" else "first"] = args.opponent
    if args.first:
        seats["first"] = args.first
    if args.second:
        seats["second"] = args.second
    if args.budget_ms == 0 and "minimax" in seats.values():
        parser.error("--budget-ms must be positive for minimax")
    print("Connect Four: X plays first. Choose columns 1-7, or q to quit.")
    while True:
        state = Board()
        while not state.is_terminal:
            print(state.render())
            symbol = "X" if state.current_player is Player.FIRST else "O"
            name = seats[state.current_player.value]
            if name != "human":
                agent = agents[name]
                move = agent.choose_move(state, time_limit_ms=args.budget_ms, rng=rng)
                print(f"{symbol} ({name.upper()}) plays column {move + 1}.")
                if agent.last_search is not None:
                    print(f"Search: {agent.last_search}")
                state = state.apply_move(move)
                continue
            text = _input(f"{symbol} to move: ")
            if text.lower() in {"q", "quit"}:
                print("Game ended.")
                return
            try:
                column = int(text) - 1
            except ValueError:
                print("Enter a column number from 1 to 7, or q to quit.")
                continue
            try:
                state = state.apply_move(column)
            except ValueError as exc:
                print(f"Invalid move: {exc}")
        print(state.render())
        if state.winner is None:
            print("Draw.")
        else:
            print(f"{'X' if state.winner is Player.FIRST else 'O'} wins!")
        if not args.restart or _input("Play again? [y/N]: ").lower() != "y":
            return


if __name__ == "__main__":
    main()
