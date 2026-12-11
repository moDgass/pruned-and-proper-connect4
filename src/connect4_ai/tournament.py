"""Paired alpha-beta versus MCTS tournament and replay validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from connect4_ai.agents.mcts import MCTSAgent
from connect4_ai.agents.minimax import MinimaxAgent
from connect4_ai.board import Board
from connect4_ai.config import MOVE_BUDGETS_MS, PAIRED_STARTING_POSITIONS


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """Tournament settings; opening positions are shared across budgets."""

    seed: int = 2026
    budgets_ms: tuple[int, ...] = MOVE_BUDGETS_MS
    pairs: int = PAIRED_STARTING_POSITIONS
    max_opening_moves: int = 8

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if type(self.pairs) is not int or not 1 <= self.pairs <= 10000:
            raise ValueError("pairs must be an integer from 1 to 10000")
        if (
            type(self.max_opening_moves) is not int
            or not 4 <= self.max_opening_moves <= 12
        ):
            raise ValueError("max_opening_moves must be an integer from 4 to 12")
        if not self.budgets_ms or any(
            type(b) is not int or b <= 0 for b in self.budgets_ms
        ):
            raise ValueError("budgets must be positive integers")
        if len(set(self.budgets_ms)) != len(self.budgets_ms):
            raise ValueError("budgets must be distinct")


def _seed(base: int, *parts: object) -> int:
    text = ":".join(str(part) for part in (base, *parts))
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")


def generate_openings(config: TournamentConfig) -> list[list[int]]:
    """Generate distinct legal nonterminal boards: empty, then random 4-N plies."""
    rng = random.Random(_seed(config.seed, "openings"))
    openings: list[list[int]] = [[]]
    seen = {Board().grid}
    attempts = 0
    while len(openings) < config.pairs:
        attempts += 1
        if attempts > config.pairs * 1000:
            raise RuntimeError(
                "could not generate enough distinct nonterminal openings"
            )
        board = Board()
        moves: list[int] = []
        for _ in range(rng.randint(4, config.max_opening_moves)):
            move = rng.choice(board.legal_moves())
            board = board.apply_move(move)
            moves.append(move)
            if board.is_terminal:
                break
        if not board.is_terminal and board.grid not in seen:
            seen.add(board.grid)
            openings.append(moves)
    return openings


def _board_from_moves(moves: list[int]) -> Board:
    board = Board()
    for move in moves:
        board = board.apply_move(move)
    return board


def play_game(
    config: TournamentConfig, budget: int, pair: int, opening: list[int], swap: bool
) -> dict[str, Any]:
    """Play one game from the opening; reject bad moves and preserve diagnostics."""
    board = _board_from_moves(opening)
    if board.is_terminal:
        raise ValueError("opening must be nonterminal")
    agents = {"minimax": MinimaxAgent(), "mcts": MCTSAgent()}
    seats = {
        "first": "mcts" if swap else "minimax",
        "second": "minimax" if swap else "mcts",
    }
    seeds = {
        name: _seed(config.seed, "game", budget, pair, int(swap), name)
        for name in agents
    }
    rngs = {name: random.Random(value) for name, value in seeds.items()}
    moves: list[dict[str, Any]] = []
    while not board.is_terminal:
        player = board.current_player
        name = seats[player.value]
        agent = agents[name]
        start = time.monotonic()
        move = agent.choose_move(board, time_limit_ms=budget, rng=rngs[name])
        elapsed_ms = (time.monotonic() - start) * 1000
        if type(move) is not int or move not in board.legal_moves():
            raise ValueError(f"{name} returned illegal move {move!r} in pair {pair}")
        if agent.last_search is None:
            raise RuntimeError(f"{name} did not provide search diagnostics")
        moves.append(
            {
                "player": player.value,
                "agent": name,
                "column": move,
                "elapsed_ms": elapsed_ms,
                "search": asdict(agent.last_search),
            }
        )
        board = board.apply_move(move)
    winner = board.winner.value if board.winner is not None else None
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


def validate_games(
    games: list[dict[str, Any]], config: TournamentConfig, openings: list[list[int]]
) -> None:
    """Reject incomplete, illegal or inconsistent tournament records."""
    if len(openings) != config.pairs or openings != generate_openings(config):
        raise ValueError("openings do not match the tournament configuration")
    expected = {
        (budget, pair, swap)
        for budget in config.budgets_ms
        for pair in range(config.pairs)
        for swap in (False, True)
    }
    seen: set[tuple[int, int, bool]] = set()
    for game in games:
        if type(game.get("swap")) is not bool:
            raise ValueError("invalid swap flag")
        key = (game["budget_ms"], game["pair"], game["swap"])
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate game: {key}")
        seen.add(key)
        budget, pair, swap = key
        if game["opening"] != openings[pair]:
            raise ValueError("opening differs from paired position")
        expected_seats = {
            "first": "mcts" if swap else "minimax",
            "second": "minimax" if swap else "mcts",
        }
        if game["seats"] != expected_seats:
            raise ValueError("incorrect agent seats")
        expected_seeds = {
            name: _seed(config.seed, "game", budget, pair, int(swap), name)
            for name in ("minimax", "mcts")
        }
        if game["agent_seeds"] != expected_seeds:
            raise ValueError("incorrect agent seeds")
        board = _board_from_moves(game["opening"])
        for move in game["moves"]:
            if move["player"] != board.current_player.value:
                raise ValueError("incorrect player in move record")
            if move["agent"] != expected_seats[board.current_player.value]:
                raise ValueError("incorrect agent in move record")
            if not isinstance(move["elapsed_ms"], (int, float)) or not 0 <= move[
                "elapsed_ms"
            ] < float("inf"):
                raise ValueError("invalid move time")
            if not isinstance(move["search"], dict):
                raise ValueError("missing search diagnostics")
            board = board.apply_move(move["column"])
        if not board.is_terminal:
            raise ValueError("incomplete game")
        winner = board.winner.value if board.winner is not None else None
        if game["winner"] != winner or game["winner_agent"] != (
            expected_seats[winner] if winner else None
        ):
            raise ValueError("recorded winner does not match replay")
    if seen != expected:
        raise ValueError(f"missing {len(expected - seen)} tournament games")


def summarize(
    games: list[dict[str, Any]], config: TournamentConfig
) -> list[dict[str, Any]]:
    """Summarize outcomes and per-agent move time/search effort for each budget."""
    result = []
    for budget in config.budgets_ms:
        group = [game for game in games if game["budget_ms"] == budget]
        summary: dict[str, Any] = {
            "budget_ms": budget,
            "games": len(group),
            "minimax_wins": sum(g["winner_agent"] == "minimax" for g in group),
            "mcts_wins": sum(g["winner_agent"] == "mcts" for g in group),
            "draws": sum(g["winner_agent"] is None for g in group),
        }
        for agent, metric in (("minimax", "completed_depth"), ("mcts", "simulations")):
            moves = [m for g in group for m in g["moves"] if m["agent"] == agent]
            summary[agent] = {
                "moves": len(moves),
                "median_move_ms": statistics.median(m["elapsed_ms"] for m in moves)
                if moves
                else None,
                f"median_{metric}": statistics.median(
                    m["search"][metric] for m in moves
                )
                if moves
                else None,
            }
        result.append(summary)
    return result


def run_tournament(config: TournamentConfig, output: Path) -> list[dict[str, Any]]:
    """Write JSON Lines incrementally; incomplete runs have no completion record."""
    openings = generate_openings(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    games: list[dict[str, Any]] = []
    package = Path(__file__).parent
    sources = {
        str(path.relative_to(package)).replace("\\", "/"): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    with output.open("x", encoding="utf-8") as file:

        def write(record: dict[str, Any]) -> None:
            file.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
            )
            file.flush()

        write(
            {
                "type": "manifest",
                "schema": 1,
                "config": asdict(config),
                "openings": openings,
                "python": sys.version,
                "platform": platform.platform(),
                "agents": {"minimax": "default", "mcts": "default"},
                "source_sha256": sources,
            }
        )
        for budget in config.budgets_ms:
            for pair, opening in enumerate(openings):
                for swap in (False, True):
                    game = play_game(config, budget, pair, opening, swap)
                    games.append(game)
                    write(game)
        validate_games(games, config, openings)
        summary = summarize(games, config)
        write({"type": "complete", "games": len(games), "summary": summary})
    return summary


def validate_file(path: Path) -> list[dict[str, Any]]:
    """Replay and validate a finished JSONL tournament and its recorded summary."""
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    if (
        len(records) < 3
        or records[0].get("type") != "manifest"
        or records[-1].get("type") != "complete"
    ):
        raise ValueError("missing manifest or completion record")
    manifest = records[0]
    if manifest.get("schema") != 1:
        raise ValueError("unsupported schema")
    raw_config = manifest["config"]
    config = TournamentConfig(
        seed=raw_config["seed"],
        budgets_ms=tuple(raw_config["budgets_ms"]),
        pairs=raw_config["pairs"],
        max_opening_moves=raw_config["max_opening_moves"],
    )
    games = records[1:-1]
    if any(game.get("type") != "game" for game in games):
        raise ValueError("unexpected record type")
    validate_games(games, config, manifest["openings"])
    summary = summarize(games, config)
    if records[-1]["games"] != len(games) or records[-1]["summary"] != summary:
        raise ValueError("completion summary does not match records")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run the paired tournament")
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--pairs", type=int, default=PAIRED_STARTING_POSITIONS)
    run.add_argument("--budgets", type=int, nargs="+", default=list(MOVE_BUDGETS_MS))
    run.add_argument("--output", type=Path, required=True)
    validate = subparsers.add_parser(
        "validate", help="replay and validate a completed run"
    )
    validate.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        config = TournamentConfig(
            seed=args.seed, budgets_ms=tuple(args.budgets), pairs=args.pairs
        )
        result = run_tournament(config, args.output)
    else:
        result = validate_file(args.path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
