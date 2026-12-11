"""Crash-safe per-game checkpoints for the paired rollout comparison."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from connect4_ai.rollout_experiment import play, validate
from connect4_ai.tournament import validate_file


@contextlib.contextmanager
def locked(directory: Path) -> Iterator[None]:
    """Keep an OS-held lock; abrupt termination releases it automatically."""
    with (directory / "writer.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def atomic_write(path: Path, record: dict[str, Any]) -> None:
    """Persist a single record then atomically publish it under the writer lock."""
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(record, file, allow_nan=False, separators=(",", ":"))
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_records(directory: Path) -> list[dict[str, Any]]:
    with (directory / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    games = []
    for path in sorted((directory / "games").glob("*.json")):
        with path.open(encoding="utf-8") as file:
            game = json.load(file)
        expected = f"{game['budget_ms']}_{game['pair']:03d}_{int(game['swap'])}.json"
        if path.name != expected:
            raise ValueError(f"game filename does not match contents: {path}")
        games.append(game)
    records = [manifest, *games]
    validate(records, require_complete=False)
    return records


def start(baseline: Path, directory: Path, pairs: int, seed: int) -> None:
    """Create an immutable manifest and copy the actual source used for the run."""
    validate_file(baseline)
    with baseline.open(encoding="utf-8") as file:
        baseline_manifest = json.loads(file.readline())
    if not 1 <= pairs <= len(baseline_manifest["openings"]):
        raise ValueError("invalid number of pairs")
    root = Path(__file__).resolve().parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--short"], text=True
    ).splitlines()
    directory.mkdir()
    (directory / "games").mkdir()
    snapshot = directory / "source"
    shutil.copytree(
        root / "src",
        snapshot / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(root / "pyproject.toml", snapshot / "pyproject.toml")
    source_hashes = {
        str(path.relative_to(snapshot)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(snapshot.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "type": "manifest",
        "schema": 1,
        "seed": seed,
        "budgets_ms": [100, 500, 1000],
        "openings": baseline_manifest["openings"][:pairs],
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "git_revision": revision,
        "git_status": status,
        "source_sha256": source_hashes,
        "description": "MCTS random versus tactical; independent seeds, swapped seats",
    }
    atomic_write(directory / "manifest.json", manifest)


def resume(directory: Path, max_games: int | None = None) -> int:
    """Validate existing games, reject source drift, then run only missing keys."""
    with locked(directory):
        records = read_records(directory)
        manifest = records[0]
        root = Path(__file__).resolve().parents[2]
        for relative, expected in manifest["source_sha256"].items():
            snapshot = directory / "source" / relative
            current = root / relative
            if (
                hashlib.sha256(snapshot.read_bytes()).hexdigest() != expected
                or hashlib.sha256(current.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"source differs from run snapshot: {relative}")
        if (
            sys.version != manifest["python"]
            or platform.platform() != manifest["platform"]
        ):
            raise ValueError("Python version or platform differs from manifest")
        seen = {(g["budget_ms"], g["pair"], g["swap"]) for g in records[1:]}
        count = 0
        for pair, opening in enumerate(manifest["openings"]):
            for budget in manifest["budgets_ms"]:
                for swap in (False, True):
                    if (budget, pair, swap) in seen:
                        continue
                    if max_games is not None and count >= max_games:
                        return count
                    game = play(budget, pair, swap, opening, manifest["seed"])
                    validate([manifest, game], require_complete=False)
                    name = f"{budget}_{pair:03d}_{int(swap)}.json"
                    atomic_write(directory / "games" / name, game)
                    seen.add((budget, pair, swap))
                    count += 1
                    print(
                        f"completed budget={budget} pair={pair} swap={swap}", flush=True
                    )
        return count


def export(directory: Path, output: Path) -> int:
    """Export a balanced contiguous subset for legacy validation and replay."""
    with locked(directory):
        records = read_records(directory)
        manifest = records[0].copy()
        games = records[1:]
        keys = {(g["budget_ms"], g["pair"], g["swap"]) for g in games}
        pairs = 0
        while pairs < len(manifest["openings"]) and all(
            (budget, pairs, swap) in keys
            for budget in manifest["budgets_ms"]
            for swap in (False, True)
        ):
            pairs += 1
        if not pairs:
            raise ValueError("no complete opening pairs across all budgets")
        manifest["openings"] = manifest["openings"][:pairs]
        selected = [game for game in games if game["pair"] < pairs]
        result = [manifest, *selected, {"type": "complete", "games": len(selected)}]
        validate(result)
        with output.open("x", encoding="utf-8", newline="\n") as file:
            for record in result:
                file.write(
                    json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
                )
        return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("start")
    create.add_argument("--baseline", type=Path, required=True)
    create.add_argument("--directory", type=Path, required=True)
    create.add_argument("--pairs", type=int, default=50)
    create.add_argument("--seed", type=int, default=2028)
    runner = sub.add_parser("resume")
    runner.add_argument("directory", type=Path)
    runner.add_argument("--max-games", type=int)
    checker = sub.add_parser("validate")
    checker.add_argument("directory", type=Path)
    out = sub.add_parser("export")
    out.add_argument("directory", type=Path)
    out.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        start(args.baseline, args.directory, args.pairs, args.seed)
    elif args.command == "resume":
        if args.max_games is not None and args.max_games < 0:
            parser.error("--max-games must be nonnegative")
        print(f"Added {resume(args.directory, args.max_games)} games")
    elif args.command == "validate":
        with locked(args.directory):
            records = read_records(args.directory)
        total = len(records[0]["openings"]) * len(records[0]["budgets_ms"]) * 2
        print(f"Validated {len(records) - 1} of {total} games")
    else:
        print(f"Exported {export(args.directory, args.output)} validated games")


if __name__ == "__main__":
    main()
