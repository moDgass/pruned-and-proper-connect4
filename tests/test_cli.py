"""Terminal interaction tests."""

import builtins
import json

from connect4_ai.cli import main
from connect4_ai.rollout_experiment import play
from connect4_ai.tournament import TournamentConfig, run_tournament


def test_two_human_game_and_invalid_inputs(monkeypatch, capsys) -> None:
    answers = iter(["nonsense", "8", "1", "2", "1", "2", "1", "2", "1"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    main([])
    output = capsys.readouterr().out
    assert "Enter a column number" in output
    assert "Invalid move" in output
    assert "X wins!" in output
    assert "1 2 3 4 5 6 7" in output


def test_cli_quit_and_eof(monkeypatch, capsys) -> None:
    monkeypatch.setattr(builtins, "input", lambda prompt: "q")
    main([])
    assert "Game ended." in capsys.readouterr().out

    def eof(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr(builtins, "input", eof)
    main([])
    assert "Game ended." in capsys.readouterr().out


def test_cli_rejects_full_column(monkeypatch, capsys) -> None:
    answers = iter(["1"] * 7 + ["q"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    main([])
    assert "Invalid move: column is full" in capsys.readouterr().out


def test_cli_announces_a_draw(monkeypatch, capsys, draw_moves: tuple[int, ...]) -> None:
    answers = iter(str(move + 1) for move in draw_moves)
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    main([])
    assert "Draw." in capsys.readouterr().out


def test_cli_mcts_plays_and_quits(monkeypatch, capsys) -> None:
    monkeypatch.setattr(builtins, "input", lambda prompt: "q")
    main(["--opponent", "mcts", "--human", "second", "--budget-ms", "0"])
    output = capsys.readouterr().out
    assert "X (MCTS) plays column 4." in output
    assert "Game ended." in output


def test_minimax_and_restart(monkeypatch, capsys) -> None:
    monkeypatch.setattr(builtins, "input", lambda prompt: "q")
    main(["--opponent", "minimax", "--human", "second", "--budget-ms", "1"])
    assert "X (MINIMAX) plays column" in capsys.readouterr().out
    answers = iter(["1", "2", "1", "2", "1", "2", "1", "y", "q"])
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))
    main(["--restart"])
    output = capsys.readouterr().out
    assert "X wins!" in output and "Game ended." in output


def test_ai_versus_ai(capsys) -> None:
    main(["--first", "mcts", "--second", "minimax", "--budget-ms", "1"])
    output = capsys.readouterr().out
    assert "(MCTS)" in output and "(MINIMAX)" in output
    assert "wins!" in output or "Draw." in output


def test_replay_validated_game(tmp_path, capsys) -> None:
    path = tmp_path / "game.jsonl"
    run_tournament(TournamentConfig(budgets_ms=(1,), pairs=1), path)
    main(["--replay", str(path), "--replay-budget", "1", "--pair", "0"])
    output = capsys.readouterr().out
    assert "Opening: []" in output and "Winner:" in output


def test_replay_rollout_comparison(tmp_path, capsys) -> None:
    path = tmp_path / "comparison.jsonl"
    records = [
        {"type": "manifest", "openings": [[]], "budgets_ms": [0], "seed": 2027},
        play(0, 0, False, [], 2027),
        play(0, 0, True, [], 2027),
        {"type": "complete", "games": 2},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    main(["--replay", str(path), "--replay-budget", "0"])
    assert "Winner:" in capsys.readouterr().out
