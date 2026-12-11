"""Tkinter Connect Four desktop interface. Run with python -m connect4_ai.gui."""

from __future__ import annotations

import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from connect4_ai.agents.mcts import MCTSStats
from connect4_ai.agents.minimax import SearchStats
from connect4_ai.board import Board
from connect4_ai.config import BOARD_COLUMNS, BOARD_ROWS
from connect4_ai.game import Player
from connect4_ai.gui_controller import (
    COLORS,
    MODES,
    GameController,
    SearchWorker,
    column_at,
    load_replays,
    winning_cells,
)

NAVY = "#10243c"
PANEL = "#182f49"
BOARD_BLUE = "#2366a2"
HOLE = "#0e2842"
TEAL = "#35b9c9"
WHITE = "#f4f8fc"
MUTED = "#b9cad9"


class ConnectFourApp:
    """Own Tk widgets and coordinate main-thread drawing and game transitions."""

    def __init__(self, root: tk.Tk, replay_path: Path | None = None) -> None:
        self.root = root
        root.title("Pruned & Proper | Connect Four")
        root.configure(bg=NAVY)
        root.geometry("1250x820")
        root.minsize(900, 700)
        self.controller = GameController()
        self.worker = SearchWorker()
        self.mode = tk.StringVar(value=MODES[0])
        self.human = tk.StringVar(value="Red")
        self.budget = tk.StringVar(value="500")
        self.rollout = tk.StringVar(value="random")
        self.speed = tk.IntVar(value=500)
        self.replay_name = tk.StringVar(value="baseline_defense")
        self.presentation = tk.BooleanVar(value=False)
        self.status = tk.StringVar()
        self.players = tk.StringVar()
        self.stats = tk.StringVar(value="Search statistics appear after an AI move.")
        self.hover: int | None = None
        self.animating = False
        self.animation_id: str | None = None
        self.pending: tuple[Board, SearchStats | MCTSStats | None, str] | None = None
        self.next_action_ms = 0
        self.replay_playing = False
        self.closed = False
        self.replays = {}
        self.replay_error: str | None = None
        path = replay_path or (
            Path(__file__).resolve().parents[2]
            / "presentation"
            / "replays"
            / "selected_games.json"
        )
        try:
            self.replays = load_replays(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.replay_error = str(exc)

        self._build()
        self.new_game()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(40, self._tick)

    def _build(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "TCombobox",
            fieldbackground="#f5f8fc",
            background="#dce8f2",
            foreground="#10243c",
            padding=4,
        )
        header = tk.Frame(self.root, bg=NAVY)
        header.pack(fill="x", padx=24, pady=(16, 5))
        tk.Label(
            header,
            text="PRUNED & PROPER",
            bg=NAVY,
            fg=TEAL,
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            textvariable=self.players,
            bg=NAVY,
            fg=WHITE,
            font=("Segoe UI", 14, "bold"),
        ).pack(side="right")
        body = tk.Frame(self.root, bg=NAVY)
        body.pack(fill="both", expand=True, padx=20, pady=8)
        self.sidebar = tk.Frame(body, bg=PANEL, width=330)
        self.sidebar.pack(side="right", fill="y", padx=(14, 0))
        self.sidebar.pack_propagate(False)
        self.canvas = tk.Canvas(body, bg=NAVY, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<Motion>", self._motion)
        self.canvas.bind("<Leave>", self._leave)
        self.canvas.bind("<Button-1>", self._click)
        footer = tk.Frame(self.root, bg=NAVY)
        footer.pack(fill="x", padx=24, pady=(0, 15))
        tk.Label(
            footer,
            textvariable=self.status,
            bg=NAVY,
            fg=WHITE,
            font=("Segoe UI", 15, "bold"),
            anchor="w",
        ).pack(side="left", fill="x", expand=True)
        self._button(footer, "Presentation", self.toggle_presentation).pack(
            side="right"
        )

        tk.Label(
            self.sidebar,
            text="GAME CONTROLS",
            bg=PANEL,
            fg=TEAL,
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w", padx=16, pady=(15, 8))
        self.settings = tk.Frame(self.sidebar, bg=PANEL)
        self.settings.pack(fill="x", padx=16)
        self.settings.columnconfigure(1, weight=1)
        self.choice_row = 0
        self._choice("Mode", self.mode, MODES)
        self._choice("Human color", self.human, ("Red", "Yellow"))
        self._choice("AI budget (ms)", self.budget, ("100", "500", "1000"))
        self._choice("MCTS rollout", self.rollout, ("random", "tactical"))
        self._choice("Saved example", self.replay_name, tuple(self.replays))
        tk.Label(
            self.settings,
            text="Delay (ms)",
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 10),
            anchor="w",
        ).grid(row=self.choice_row, column=0, sticky="w")
        tk.Scale(
            self.settings,
            variable=self.speed,
            from_=100,
            to=1500,
            resolution=100,
            orient="horizontal",
            bg=PANEL,
            fg=WHITE,
            troughcolor=BOARD_BLUE,
            highlightthickness=0,
        ).grid(row=self.choice_row, column=1, sticky="ew")
        self.actions = tk.Frame(self.sidebar, bg=PANEL)
        self.actions.pack(fill="x", padx=16, pady=7)
        self.actions.columnconfigure((0, 1), weight=1)
        self._button(self.actions, "New game / apply settings", self.new_game).grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=2
        )
        for label, fn, row, col in [
            ("Pause / go", self.pause, 1, 0),
            ("Exit", self.close, 1, 1),
            ("Replay step", self.step_replay, 2, 0),
            ("Replay play", self.toggle_replay, 2, 1),
        ]:
            self._button(self.actions, label, fn).grid(
                row=row, column=col, sticky="ew", padx=2, pady=2
            )
        tk.Label(
            self.sidebar,
            text="LAST AI SEARCH",
            bg=PANEL,
            fg=TEAL,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(12, 4))
        self.stats_label = tk.Label(
            self.sidebar,
            textvariable=self.stats,
            bg=PANEL,
            fg=WHITE,
            justify="left",
            anchor="nw",
            wraplength=250,
            font=("Segoe UI", 11),
        )
        self.stats_label.pack(fill="x", padx=16)

    def _button(self, parent: tk.Widget, label: str, command) -> tk.Button:
        return tk.Button(
            parent,
            text=label,
            command=command,
            bg="#286392",
            fg=WHITE,
            activebackground=TEAL,
            activeforeground=NAVY,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
            padx=8,
            pady=5,
        )

    def _choice(
        self, label: str, variable: tk.StringVar, values: tuple[str, ...]
    ) -> None:
        tk.Label(
            self.settings,
            text=label,
            bg=PANEL,
            fg=MUTED,
            font=("Segoe UI", 10),
            anchor="w",
        ).grid(row=self.choice_row, column=0, sticky="w", pady=3)
        ttk.Combobox(
            self.settings, textvariable=variable, values=values, state="readonly"
        ).grid(row=self.choice_row, column=1, sticky="ew", pady=3)
        self.choice_row += 1

    def new_game(self) -> None:
        replay = None
        if self.mode.get() == "Saved replay":
            replay = self.replays.get(self.replay_name.get())
            if replay is None:
                messagebox.showerror(
                    "Replay unavailable",
                    self.replay_error or "Select a saved replay.",
                    parent=self.root,
                )
                return
        self.worker.cancel()
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
            self.animation_id = None
        self.animating = False
        self.pending = None
        self.replay_playing = False
        self.next_action_ms = 0
        self.controller.reset(
            self.mode.get(),
            Player.FIRST if self.human.get() == "Red" else Player.SECOND,
            self.rollout.get(),
            replay,
        )
        self.stats.set("Search statistics appear after an AI move.")
        self._refresh()

    def toggle_presentation(self) -> None:
        self.presentation.set(not self.presentation.get())
        if self.presentation.get():
            self.settings.pack_forget()
            self.sidebar.configure(width=270)
            self.stats_label.configure(wraplength=230)
        else:
            self.settings.pack(fill="x", padx=16, before=self.actions)
            self.sidebar.configure(width=330)
            self.stats_label.configure(wraplength=290)
        self.draw()

    def pause(self) -> None:
        if "human" in self.controller.seats.values() or self.controller.replay:
            self.status.set("Pause is available for AI vs AI games.")
            return
        self.controller.paused = not self.controller.paused
        self._refresh()

    def toggle_replay(self) -> None:
        if not self.controller.replay:
            self.status.set("Select Saved replay and start a new game first.")
            return
        self.replay_playing = not self.replay_playing
        self._refresh()

    def step_replay(self) -> None:
        if self.animating or not self.controller.replay:
            return
        try:
            new_board = self.controller.replay_step()
        except ValueError as exc:
            self.replay_playing = False
            self.status.set(str(exc))
            return
        self._animate(new_board)

    def geometry(self) -> tuple[float, float, float]:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        cell = max(1.0, min((width - 30) / 7, (height - 85) / 7))
        return (width - 7 * cell) / 2, (height - 6 * cell + cell) / 2, cell

    def draw(self, falling: tuple[int, float, Player] | None = None) -> None:
        canvas = self.canvas
        canvas.delete("all")
        left, top, cell = self.geometry()
        canvas.create_rectangle(
            left, top, left + 7 * cell, top + 6 * cell, fill=BOARD_BLUE, outline=""
        )
        board = self.controller.board
        winners = winning_cells(board)
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLUMNS):
                x, y = left + col * cell, top + row * cell
                player = board.grid[row][col]
                canvas.create_oval(
                    x + cell * 0.1,
                    y + cell * 0.1,
                    x + cell * 0.9,
                    y + cell * 0.9,
                    fill=COLORS[player] if player else HOLE,
                    outline=WHITE if (row, col) in winners else "",
                    width=max(2, cell * 0.06),
                )
        if falling:
            col, y, player = falling
            x = left + col * cell
            canvas.create_oval(
                x + cell * 0.1,
                y + cell * 0.1,
                x + cell * 0.9,
                y + cell * 0.9,
                fill=COLORS[player],
                outline="",
            )
        elif self.hover in board.legal_moves() and self._human_turn():
            col = self.hover
            x = left + col * cell
            canvas.create_rectangle(
                x, top, x + cell, top + 6 * cell, outline=TEAL, width=3
            )
            canvas.create_oval(
                x + cell * 0.19,
                top - cell * 0.78,
                x + cell * 0.81,
                top - cell * 0.16,
                fill=COLORS[board.current_player],
                outline="",
            )
        for col in range(BOARD_COLUMNS):
            canvas.create_text(
                left + (col + 0.5) * cell,
                top + 6 * cell + 18,
                text=str(col + 1),
                fill=MUTED,
                font=("Segoe UI", 11, "bold"),
            )

    def _human_turn(self) -> bool:
        c = self.controller
        return (
            not self.animating
            and not self.worker.busy
            and not c.board.is_terminal
            and not c.replay
            and not c.paused
            and c.error is None
            and c.seats[c.board.current_player] == "human"
        )

    def _motion(self, event: tk.Event) -> None:
        left, _, cell = self.geometry()
        self.hover = column_at(event.x, left, cell)
        if not self.animating:
            self.draw()

    def _leave(self, event: tk.Event) -> None:
        self.hover = None
        if not self.animating:
            self.draw()

    def _click(self, event: tk.Event) -> None:
        if not self._human_turn():
            return
        left, _, cell = self.geometry()
        col = column_at(event.x, left, cell)
        if col is None:
            return
        try:
            board = self.controller.human_move(col)
        except ValueError as exc:
            self.status.set(f"Invalid move: {exc}")
            return
        self._animate(board)

    def _animate(self, new_board: Board) -> None:
        previous = self.controller.board
        changed = [
            (r, c)
            for r in range(BOARD_ROWS)
            for c in range(BOARD_COLUMNS)
            if previous.grid[r][c] != new_board.grid[r][c]
        ]
        if len(changed) != 1:
            raise ValueError("Animation requires exactly one legal move")
        row, col = changed[0]
        player = previous.current_player
        self.animating = True
        generation = self.controller.generation

        def frame(step: int) -> None:
            if generation != self.controller.generation or self.closed:
                return
            _, top, cell = self.geometry()
            progress = min(step / 12, 1)
            y = top - cell + (row + 1) * cell * progress * progress
            self.draw((col, y, player))
            if step < 12:
                self.animation_id = self.root.after(16, frame, step + 1)
            else:
                self.animation_id = None
                self.animating = False
                self.controller.commit(new_board)
                self.next_action_ms = time.monotonic() * 1000 + self.speed.get()
                self._refresh()

        frame(0)

    def _refresh(self) -> None:
        c = self.controller
        names = {
            "human": "Human",
            "minimax": "Minimax",
            "mcts-random": "MCTS random",
            "mcts-tactical": "MCTS tactical",
            "replay": "Replay",
        }
        if c.replay:
            self.players.set(
                f"RED: {c.replay.seats['first']}     |     "
                f"YELLOW: {c.replay.seats['second']}"
            )
        else:
            self.players.set(
                f"RED: {names[c.seats[Player.FIRST]]}     |     "
                f"YELLOW: {names[c.seats[Player.SECOND]]}"
            )
        if c.error:
            status = f"Search error: {c.error} — start a new game."
        elif c.board.is_terminal:
            status = (
                f"{'Red' if c.board.winner is Player.FIRST else 'Yellow'} wins!"
                if c.board.winner
                else "Draw!"
            )
        elif c.paused:
            status = "Paused"
        elif self.worker.busy or self.pending:
            status = "AI thinking..."
        elif c.replay:
            status = (
                f"Replay {c.replay.name}: move {c.replay_index}/{len(c.replay.moves)}"
            )
        else:
            color = "Red" if c.board.current_player is Player.FIRST else "Yellow"
            status = f"{color} to move"
        self.status.set(status)
        if not self.animating:
            self.draw()

    def _show_stats(self, stats: SearchStats | MCTSStats | None, agent: str) -> None:
        if isinstance(stats, SearchStats):
            self.stats.set(
                f"Minimax\nDepth: {stats.completed_depth}\nNodes: {stats.nodes:,}\n"
                f"Cutoffs: {stats.cutoffs:,}\nTime: {stats.elapsed_ms:.1f} ms"
            )
        elif isinstance(stats, MCTSStats):
            self.stats.set(
                f"MCTS ({agent.removeprefix('mcts-')})\n"
                f"Simulations: {stats.simulations:,}\n"
                f"Time: {stats.elapsed_ms:.1f} ms"
            )
        else:
            self.stats.set(f"{agent}: no search statistics available.")

    def _tick(self) -> None:
        if self.closed:
            return
        if self.worker.thread is not None and not self.worker.busy:
            try:
                while True:
                    result = self.worker.results.get_nowait()
                    board = self.controller.accept_result(result)
                    if board is not None:
                        agent = self.controller.seats[
                            self.controller.board.current_player
                        ]
                        self.pending = (board, result.stats, agent)
            except queue.Empty:
                pass
            self.worker.thread = None
            self._refresh()
        now = time.monotonic() * 1000
        if not self.animating and not self.controller.paused:
            if self.pending:
                board, stats, agent = self.pending
                self.pending = None
                self._show_stats(stats, agent)
                self._animate(board)
            elif now >= self.next_action_ms and not self.worker.busy:
                if self.controller.replay and self.replay_playing:
                    if self.controller.board.is_terminal:
                        self.replay_playing = False
                    else:
                        self.step_replay()
                elif self.controller.next_agent:
                    self.worker.start(
                        self.controller.generation,
                        self.controller.board,
                        self.controller.next_agent,
                        int(self.budget.get()),
                    )
                    self._refresh()
        self.root.after(40, self._tick)

    def close(self) -> None:
        self.closed = True
        self.worker.cancel()
        if self.animation_id:
            self.root.after_cancel(self.animation_id)
        self.root.destroy()


def main() -> None:
    """Launch the desktop window."""
    root = tk.Tk()
    ConnectFourApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
