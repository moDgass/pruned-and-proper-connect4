# Connect Four AI: Pruned & Proper

Team: Mohamed Gassama and Mohammed Zuhair

This Python project compares iterative-deepening minimax with alpha-beta pruning
against Monte Carlo Tree Search (MCTS) using UCT on a standard 6-row by 7-column
Connect Four board. Both agents share the same immutable game engine. The
separate GUI supports human play, agent matches, and validated saved replays.
Players take turns dropping a piece into a column; the first to connect four
horizontally, vertically, or diagonally wins. A full board without a winner
is a draw.

## Methods and findings

Minimax orders moves center-first, searches to successively deeper plies, and
returns the best move from its last completed iteration. Its heuristic scores
center control, open two- and three-piece windows, and playable three-in-a-row
threats. MCTS builds a new tree for each move, selects with UCT, expands one
legal move, simulates to a terminal outcome, and backpropagates rewards. Its
default rollout selects random legal moves. The separate tactical rollout first
takes an immediate win, then blocks an immediate one-move loss if possible,
and otherwise selects randomly; it cannot block multiple simultaneous threats.

Each experiment used 50 shared openings at each of 100, 500, and 1,000 ms per
move, with both agent-seat assignments: 300 games per experiment. The rollout
comparison is a separate MCTS-versus-MCTS experiment. The table shows the
verified primary logs; scores use win = 1, draw = 0.5, loss = 0.

| Budget | Baseline minimax/MCTS/draw | Minimax paired score (95% interval) | Tactical/random/draw | Tactical paired score (95% interval) |
|---:|---:|---:|---:|---:|
| 100 ms | 49/46/5 | 0.515 (0.430-0.605) | 35/63/2 | 0.360 (0.275-0.445) |
| 500 ms | 31/65/4 | 0.330 (0.255-0.400) | 42/52/6 | 0.450 (0.365-0.535) |
| 1,000 ms | 38/59/3 | 0.395 (0.315-0.480) | 45/51/4 | 0.470 (0.400-0.545) |

Intervals are 10,000-resample percentile bootstraps of the 50 seat-swapped
opening-pair scores at each budget, not independent-game intervals or
guarantees for other positions or machines. Tactical MCTS scored below random
at all three budgets; its 100 ms interval is below 0.5, while the 500 and
1,000 ms intervals include 0.5. This does not establish a general advantage
or isolate a causal runtime effect. Median completed random/tactical MCTS
simulations per move were 1,006.5/243, 5,274/1,493, and 10,397/3,111 at the
three budgets. These counts include terminal-node simulations and do not by
themselves explain the outcomes.

All reported budgets are cooperative deadlines, not hard real-time limits.
Three extreme move-time anomalies occurred in one 1,000 ms tactical-comparison
game. Windows Modern Standby events coincided with that game, but the
per-move cause and effect on outcomes are unproven. A post-hoc sensitivity
analysis excluding both games in that opening pair changed the tactical score
from 0.470 to 0.480; the original games remain in the primary results. These
results do not establish that tactical rollouts are generally inferior or
isolate a causal runtime effect.

## Figures and GUI

![Win, loss, and draw counts for minimax versus MCTS at each time budget.](docs/figures/baseline_outcomes.png)

Figure 1. Baseline outcomes across 100 games per budget.

![Mean minimax score and paired 95% bootstrap intervals at each budget.](docs/figures/baseline_score.png)

Figure 2. Baseline paired scores; the horizontal reference is an equal score.

![Mean tactical-rollout score and paired 95% bootstrap intervals.](docs/figures/rollout_score.png)

Figure 3. Tactical versus random MCTS rollout scores.

![Median completed MCTS simulations for random and tactical rollouts by budget.](docs/figures/rollout_throughput.png)

Figure 4. Search throughput; terminal-node simulations are included.

![Tkinter Connect Four application showing a human-versus-minimax game and its search statistics.](docs/images/connect4_gui.png)

Figure 5. The desktop interface with an example board and search diagnostics.

## Install and play

Python 3.11 or newer is declared in `pyproject.toml`. Python 3.14.3 is the
interpreter verified in this workspace; Python 3.11 has not been tested here.
From the repository root in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,analysis]"
```

The package has no required third-party runtime dependencies. The `analysis`
extra installs Matplotlib; the `dev` extra installs pytest and Ruff. Tkinter
must be present in the selected Python build for the desktop app.

Start a two-person command-line game or play against an agent:

```powershell
python -m connect4_ai.cli
python -m connect4_ai.cli --opponent minimax --human first --budget-ms 500 --seed 2026
python -m connect4_ai.cli --opponent mcts --human second --budget-ms 100 --seed 2026
python -m connect4_ai.cli --first minimax --second mcts --budget-ms 100 --seed 2026
```

Columns entered by a player are numbered 1-7; the Python API uses zero-based
column indices. `X` moves first. The default CLI MCTS uses random rollouts.
Enter `q` to exit on a human turn.

Launch the GUI with `python -m connect4_ai.gui`. It supports human-versus-agent,
agent-versus-agent (including random versus tactical MCTS), and saved replay
modes, with per-search statistics. Choose a mode, color, and rollout policy,
then click **New game / apply settings**; changing the budget affects the next
AI search. In an AI-versus-AI game, **Pause / go** pauses playback. In
**Saved replay** mode, choose an example and use **Replay step** or
**Replay play**. Replays use the included bundle and do not require the full
tournament logs. The GUI locates that bundle in the project checkout, so
saved replay mode requires the editable installation shown above; the
standalone wheel does not include the replay bundle.

Tkinter and a graphical desktop are required. If the GUI does not start,
check Tkinter with `python -m tkinter` or use the CLI. For a terminal replay of
the three curated examples, install the package and run:

```powershell
python presentation\replay_selected.py baseline_defense
python presentation\replay_selected.py baseline_reversal
python presentation\replay_selected.py tactical_anomaly
```

## Reproducing experiments

Raw tournament records, checkpoints, and full analyses are not included. The
reported results were verified against original local artifacts, but this
release cannot independently revalidate or regenerate them until those files
are restored as described in [results/README.md](results/README.md). An
off-machine backup and tested restoration have not been verified. The small
selected replay bundle is included, but it does not replace the full records.

After restoring the baseline and tactical JSONL files, validate both datasets
and reproduce analyses with fresh output paths:

```powershell
python -m connect4_ai.tournament validate results\tournament_300_2026.jsonl
python -m connect4_ai.rollout_experiment validate results\rollout_expanded_300_2026.jsonl
python -m connect4_ai.analysis results\tournament_300_2026.jsonl --output-dir results\analysis_reproduced
python -m connect4_ai.presentation --baseline results\tournament_300_2026.jsonl --comparison results\rollout_expanded_300_2026.jsonl --output-dir results\figures_reproduced
python -m tools.tactical_timing_sensitivity results\rollout_expanded_300_2026.jsonl results\rollout_timing_sensitivity_reproduced.json
```

The analysis and figure commands refuse to overwrite existing output
directories. Seeds reproduce schedules and random choices, but not necessarily
time-limited search decisions or wall-clock measurements across runs.
To run and validate a small new baseline experiment instead of reproducing the
historical results:

```powershell
python -m connect4_ai.tournament run --seed 2026 --pairs 1 --budgets 100 500 1000 --output results\tournament_pilot.jsonl
python -m connect4_ai.tournament validate results\tournament_pilot.jsonl
```

## Repository map

| Path | Purpose |
|---|---|
| [src/connect4_ai/](src/connect4_ai/) | Shared rules, agents, CLI, GUI, tournaments, validators, and analysis. |
| [tests/](tests/) | Game, search, GUI-controller, experiment, and command-line tests. |
| [tools/](tools/) | Post-hoc tactical timing-sensitivity analysis. |
| [docs/figures/](docs/figures/) | Selected figures from the validated experiment outputs. |
| [presentation/replays/](presentation/replays/) | Three compact, validated saved games. |
| [results/README.md](results/README.md) | Data restoration paths, checksums, and validation commands. |

Run the automated checks from the repository root:

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## Reuse

No software license is included, so software reuse terms are unspecified.
Rights and provenance for all image assets have not been independently
established; review them before redistribution.
