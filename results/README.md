# Experiment data

The original raw tournament exports, manifests, checkpoint records, source
snapshots, and generated analyses are not included in this release. A fresh
clone does not contain them, so the recorded experiments cannot be
revalidated or analyzed until those artifacts are restored from a separately
preserved copy. An off-machine backup and tested restoration have not been
verified.

Restore the original files under their existing paths in this directory:

- `tournament_300_2026.jsonl`: baseline alpha-beta versus random-rollout MCTS.
  SHA-256: `4175d2892b943bf77faf43676b924c6f16c355a2e56d40c7052f0035b3b60e88`.
- `rollout_expanded_300_2026.jsonl`: separate tactical versus random MCTS
  comparison. SHA-256:
  `49924a809e0c99c33f840d22ad503009757125b981285a8a929a17b1a3e4da72`.
- `rollout_expanded_2026/`: manifest, 300 game checkpoints, and exact
  expanded-run source snapshot. Keep this directory intact.
- `rollout_timing_sensitivity_2026.json`: saved post-hoc sensitivity results;
  regenerate to a new filename using the command in the root README.

Verify the two archived exports after restoration in PowerShell:

```powershell
Get-FileHash results\tournament_300_2026.jsonl -Algorithm SHA256
Get-FileHash results\rollout_expanded_300_2026.jsonl -Algorithm SHA256
python -m connect4_ai.tournament validate results\tournament_300_2026.jsonl
python -m connect4_ai.rollout_experiment validate results\rollout_expanded_300_2026.jsonl
```

The baseline manifest is embedded in its JSONL. Preserve the listed exports,
the expanded-run directory, and exact source snapshot together; the source
hashes in an export do not contain the historical source themselves. Future
small, curated examples may be versioned under `results/examples/`; do not
place raw exports there.
