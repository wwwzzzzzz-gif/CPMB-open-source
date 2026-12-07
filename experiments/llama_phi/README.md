# CPMB AutoDL code and result archive — 2026-11-28

This branch is an independent archival snapshot, not a replacement for other branches or a claim that all experiments share one protocol.

- `snapshot/` preserves source paths relative to `/root/autodl-tmp/CPMB_phi`.
- `UPLOAD_MANIFEST.csv`: included files, byte sizes, original and exported SHA-256.
- `EXCLUDED_MANIFEST.csv`: excluded paths and reasons; pruned directory contents were not enumerated.
- `CHECKPOINT_IDENTITIES.json`: hashes of referenced interface checkpoints; weight tensors are NOT uploaded.
- `SOURCE_ALIASES.json`: original symlink targets; directory symlinks were not duplicated.
- `AUDIT_REPORT.json`: size and credential-pattern scan; redactions apply only to this copy.
- `RESULT_INDEX.md`: experiment and protocol index.

## Reproducibility boundaries

Models, tensor caches, virtual environments, dataset copies and download archives are excluded. Recreate them using the included scripts/configuration and original dataset sources. Historical absolute server paths require adjustment on another machine. Some diagnostic archives retain repeated source snapshots intentionally, to keep per-run implementation provenance.

All experiments, including negative results and interrupted-run records, are retained where selected. A file named `formal` is a run-stage label, not a guarantee of independent confirmatory evaluation. Qasper-only transfer, target-task adaptation, post-hoc first-line scoring and validation-unselected secondary candidates must be distinguished; see the result index.

No model/adapter weights, SSH keys or GitHub credentials are intentionally included. This archive does not modify the original server files or other GitHub branches.
