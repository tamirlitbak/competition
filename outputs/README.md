# Generated outputs

- `experiments/experiment_log.csv`: completed runs, appended automatically.
- `experiments/<experiment_id>/`: exact configuration, source/environment records,
  fold scores, raw and clipped OOF predictions, and any inner-search results.
- `experiments/baseline_round.json`: selected baseline comparison; immutable round
  manifests preserve previous selections.
- `experiments/reports/`: tables and figures computed from saved runs.
- `submissions/`: reserved for a future submission stage; no predictions are
  generated there by baseline training or reporting.

Generated contents are local and Git-ignored. Back them up separately when moving
machines. Read the root README for the run, report, and archived-code replay commands.
