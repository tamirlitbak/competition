# Experiment configurations

`baselines.json` defines the shared outer/inner CV settings, Ridge search grid,
and four model specifications. The runner saves a complete single-model config
inside every new experiment folder. Historical configurations are not overwritten.

To change a future experimental choice, create a new JSON configuration here and
run `PYTHONPATH=src .venv/bin/python -m competition.train --config configs/NAME.json`
from the repository root. Do not edit archived run configurations. Use the replay
command in the root README to reproduce a historical experiment.

`features` selects `none`, `first_14`, or `all_99`. `preprocessing` selects `none`
or `mean_imputation_indicators_standard_scaling`. The configured `type` chooses
an estimator in `build_pipeline`. Defaults fixed in code (such as intercept and
Ridge solver) are also recorded in each run's hyperparameters and source snapshot.
