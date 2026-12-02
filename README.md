# DEAI pro

Each `trajectories/<trajectory>/` folder holds one fixed trajectory of ML pipelines. `pipeline_X_y.py` is
variant `y` of step `X`. The variants of a step are independent of each other, and
`trajectory.json` lists the steps and the pipelines in each one. The pipelines read their data from
`trajectories/<trajectory>/input/`, which is not in git.

## Setup

```bash
uv sync                     # installs the dependencies and the run and accelerate commands
source .venv/bin/activate   # once per terminal (VS Code does it when .venv is the interpreter)
```

Without the venv active, put `uv run` in front, e.g. `uv run run house_price_students`.

## Run and accelerate

| Command                                             | What it does                                                                 | Results in `trajectories/<trajectory>/`               |
|-----------------------------------------------------|------------------------------------------------------------------------------|-------------------------------------------------------|
| `run <trajectory>`                                  | Runs every pipeline as it is, each in its own Python process (the reference) | `results/summary.json`                                |
| `accelerate <trajectory>`                           | Runs every pipeline as it is, all in one Python process (the session)        | `ablations/session/<date>_<n>/summary.json`           |
| `accelerate <trajectory> [rule ...] [--option ...]` | Same, with the acceleration options below                                    | `ablations/session+<options>/<date>_<n>/summary.json` |

`<trajectory>` is `spaceship_titanic_students`, `house_price_students`, `nyc_housing_students`,
`nyc_taxi_students` or `smoke_test` (three Spaceship Titanic pipelines, for a quick check). Both commands
work from any folder and end with the ranking of the pipelines by their score.

```bash
run house_price_students
accelerate house_price_students unwrap_main prefix_cache
accelerate spaceship_titanic_students unwrap_main prefix_cache --copy-interval 0.05
accelerate nyc_taxi_students --cpu-budget 4 --pipeline pipeline_7_1
```

To run one pipeline on its own, use `accelerate <trajectory> --pipeline <pipeline>`, or run it from its
folder: `cd trajectories/house_price_students && python pipeline_1_1.py`. The NYC trajectories sample
their data; the `settings.py` in their folders reads the fraction from the environment, e.g.
`NYC_SAMPLE_FRACTION=0.5 run nyc_housing_students` or `TAXI_SAMPLE_FRACTION=0.5 run nyc_taxi_students`.

## Acceleration options

Rules rewrite the code of each pipeline before it runs. They apply in the order of `STAGES` in
[optimizer/optimizer.py](optimizer/optimizer.py), whatever order you type them in. `accelerate --help`
lists the options too, and [optimizer/prefix_cache/](optimizer/prefix_cache/__init__.py) explains the prefix cache.

| Option                    | What it does                                                                                                               | Needs                                |
|---------------------------|----------------------------------------------------------------------------------------------------------------------------|--------------------------------------|
| `unwrap_main`             | Moves the body of `main()` to the top level of the pipeline                                                                |                                      |
| `n_jobs`                  | Sets `n_jobs=-1` on scikit-learn models (forests, bagging, k-nearest neighbors), so they use all CPU cores                 | Dropped when `--cpu-budget` is given |
| `xgboost_cuda`            | Trains XGBoost models on the GPU (`device="cuda"`); scores can move a little                                               | An NVIDIA GPU                        |
| `pandas`                  | Imports Modin in place of pandas, which splits DataFrames over all CPU cores                                               |                                      |
| `prefix_cache`            | Skips the statements a pipeline starts with if an earlier pipeline ran the same ones: it resumes from a copy of that state | `unwrap_main`                        |
| `--cpu-budget N`          | Gives supported model operations N CPU cores ([Runtime CPU budgets](#runtime-cpu-budgets))                                 |                                      |
| `--partitions N`          | Modin partitions per axis (default: one per CPU core)                                                                      | `pandas`                             |
| `--copy-interval SECONDS` | The prefix cache copies the state of a pipeline after this much work since its last copy (default 1)                       | `prefix_cache`                       |
| `--max-copies N`          | Copies the prefix cache keeps (default 16)                                                                                 | `prefix_cache`                       |
| `--pipeline <pipeline>`   | Runs only this pipeline, e.g. `pipeline_1_1`; repeat it for several                                                        |                                      |

## Runtime CPU budgets

The optimized runner can allocate a CPU budget to supported model operations:

```bash
uv run python scripts/run_trajectory_optimized.py nyc_taxi_students --cpu-budget 4 --pipeline pipeline_7_1
```

Omit `--pipeline` to run the full trajectory, or repeat it to select several
pipeline stems. `--cpu-budget` must be positive and is capped at the process's
available CPUs. When supplied alongside the legacy `n_jobs` rule, the runtime
policy replaces that rule. Other optimization rules still apply. Without the
flag, execution keeps its previous behavior.

The runtime bridge inspects actual estimator objects at fit/transform/prediction
calls. It supports sklearn estimators, LightGBM/XGBoost wrappers and native
training calls, and standalone CatBoost models. Import aliases and expanded
constructor dictionaries do not need special rewriting. Forests use joblib
threads with one native thread per worker; native models receive the CPU budget
through their library settings and scoped OpenMP/BLAS limits. Only one native
parallel layer receives the budget; other native pools stay at one thread. Ensemble
orchestration stays sequential, and nested/fitted estimators are configured to
avoid multiplying parallel layers. Joblib uses the threading backend within the
scope so workers share the native thread limits.

Temporary settings are restored even after failure. CatBoost is an exception:
its fitted models reject parameter changes, so the training `thread_count`
remains on the model; prediction receives a per-call budget. Changing the budget
when refitting an existing CatBoost model and nesting CatBoost inside another
estimator are currently unsupported. Unknown/custom operators are left unchanged
and fit calls are logged as unsupported. Calls hidden entirely inside external
libraries are not instrumented.

This controls supported model operations, not a hard CPU quota for arbitrary
pipeline code, data loading, GPUs or unknown libraries. Native thread scopes are
process-wide: use separate processes and divide the total budget if adding
concurrent pipelines. A larger budget does not guarantee a faster run.

Results are written under `ablations/session+cpu<B>/.../summary.json` (with other
rule names included when selected). Each pipeline records requested/effective
budgets, models, operations, selected parallel layers and native limits.

Run the regression checks with:

```bash
uv run python -m unittest discover -s tests -v
```

For representative validation using original pipeline logic and sampled inputs:

```bash
uv run python scripts/validate_cpu_budget.py house_price_students --cpu-budget 2 --output-dir results/cpu_budget_validation
```

Repeat for `spaceship_titanic_students`, `nyc_housing_students`, and
`nyc_taxi_students`, and compare budgets 1 and 2. Run invocations sequentially in
separate processes. The helper uses full small Spaceship inputs, 300 seeded rows
per 100,000-row House Price CSV chunk, 2% of each Housing table, and 5,000 Taxi
rows sampled from the first 10,000. House Price sampling scans the CSV once;
Housing still reads source Parquet tables before sampling. The helper changes
House Price's row-count constant only in memory and writes outputs to the chosen
validation directory. Original input files and pipeline source are unchanged.
These checks validate execution and scores, not full-data speedups.
