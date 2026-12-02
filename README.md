# DEAI pro

Each `trajectories/<trajectory>/` folder holds one fixed trajectory of ML pipelines. `pipeline_X_y.py` is
variant `y` of step `X`. The variants of a step are independent of each other, and
`trajectory.json` lists the steps and the pipelines in each one.

Run a whole trajectory from the repository root:

```bash
uv run scripts/run_trajectory.py spaceship_titanic_students
uv run scripts/run_trajectory.py house_price_students
```

The runner runs each pipeline inside its trajectory folder (`trajectories/<trajectory>/`), so the
pipelines can find `input/` there. It writes the ranking to `<folder>/results/summary.json`. To run
a single pipeline, run it from its folder (e.g. `cd trajectories/house_price_students && python pipeline_1_1.py`).

Data lives in `trajectories/<trajectory>/input/`. If you already have the CSVs in a legacy
top-level folder (e.g. `house_price_students/input/`), link them instead of copying the multi-GB
files:

```bash
ln -s ../../house_price_students/input trajectories/house_price_students/input
```

## Spaceship Titanic

Download the data from the [Kaggle competition data page](https://www.kaggle.com/competitions/spaceship-titanic/data): sign in, accept the competition rules, and click **Download All**.

From the repository root, unzip the downloaded archive into the competition's `input/` folder:

```bash
mkdir -p trajectories/spaceship_titanic_students/input
unzip ~/Downloads/spaceship-titanic.zip -d trajectories/spaceship_titanic_students/input
```

Adjust the archive path if needed. The CSV files should sit directly inside `trajectories/spaceship_titanic_students/input/` (`train.csv`, `test.csv`, and `sample_submission.csv`).

## UK house prices

The pipelines read HM Land Registry Price Paid Data as a single file, `price_paid_records.csv`
(about 2.4 GB, 22.5M sales from 1995 to mid-2017), from the
[UK Housing Prices Paid](https://www.kaggle.com/datasets/hm-land-registry/uk-housing-prices-paid)
dataset on Kaggle. From the repository root, download it (a 731 MB zip, no Kaggle login needed)
and unzip it into the competition's `input/` folder:

```bash
curl -L -o uk-housing-prices-paid.zip \
  https://www.kaggle.com/api/v1/datasets/download/hm-land-registry/uk-housing-prices-paid
mkdir -p trajectories/house_price_students/input
unzip uk-housing-prices-paid.zip -d trajectories/house_price_students/input
rm uk-housing-prices-paid.zip
```

The file should then sit at `trajectories/house_price_students/input/price_paid_records.csv`. Use this
Kaggle file, not the gov.uk `pp-complete.csv`: that one has no header row and different columns.

Each pipeline reads the whole file, takes a seeded random sample of 2,000,000 rows (the
same rows every time), keeps the sales up to the end of 2016, and reports its RMSE on
log10(price) for the 2016 sales. All pipelines run on CPU only and need about 7 GB of RAM.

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
