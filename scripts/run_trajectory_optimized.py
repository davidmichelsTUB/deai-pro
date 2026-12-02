"""Run a trajectory like run_trajectory.py, but with all pipelines in one Python session

    accelerate <trajectory> [rule ...]
    accelerate spaceship_titanic_students unwrap_main
    accelerate nyc_taxi_students --cpu-budget 4 --pipeline pipeline_7_1
    accelerate spaceship_titanic_students pandas --partitions 4
    accelerate house_price_students unwrap_main prefix_cache
    accelerate spaceship_titanic_students unwrap_main prefix_cache --copy-interval 0.05

accelerate is this script installed by `uv sync` (see [project.scripts] in pyproject.toml); the long form,
from the project root, is uv run python scripts/run_trajectory_optimized.py <trajectory> [rule ...]

The rules are listed in STAGES in optimizer/optimizer.py. Without rules or a CPU budget, the pipelines only run in the session.
The prefix_cache rule lets a pipeline resume from a copy of the state of an earlier pipeline that starts with the same
statements (see optimizer/prefix_cache/); a pipeline copies its state after every --copy-interval SECONDS of work.
The results are saved to trajectories/<trajectory>/ablations/<config>/<date>_<n>/summary.json. The name of the
config is "session" plus the rules that ran, joined with a plus sign, for example session+unwrap_main
"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimizer.optimizer import CodeOptimizer
from optimizer.prefix_cache import (
    DEFAULT_COPY_INTERVAL_SECONDS,
    DEFAULT_MAX_COPIES,
    PrefixCache,
)
from optimizer.session import Session


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory")
    parser.add_argument("rules", nargs="*")
    parser.add_argument("--cpu-budget", type=int, help="CPU budget per sequential pipeline")
    parser.add_argument("--partitions", type=int,
                        help="Modin partitions per axis for the pandas rule (default: Modin's, one per CPU core)")
    parser.add_argument("--pipeline", action="append", help="Run only this pipeline stem (repeatable)")
    parser.add_argument("--copy-interval", type=float, metavar="SECONDS",
                        help="Seconds of work after which the prefix_cache rule copies the state of a pipeline "
                             f"(default {DEFAULT_COPY_INTERVAL_SECONDS:g})")
    parser.add_argument("--max-copies", type=int,
                        help=f"Copies the prefix_cache rule keeps (default {DEFAULT_MAX_COPIES})")
    args = parser.parse_intermixed_args()
    if args.cpu_budget is not None and args.cpu_budget < 1:
        parser.error("--cpu-budget must be positive")
    if args.partitions is not None and (args.partitions < 1 or "pandas" not in args.rules):
        parser.error("--partitions must be positive and needs the pandas rule")
    # the prefix is made of top-level statements, so the work has to be out of main()
    if "prefix_cache" in args.rules and "unwrap_main" not in args.rules:
        parser.error("the prefix_cache rule needs the unwrap_main rule")
    if args.copy_interval is not None and (args.copy_interval < 0 or "prefix_cache" not in args.rules):
        parser.error("--copy-interval must not be negative and needs the prefix_cache rule")
    if args.max_copies is not None and (args.max_copies < 1 or "prefix_cache" not in args.rules):
        parser.error("--max-copies must be positive and needs the prefix_cache rule")
    # Runtime configuration replaces the static n_jobs=-1 rule when a budget is supplied.
    rules = [r for r in args.rules if r != "n_jobs" or args.cpu_budget is None]
    try:
        optimizer = CodeOptimizer(rules)
    except ValueError as error:
        parser.error(str(error))
    cache = None
    if "prefix_cache" in rules:
        cache = PrefixCache(
            copy_interval_seconds=DEFAULT_COPY_INTERVAL_SECONDS if args.copy_interval is None else args.copy_interval,
            max_copies=DEFAULT_MAX_COPIES if args.max_copies is None else args.max_copies,
        )
    session = Session(cpu_budget=args.cpu_budget, prefix_cache=cache)
    candidate = ROOT / "trajectories" / args.trajectory
    folder = (candidate if (candidate / "trajectory.json").is_file() else Path(args.trajectory)).resolve()
    if not (folder / "trajectory.json").is_file():
        sys.exit(f"no trajectory.json for {args.trajectory!r} (looked in {candidate} and {folder})")
    # Pipelines read ./input/ relative to their competition folder.
    os.chdir(folder)  # move to trajectory folder
    if "pandas" in rules:
        # Start Ray before the timing: its setup is a constant cost that larger pipelines make up for.
        # Ray's workers run in this folder with this Python, not in a copy of the project that "uv run" would make
        os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
        os.environ["MODIN_METRICS_MODE"] = "disable"  # Modin otherwise logs a metric for every internal call
        if args.partitions is not None:
            os.environ["MODIN_NPARTITIONS"] = str(args.partitions)
        import modin.pandas
        modin.pandas.DataFrame({"warm_up": [0]}).sum()
    manifest = json.loads((folder / "trajectory.json").read_text())
    available = {Path(p["file"]).stem for step in manifest["steps"] for p in step["pipelines"]}
    if args.pipeline and set(args.pipeline) - available:
        parser.error(f"Unknown pipelines: {sorted(set(args.pipeline) - available)}")
    maximize = manifest["evaluation"]["maximize"]
    results = []
    for step in manifest["steps"]:
        print(f"Step {step['step']}: {step['name']}", flush=True)
        for candidate in step["pipelines"]:
            pipeline_id = Path(candidate["file"]).stem
            if args.pipeline and pipeline_id not in args.pipeline:
                continue
            score = None
            path = folder / candidate["file"]
            tree = optimizer(path.read_text(encoding="utf-8"))
            started = perf_counter()  # only the run, not the rewriting
            lines = session.run(tree, path)
            seconds = perf_counter() - started
            if cache and cache.stats[pipeline_id].resumed_from:
                stats = cache.stats[pipeline_id]
                print(f"(prefix cache: {pipeline_id} resumed from {stats.resumed_from} after "
                      f"{stats.depth} statements, the text up to there is replayed)", flush=True)
            for line in lines:
                print(line, end="", flush=True)
                if line.startswith("Final Validation Score: "):
                    score = float(line.split(":", 1)[1])
            if score is None:
                raise RuntimeError(
                    f"{pipeline_id} did not report a final validation score"
                )
            results.append(
                {
                    "pipeline_id": pipeline_id,
                    "score": score,
                    "seconds": seconds,
                    **({"cpu_policy": list(session.cpu_policy.events)} if session.cpu_policy else {}),
                    **({"prefix_cache": asdict(cache.stats[pipeline_id])} if cache else {}),
                }
            )
    # Stable display order for ties; equal scores still share rank.
    print("-" * 60)
    print(
        f"Ranking by {manifest['evaluation']['metric']} "
        f"({'higher' if maximize else 'lower'} is better)"
    )
    results.sort(key=lambda result: -result["score"] if maximize else result["score"])
    previous_score, rank = None, 0
    for position, result in enumerate(results, start=1):
        if result["score"] != previous_score:
            rank = position
        result["rank"] = rank
        previous_score = result["score"]
        print(f"{rank:2d}  {result['pipeline_id']}  {result['score']:.6f}")
    # every run uses the session, plus the rules that ran, e.g. session+vectorize; the prefix_cache rule comes below
    names = ["session"] + [rule.__name__ for rule in optimizer.rules if rule.__name__ != "prefix_cache"]
    if session.cpu_policy:
        names.append(f"cpu{session.cpu_policy.budget}")
    if args.partitions is not None:
        names.append(f"partitions{args.partitions}")
    if cache:
        names.append(f"prefix_cache{cache.copy_interval_seconds:g}s")  # with its copy interval, e.g. prefix_cache1s
    if args.max_copies is not None:
        names.append(f"copies{args.max_copies}")
    config_dir = folder / "ablations" / "+".join(names)
    # next free folder, e.g. ablations/session+vectorize/2026-11-26_1
    day = date.today().isoformat()
    config_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        output_dir = config_dir / f"{day}_{index}"
        try:
            output_dir.mkdir()
            break
        except FileExistsError:
            index += 1
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
