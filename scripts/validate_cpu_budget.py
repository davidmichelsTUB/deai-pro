"""Run unchanged representative pipeline logic with bounded validation inputs.

Each invocation runs one trajectory/budget in a separate process. House Price
uses a seeded sample from every CSV chunk to retain historical date coverage.
Only its in-memory N_ROWS constant and input location are adjusted. Source files
and original inputs are never changed. Sampling is for correctness smoke tests,
not a claim about full-data speedups.
"""
import argparse
import ast
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optimizer.session import Session

PIPELINES = {
    'spaceship_titanic_students': 'pipeline_5_1',
    'house_price_students': 'pipeline_1_1',
    'nyc_housing_students': 'pipeline_1_1',
    'nyc_taxi_students': 'pipeline_7_1',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', choices=PIPELINES)
    parser.add_argument('--cpu-budget', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    folder = ROOT / 'trajectories' / args.trajectory
    source = folder / (PIPELINES[args.trajectory] + '.py')
    tree = ast.parse(source.read_text())
    work = output / f'{args.trajectory}_cpu{args.cpu_budget}'
    work.mkdir(exist_ok=True)
    sample = 'full input (small)'
    if args.trajectory == 'house_price_students':
        import pandas as pd
        sampled = output / 'house_sample.csv'
        if not sampled.exists():
            first = True
            for chunk in pd.read_csv(folder / 'input/price_paid_records.csv', chunksize=100_000):
                chunk.sample(n=min(300, len(chunk)), random_state=42).to_csv(
                    sampled, mode='w' if first else 'a', header=first, index=False)
                first = False
        rows = len(pd.read_csv(sampled))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'N_ROWS' for t in node.targets):
                node.value = ast.Constant(rows)
        ast.fix_missing_locations(tree)
        (work / 'input').mkdir(exist_ok=True)
        target = work / 'input/price_paid_records.csv'
        if not target.exists():
            target.symlink_to(sampled)
        sample = f'{rows} rows; 300 seeded random rows per 100,000-row chunk'
    else:
        target = work / 'input'
        if not target.exists():
            target.symlink_to(folder / 'input', target_is_directory=True)
    if args.trajectory == 'nyc_taxi_students':
        os.environ['TAXI_READ_ROWS'] = '10000'
        os.environ['TAXI_SAMPLE_FRACTION'] = '0.5'
        sample = '5,000 sampled rows from first 10,000 rows'
    if args.trajectory == 'nyc_housing_students':
        os.environ['NYC_SAMPLE_FRACTION'] = '0.02'
        os.environ['NYC_DATA_ROOT'] = str(folder / 'input')
        sample = '2% seeded sample of each table (Parquet reads still scan source tables)'
    os.chdir(work)
    session = Session(cpu_budget=args.cpu_budget)
    start = perf_counter()
    lines = session.run(tree, source)
    elapsed = perf_counter() - start
    (work / 'pipeline.log').write_text(''.join(lines))
    scores = [float(line.split(':', 1)[1]) for line in lines if line.startswith('Final Validation Score:')]
    if not scores:
        raise RuntimeError('No validation score produced')
    report = dict(trajectory=args.trajectory, pipeline=source.name, sample=sample,
                  budget=session.cpu_policy.budget, seconds=elapsed, score=scores[-1],
                  events=session.cpu_policy.events)
    (work / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'events'}), flush=True)


if __name__ == '__main__':
    main()
