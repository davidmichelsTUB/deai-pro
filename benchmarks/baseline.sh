#!/usr/bin/env bash
# Baseline: runs every trajectory with the run command, each pipeline as it is in its own Python process.
# Results: trajectories/<trajectory>/results/summary.json
#
#   benchmarks/baseline.sh [trajectory ...]    (default: every trajectory in trajectories/)

source "$(dirname "$0")/common.sh"

for trajectory in "${trajectories[@]}"; do
    echo "=== run $trajectory"
    run "$trajectory" || fail "run $trajectory"
done
report_failures
