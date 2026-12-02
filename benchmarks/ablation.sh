#!/usr/bin/env bash
# Ablation: runs every trajectory with the accelerate command once per acceleration option, each option on its own.
# accelerate always runs the pipelines in one Python process (the session), so the run without options is the
# reference for the others. Results: trajectories/<trajectory>/ablations/<config>/<date>_<n>/summary.json
#
#   benchmarks/ablation.sh [trajectory ...]    (default: every trajectory in trajectories/)

source "$(dirname "$0")/common.sh"

configs=(
    ""                          # the session only
    "unwrap_main"
    "n_jobs"
    "pandas"
    "unwrap_main prefix_cache"  # prefix_cache needs unwrap_main
    "--cpu-budget $(nproc)"     # all CPU cores
)
if has_nvidia_gpu; then
    configs+=("xgboost_cuda")
else
    echo "no NVIDIA GPU found, skipping xgboost_cuda"
fi

for trajectory in "${trajectories[@]}"; do
    for config in "${configs[@]}"; do
        echo "=== accelerate $trajectory $config"
        # $config is not quoted, so that it splits into its arguments
        accelerate "$trajectory" $config || fail "accelerate $trajectory $config"
    done
done
report_failures
