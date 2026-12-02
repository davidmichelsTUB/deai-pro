#!/usr/bin/env bash
# All accelerations at once: runs every trajectory with the accelerate command and every acceleration option.
# The n_jobs rule is left out because --cpu-budget replaces it (the runner would drop it anyway).
# Results: trajectories/<trajectory>/ablations/session+unwrap_main+...+prefix_cache1s/<date>_<n>/summary.json
#
#   benchmarks/accelerate_max.sh [trajectory ...]    (default: every trajectory in trajectories/)

source "$(dirname "$0")/common.sh"

rules=(unwrap_main pandas prefix_cache)
if has_nvidia_gpu; then
    rules+=(xgboost_cuda)
else
    echo "no NVIDIA GPU found, skipping xgboost_cuda"
fi

for trajectory in "${trajectories[@]}"; do
    echo "=== accelerate $trajectory ${rules[*]} --cpu-budget $(nproc)"
    accelerate "$trajectory" "${rules[@]}" --cpu-budget "$(nproc)" || fail "accelerate $trajectory ${rules[*]}"
done
report_failures
