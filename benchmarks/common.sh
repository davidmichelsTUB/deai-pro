# Sourced by the benchmark scripts: moves to the repository root, activates the venv (run and accelerate come
# from uv sync) and sets the trajectories to run: the ones given as arguments, else every folder in trajectories/.
# A run that fails is recorded with fail and reported at the end by report_failures; the other runs go on.

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source .venv/bin/activate || exit 1

trajectories=("$@")
if [ ${#trajectories[@]} -eq 0 ]; then
    for manifest in trajectories/*/trajectory.json; do
        trajectories+=("$(basename "$(dirname "$manifest")")")
    done
fi

# the xgboost_cuda rule needs an NVIDIA GPU, without one XGBoost falls back to the CPU
has_nvidia_gpu() {
    nvidia-smi -L >/dev/null 2>&1
}

failed=()
fail() {
    failed+=("$*")
}

report_failures() {
    if [ ${#failed[@]} -eq 0 ]; then
        echo "all runs finished"
        return 0
    fi
    echo "failed runs:"
    printf '  %s\n' "${failed[@]}"
    return 1
}
