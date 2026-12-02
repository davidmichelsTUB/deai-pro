"""Compare the scores and seconds of trajectory runs against the first one

    uv run python scripts/compare.py <run> <run> [<run> ...] [--plot] [--show] [--total]

A run is a summary.json, a folder that contains one, or a folder of dated runs (the newest is used). The first run
is the reference that every other run is compared with. Add more runs after the second to compare them too.

--plot writes the runtimes and speedups to <trajectory>/plots/, --show also opens the plot in a window.
--total plots one bar per run with the summed runtime of all its pipelines instead of one bar per pipeline.
The exit code is 0 if every run has the same scores as the first.

To compare a session run with a session run that also unwraps main and sets n_jobs, per pipeline:

    uv run python scripts/compare.py trajectories/spaceship_titanic_students/ablations/session/2026-12-02_1 "trajectories/spaceship_titanic_students/ablations/session+unwrap_main+n_jobs/2026-12-02_1" --plot

and over the whole trajectory:

    uv run python scripts/compare.py trajectories/spaceship_titanic_students/ablations/session/2026-12-02_1 "trajectories/spaceship_titanic_students/ablations/session+unwrap_main+n_jobs/2026-12-02_1" --plot --total
"""

import json
import re
import sys
from pathlib import Path

import matplotlib

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#d1a12a", "#d14b8a", "#2ab0c4"]
REFERENCE = "#8c8b86"  # the first run, which the others are compared with
SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, GRID = "white", "#0b0b0b", "#52514e", "#e4e3df"


def summary_file(run):
    """Return the summary.json of a run, which is either that file, a folder that contains it, or a
    folder of dated runs (then the newest of them)"""
    run = Path(run)
    file = run if run.is_file() else run / "summary.json"
    if not file.is_file() and run.is_dir():
        nested = sorted(run.glob("*/summary.json"), key=lambda f: f.stat().st_mtime)
        if nested:
            file = nested[-1]
    if not file.is_file():
        sys.exit(f"no summary.json at {file} (has that run been done yet?)")
    return file.resolve()


def trajectory_dir(file):
    """Return the trajectory folder a summary.json belongs to: the nearest parent with a trajectory.json"""
    for parent in file.parents:
        if (parent / "trajectory.json").is_file():
            return parent
    sys.exit(f"{file} is not inside a trajectory folder (no trajectory.json above it)")


def label(file):
    """Name a run by its path inside the trajectory, e.g. session/2026-12-02_1"""
    parts = file.parent.relative_to(trajectory_dir(file)).parts
    return "/".join(parts[1:] if parts and parts[0] == "ablations" else parts) or file.parent.name


def load(file):
    return {r["pipeline_id"]: r for r in json.loads(file.read_text())}


def compare(files):
    """Print each run against the first; return whether all scores match the first run's"""
    first, *others = [load(f) for f in files]
    same = True
    for file, other in zip(files[1:], others):
        print(f"{label(files[0])} vs {label(file)}")
        for p in sorted(first.keys() & other.keys()):
            diff = other[p]["score"] - first[p]["score"]
            print(f"{p}: score diff {diff:+}, seconds {first[p]['seconds']:.1f} vs {other[p]['seconds']:.1f}")
        for p in sorted(first.keys() ^ other.keys()):
            print(f"{p}: only in {label(files[0]) if p in first else label(file)}")
        total_first = sum(first[p]["seconds"] for p in first.keys() & other.keys())
        total_other = sum(other[p]["seconds"] for p in first.keys() & other.keys())
        change = (total_other - total_first) / total_first * 100
        print(f"total seconds {total_first:.1f} vs {total_other:.1f} ({change:+.1f}%)\n")
        same &= first.keys() == other.keys() and all(first[p]["score"] == other[p]["score"] for p in first)
    return same


def aggregate(runs):
    """Sum each run's pipelines shared by all runs into one entry; its score is the tuple of all their scores"""
    shared = sorted(set(runs[0]).intersection(*runs[1:]))
    return [{f"all {len(shared)} pipelines": {"seconds": sum(run[p]["seconds"] for p in shared),
                                              "score": tuple(run[p]["score"] for p in shared)}} for run in runs]


def plot(files, outfile, total=False):
    """One bar per pipeline and run with its runtime in seconds, or with total one bar per run for all its
    pipelines. On each further run's bar an arrow goes from the first run's runtime to that run's runtime and
    is labelled with the speedup and the seconds saved."""
    import matplotlib.pyplot as plt

    runs = [load(f) for f in files]
    if total:
        runs = aggregate(runs)
    first, others = runs[0], runs[1:]
    # pipeline_4_10 after pipeline_4_9
    pipelines = sorted(set(first).intersection(*others), key=lambda p: [int(n) for n in re.findall(r"\d+", p)])
    what = "Total runtime" if total else "Runtime per pipeline"
    slowest = max(run[p]["seconds"] for run in runs for p in pipelines)

    height = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(pipelines) * len(runs) + (2.5 if total else 2)), facecolor=SURFACE,
                           layout="constrained")
    changed_score = False
    for i, (file, run) in enumerate(zip(files, runs)):
        seconds = [run[p]["seconds"] for p in pipelines]
        ys = [y + (i - (len(runs) - 1) / 2) * height for y in range(len(pipelines))]
        total = sum(seconds)
        name = label(file)
        if not total:
            name += f"  (total {sum(seconds):.1f} s"
            name += f", {sum(first[p]['seconds'] for p in pipelines) / sum(seconds):.2f}× speedup)" if i else ")"
        ax.barh(ys, seconds, height=height * 0.9, color=REFERENCE if i == 0 else COLORS[(i - 1) % len(COLORS)],
                label=name)
        for y, s in zip(ys, seconds):
            ax.annotate(f"{s:.2f} s", (s, y), xytext=(-3, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=6.5, color="white")
        if i == 0:
            continue
        for y, p, s in zip(ys, pipelines, seconds):
            reference = first[p]["seconds"]
            # An arrow from the first run's runtime to this run's: pointing left is faster, right is slower
            if abs(reference - s) > 0.004 * slowest:
                ax.annotate("", xy=(s, y), xytext=(reference, y),
                            arrowprops=dict(arrowstyle="-|>", color=TEXT_PRIMARY, lw=0.9, shrinkA=0, shrinkB=0,
                                            mutation_scale=7))
            saved = s - reference
            text = f"{reference / s:.2f}×  ({'±' if round(saved, 2) == 0 else '+' if saved > 0 else '−'}{abs(saved):.2f} s)"
            if run[p]["score"] != first[p]["score"]:
                changed_score = True
                text += "  score changed"
            ax.annotate(text, (max(reference, s), y), xytext=(4, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=6.5, color=TEXT_PRIMARY)

    ax.set_yticks(range(len(pipelines)), pipelines)
    for y in range(len(pipelines) - 1):  # separate the pipelines
        ax.axhline(y + 0.5, color=GRID, linewidth=0.6)
    ax.invert_yaxis()
    ax.set_ylim(len(pipelines) - 0.5, -0.5)
    ax.set_xlim(0, slowest * 1.25)  # room for the speedup labels
    ax.set_facecolor(SURFACE)
    ax.set_xlabel(f"{what.lower()} (s)", color=TEXT_PRIMARY)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_PRIMARY, length=3)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{what}; speedup over {label(files[0])}", loc="left", color=TEXT_PRIMARY)
    fig.legend(loc="outside upper left", frameon=False, labelcolor=TEXT_PRIMARY, fontsize=9)
    note = "Arrows go from the first run's runtime to the compared run's; speedup = first run's seconds / compared run's seconds."
    if changed_score:
        note += (f"\nscore changed: {'at least one pipeline' if total else 'the compared run'}'s score differs "
                 "from the first run's.")
    fig.supxlabel(note, x=0.01, ha="left", fontsize=7.5, color=TEXT_SECONDARY)  # the layout keeps room for it
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=200, facecolor=SURFACE)
    return fig


def plot_file(files, total=False):
    """<trajectory>/plots/speedup_<first>_vs_<second>_vs_...png, ending in _total.png with total"""
    name = "_vs_".join(label(f).replace("/", "-") for f in files)
    return trajectory_dir(files[0]) / "plots" / f"speedup_{name}{'_total' if total else ''}.png"


if __name__ == "__main__":
    flags = {arg for arg in sys.argv[1:] if arg.startswith("--")}
    runs = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if len(runs) < 2 or flags - {"--plot", "--show", "--total"}:
        sys.exit("usage: uv run python scripts/compare.py <run> <run> [<run> ...] [--plot] [--show] [--total]")
    files = [summary_file(run) for run in runs]
    same = compare(files)
    if flags & {"--plot", "--show"}:
        if "--show" not in flags:
            matplotlib.use("Agg")
        outfile = plot_file(files, "--total" in flags)
        plot(files, outfile, "--total" in flags)
        print(f"Wrote {outfile}")
        if "--show" in flags:
            import matplotlib.pyplot as plt
            plt.show()
    sys.exit(0 if same else 1)
