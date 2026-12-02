# Results and Discussion

We compared the original runner (A), which launches each pipeline in a separate process, with a shared Python Session (B), and Session execution with runtime CPU budgets of four (C4) and eight (C8). Pipelines remained sequential in all configurations; the runtime policy controlled supported operations within each pipeline. No legacy optimization rules were enabled.

All trajectories were complete: Spaceship Titanic contained 25 pipelines, NYC Housing and NYC Taxi 20 each, and House Price 19. NYC Taxi used a seeded sample of 60,000 rows before cleaning from the first 300,000 CSV rows (sampling fraction 0.2, seed 42), retaining five-fold cross-validation. Its historical larger-workload baseline was excluded.

| Task | A (s) | B (s) | C4 (s) | C8 (s) |
|---|---:|---:|---:|---:|
| Spaceship Titanic | 54.429 | 30.175 | **21.104** | 21.907 |
| NYC Housing | 531.701 | 387.937 | **373.195** | 378.165 |
| NYC Taxi, sampled | 1,717.234 | 1,690.927 | 578.292 | **385.546** |
| House Price | 357.932 | 350.665 | **327.874** | 335.364 |

Times are sums of recorded per-pipeline durations. Spaceship Titanic A is the mean of two runs (56.598 and 52.261 s); all other entries represent one run.

The following reductions separate the observed benefit of Session execution from the incremental effect of the runtime policy. Each reduction is calculated as (reference time minus configuration time) divided by reference time.

| Task | Session reduction, B vs A | Runtime reduction, C4 vs B | Runtime reduction, C8 vs B |
|---|---:|---:|---:|
| Spaceship Titanic | 44.6% | 30.1% | 27.4% |
| NYC Housing | 27.0% | 3.8% | 2.5% |
| NYC Taxi, sampled | 1.5% | 65.8% | 77.2% |
| House Price | 2.0% | 6.5% | 4.4% |

Session reuse provided the largest relative gains for Spaceship Titanic and NYC Housing. These results are consistent with reduced process startup and repeated import costs, although those components were not measured separately. Session execution does not currently cache feature results. Runtime parallelism provided the strongest gain for sampled NYC Taxi: C8 was approximately 4.39 times faster than B and reduced time by a further 33.3% relative to C4.

C4 was the fastest observed configuration for the other three tasks. C8 took 3.8%, 1.3%, and 2.3% longer than C4 for Spaceship Titanic, NYC Housing, and House Price, respectively. Increasing the CPU budget therefore did not consistently improve elapsed time. The best observed reductions relative to A were 61.2%, 29.8%, 77.5%, and 8.4% for the four tasks in table order.

Validation scores matched exactly across configurations for Spaceship Titanic, NYC Housing, and House Price. For NYC Taxi, two C8 scores differed by only 8.88e-16 in absolute value; all other scores matched exactly. These differences are consistent with floating-point rounding. Runtime logs confirmed effective budgets of four and eight, but do not measure actual CPU utilization.

The findings have four main limitations. First, configurations generally have only one observation, so small differences cannot establish a stable ranking or statistical significance. Second, some baseline and Session runs were collected on different dates without complete environment metadata, leaving potential effects from system load, caching, and environment changes. Third, B may already use library-level parallelism; C4 and C8 measure the combined effect of thread controls, backend choices, and instrumentation rather than a pure serial-to-parallel transition. Coverage is also partial: each NYC Taxi runtime run logged 50 unsupported TableVectorizer fit_transform events, and each House Price runtime run logged 22 unsupported custom trend-model fit events. Finally, recorded durations exclude some runner setup and rewriting work, and the sampled NYC Taxi results cannot establish full-dataset speedups.

Overall, the measurements support workload-dependent gains from both Session reuse and runtime parallelism. C4 was the best observed setting for three tasks, while C8 was substantially better for sampled NYC Taxi; neither budget was universally optimal.
