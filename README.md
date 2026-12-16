# Fixed-budget AP selection for uplink cell-free massive MIMO

[ARIS workflow and revision history](ARIS_WORKFLOW.md)

CPU simulation with Python 3.12. No GPU, external dataset or training is required. In a fresh virtual environment, run from this directory:

```sh
python -m pip install -r requirements.txt
python study.py
python guard.py
python supplement.py
python diagnostics.py
python sensitivity.py
python figures.py
```

The first script produces `results/users.csv` (103,200 rows) and `results/summary.csv`. The main setting is B4. `bound` is a per-user use-and-then-forget spectral efficiency. `instant` averages coherent spectral efficiency over 128 fading samples and is evaluated only for B4 in this stage. The other settings vary the association budget, altitude, or type and number of APs. `Small` includes exhaustive search. `half95` is the normal-approximation paired interval half-width versus Power, not an interval for the raw mean.

The second script evaluates a guarded exchange on fresh drops 200–399 and prints paired differences. `results/validation.csv` contains **network sums**, unlike `users.csv`. The guard was designed after observing drops 0–199. Do not pool these stages. To reproduce the validation table, take the mean of `bound` and `instant` and the sum of `changes` by method.

The third script evaluates drops 400–599. `results/supplement.csv` stores one record per case, layout, rule and user, including zero-based AP indices. `changed` compares unordered sets with Greedy. Power is a separate ranking, not a single swap. Screen requires both scores to improve but ranks by the statistical score. Proxy uses only the power ratio for its one exchange from Greedy. `results/paired.csv` reports network means, Guard minus comparator differences and paired percentile bootstrap intervals (seed 20261215, 5,000 replicates per case in sorted case order). Thin is an analytical expectation: multiply the Swap minus Greedy gain by the ratio of total Guard to Swap changes in the case. Recompute this ratio within every bootstrap replicate. No thinning randomness is simulated. Do not treat the four settings as independent samples.

`diagnostics.py` checks the validation reversal and the post hoc per-layout control LocalThin (5,000 bootstrap draws, seed 20261216). The final script regenerates three PDF figures and `matrix.tex`. Results are written next to the scripts. A local run requires no network once the dependencies are installed.

`sensitivity.py` generates `snr.csv`, `cases.csv` and `exact.csv` as retrospective checks on the validation layouts. A second estimator uses common gamma and exponential samples for each changed user, seed [71913,drop,user]. Unchanged users contribute zero difference. `validation_users.csv` contains the 128-draw rates, including a follow-up veto rule which accepts the best bound swap only if its mean-power score also improves. The high-precision result is not a new layout sample. The statistical significance of a very small Guard versus Greedy difference depends on fading precision.

Model: equal-power users, independent Rayleigh channels, perfect receiver CSI, fixed sites and ideal fronthaul. No claims of commercial throughput, per-AP capacity guarantees or flight optimization.

ARIS workflow: the original draft used `experiment-plan`, `analyze-results` and `paper-write` as guidance. See `plan.md` for the original comparison. The additional Guard test is a follow-up, not part of the initial plan. The revision adds a separate comparison protocol (`RESEARCH_CONTRACT.md`), Codex reviewer sessions and an ARIS evidence check. These are same-family checks, not external peer review.
