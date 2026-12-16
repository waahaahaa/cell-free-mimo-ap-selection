# How ARIS was used in this study

Paper: *When a Better Rate Bound Gives a Lower Coherent Rate: Access Point Selection in Uplink Cell-Free Massive MIMO*

This is a retrospective record, not an automated execution log. The project used the [ARIS Codex skills](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96) with manual stage coordination. The initial draft used `experiment-plan`, `analyze-results` and `paper-write` as guidance. The revision continued from that draft rather than running `/research-pipeline` unattended.

## 1. Research question

For each user, select exactly B fixed access points. Does a one-for-one exchange that improves the use-and-then-forget bound also improve the coherent rate? The comparison, not the invention of a new rate formula or swap search, is the focus. See [the initial plan](plan.md).

## 1.5. Implementation and experiments

The [reproduction commands](README.md) run on a CPU. `study.py` explored layouts 0–199. The observed disagreement between metrics motivated Guard, which checks both the bound and a mean-power proxy. `guard.py` evaluated it on layouts 200–399. The proxy is not the simulated coherent rate.

## 2. Review and revision

Two rounds of separate Codex review sessions covered theory, numerical evidence, prior work and writing. Reviewers belonged to the same model family; this was not cross-model or external peer review. The revision also used the ARIS evidence checker.

- Corrected double rounding in the altitude comparison and rechecked the Screen/B8 table entry and the user example in layout 294.
- Added signal-to-noise sweeps, higher-precision fading estimates and small exhaustive comparisons (`sensitivity.py`). These reuse validation layouts and are not independent replication.
- Recorded the [supplementary protocol](RESEARCH_CONTRACT.md) before running layouts 400–599. `supplement.py` saves selections and paired intervals. `diagnostics.py` examines the reversal and a post hoc control.

## 3. Writing and verification

`figures.py` generates the plots and a LaTeX table fragment. The English paper was compiled separately with the CVPR 2026 template. The revision distinguishes exploratory and follow-up evidence, reports adverse outcomes and avoids claiming a practically important Guard advantage over Greedy. Network averages do not guarantee individual gains. The simulation assumes idealized channels, not field measurements.
