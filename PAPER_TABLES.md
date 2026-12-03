# H100 manuscript tables

The table IDs below define the H100 scope for the PlaneFuse paper. Run the default
campaign once, then use `results/paper-tables/` to fill the tables and draw the
curves. `python3 run_h100.py --plan` prints the actual workload contract without
loading weights or using a GPU. It lists the exact expected full-suite arms and
turn counts; `quality-coverage.csv` reconciles them against completed runs.
`panel-coverage.csv` tracks each planned capacity arm, replay contrast, online
holdout SLO and each same-load rate and hardware control. Replay coverage requires full batches on
both arms and the planned repetitions. A clean B1 OOM is capacity evidence, not a
missing run or a speed ratio. Counter permission denial stays distinct from missing data.

The default plan is 280 logical groups expanded to 959 GPU groups: 75 replay/scaling,
18 online, 800 quality shards, 60 Ouro scaling and six counter groups, plus seven parity groups.
That includes 672 capacity arms, 2,766 replay protocols (at least 6,453 paired repeat
slots if all arms fit, before expanding adaptive batch points), 162 online SLO holdout cells and 1,259,280
free-generation turns. Adaptive OOM and arrival-rate probes add jobs beyond these
counts; the plan does not impose an upper batch bound or a fixed arrival-rate grid.

| Panel | Evidence from the default run | How to fill it |
| --- | --- | --- |
| H1. Offline systems headline | `replay.csv`: `matched-b1`, `best-tested-throughput`, `best-tested-e2e` | Huginn T32/T64 and Raven T32. Report absolute tok/s and B, decode/E2E multipliers and peak memory with separate AR, Pack and Fill denominators. Use the same paired protocol on both sides, not separately selected unpaired maxima. Use fixed B1 as the single-request latency anchor, not as the denominator for a same-B claim at another B. |
| H2. Context and capacity frontier | `capacity.csv`, `replay.csv` `same-batch-scaling`, `replay-point-coverage.csv` and `jobs.csv` | 1K–32K, 128/384 output. Each boundary cites the fitting job and adjacent clean OOM job. At 4K/8K/16K S07 × 384 and the paper-shape anchors, plot the same-batch curves through the common fit boundary. B1 OOM has a capacity observation, not an invented speed ratio. Show memory at Max_B separately from matched replay memory. |
| H3. Serving at matched load | `online-trials.csv`, `online-slo.csv`, `online-same-load.csv`; `replay.csv` for offline `cohort-*` only | Short and long Poisson mixes, all three samplers. Use mean E2E and P50/P99 TTFT/TPOT for curves, and the three held-out SLOs for Goodput. Separate peak-at-own-rate scores, common-rate deltas, and cohort results. Use `MATCHED` same-load rows (complete cap tuning and three clean paired seeds). Report both caps and absolute Goodput; with a zero baseline, use the paired delta, not a ratio. |
| H4. Quality and speed trade-off | `quality.csv`, `quality-coverage.csv` | Full GSM8K, MATH-500, HumanEval+, MBPP+, BBH, RULER and LongBench; full Spec-Bench and Spider for throughput. Show scores, paired effect sizes, intervals, generated length, EOS/cap, serving rates and recurrent work per output. One arm's B1 OOM does not suppress complete scores for other arms. Single-plane narrow and greedy AR anchors cover the full math/code suites. |
| H5. Why the method works | `replay.csv` `same-batch-*` ablations, `quality-ablations.csv`, `hardware-counters.csv`, `hardware-comparisons.csv` | Separate compact layout (Fill→Unfused), row fusion (Unfused→Fused), tree (Fused→Narrow2), plane count (Narrow2→Narrow1), and early split vs midpoint at the same two-plane budget (`mid2`→Fused). Report physical rows and decode; use SM90 read-byte and L2 deltas only for matching logical work. Raw counters remain available when the measured blocks differ. |
| H6. Model/depth generality and boundary | Stage 1/3 rows by model and Stage 4 `replay.csv`/`capacity.csv` | Huginn T64 and Raven supply positive or negative cross-depth/family evidence. Ouro and Ouro-Thinking T4/T8 compare long generation with long protected prompts; full MATH-500 supplies quality and actual free-generation lengths. Report the actual boundary, not a pooled speedup. |

`replay.csv` preserves both arm job IDs and aggregates only within the same GPU,
shape, policy and evidence status. `quality.csv` reports per-GPU service rates by
summing serving seconds across shards, not eight-GPU throughput. Derive intervals
from the paired statistics, not from the difference between two independent CIs.

The default run covers all six panels without requiring the optional ExactLoop
inputs or the LoopSpec author container. The primary-source alignment and the
remaining protocol differences are in `PROTOCOL.md`. No default table claims an
author-engine head-to-head against PackLoop, LoopFill, LoopSpec, FlyingStart or
ExactLoop. A claim about beating any original engine needs a separate same-workload
comparison. This campaign studies a fixed two-plane placement, not an optimizer
over all possible splits. A dry run cannot populate the paper with H100 numbers.

For H5, `hardware-comparisons.csv` names Native Fill and Unfused separately and
links directly to both capture jobs. `MISMATCHED_WORK` and `PARTIAL_COUNTERS` are
not complete attribution. Read the raw counters independently when the same-work
check fails. The hardware window is not an end-to-end replay or speed ratio.

Rebuild the tables from archived CSVs with `python3 paper_tables.py results`.
Permission denial, contention and incomplete panels remain explicit; they do not
block the remaining measurements. After enabling counter access, resume the same
run to retry Nsight without rerunning completed clean jobs. No peak budget or sampling limit is imposed by
the export, and no missing measurement is replaced with zero.
