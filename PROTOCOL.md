# Benchmark protocol and paper evidence

**Target:** eight H100s, eight independent single-GPU replicas. The GPU count shortens
the experiment campaign; results are **per GPU**, never eight-GPU inference throughput.
Eight workers pull from a shared, longest-work-first queue. All arms of a comparison
keep the same UUID, including on resume. LongBench and RULER split by official task;
GSM8K (including B1), MATH-500, BBH and Spider split by request index, without
removing requests. The default five-stage queue has 959 GPU groups plus seven parity groups.
RULER assets are generated on a separate CPU pool. GPU workers pick ready groups
instead of blocking on data preparation. Scorers run on the CPU queue while GPU
workers take the next group. Coverage and paired accuracy
are computed across all shards; no aggregate across GPUs is called single-GPU tok/s.
`dispatch.json` exposes assigned fraction and idle tails; `jobs.csv` separates child
wall time, weight load, warmup, serving and prefill. `gpu-samples.csv` records device
busy percentage and resident memory every two seconds, including other processes.
On resume, `telemetry-history/` preserves the prior session's dispatch and samples.
Device-busy percentage is not SM occupancy. Identical request tapes are hard-linked
into each isolated child artifact directory. Additional GPUs can join on resume and
take unassigned groups; existing comparisons retain their UUIDs. Validated clean
quality shards restore request IDs and measurements on resume without repeating
dataset preparation or capacity searches. Pending scoring resumes independently.
Stage every weight revision and the HF/Triton cache on node-local SSD before timing.

## Primary-source crosswalk (2026-12-03)

| Source | What was measured | Corresponding measurements here | Not a reproduction of |
| --- | --- | --- | --- |
| [PackLoop, §5 and App. E](https://arxiv.org/html/2611.30205v1) | Identical fixed token sequences, greedy, 256/1,024/4,096 context and 128 outputs in the main Ouro grid; four GSM8K prompt sets per H100 point. Open loop uses 60 seconds of Poisson arrivals, GSM8K/MBPP/HumanEval, natural termination, median TPOT and mean E2E. | Greedy GSM8K replay curves at all three shapes for Ouro and the deep models, with four paired prompt slices; S07 is an additional deep-model arm. Stage 2's `short` mix has median TPOT, mean latency and a 32-slot arm wherever it fits. The MATH-500 sweep separately extends to 32K. | Authors' executable, original traces, oracle over published schedules or exact H100 arrival grid. GSM8K anchors use locally tokenized reference answers, not the authors' generated continuations. The online window is extended at low rates. |
| [LoopFill, §5 and App. A](https://arxiv.org/html/2611.19649v1) | BF16, L20X, continuous batching/chunked prefill, T=0 and T=1, 512/1,024 output caps. Reports decode acceleration, E2E output tok/s and tokens per loop-step budget. | Native Fill control, matched decode and E2E tok/s. Stage 3 includes all seven datasets, including BBH (6,511) and Spider dev (1,034). Spider is throughput-only. | Original L20X engine and exact published prompts, caps, schedules or decoding distributions. Offline replay uses cohorts, not continuous arrivals. |
| [LoopSpec, §6 and App. A/B](https://arxiv.org/html/2609.17184v1) | SGLang, RTX PRO 6000, BF16, batch one; greedy base models, reasoning greedy and T=1/top-p=.7; post-prefill wall speed and accepted length. | Full GSM8K free generation at B1 and T=1/top-p=.7 (`T1P07`), plus the full BBH set and Ouro MATH-500. Archives decode/E2E and accepted, drafted and commit-epoch counts. `loopspec_reference.py` launches the authors' four complete experiments separately. | The in-tree panels do not use SGLang/CUDA Graph, the original AIME/tasks, or the original benchmark-specific prompt and sampler settings. The separate author suite is not a matched head-to-head. |
| [FlyingStart, §5 and App. C](https://arxiv.org/html/2611.34492v1) | Adaptive exits and learned warm starts; Huginn plus three retrofits. Full 8-shot GSM8K and other math tasks; separate B1 WaveFront experiment and H100 throughput at about 850 prompt tokens and 64 output tokens. | Huginn and independent Raven-Llama, 8-shot GSM8K, same-weight paired quality and systems measurements, plus an 850×64 same-batch replay anchor. | Adaptive-exit compute/accuracy frontier, FlyingStart/WaveFront external arms, the same few-shot examples or pooled 5,078-problem math suite. |
| [ExactLoop, §4–5](https://arxiv.org/html/2611.05150v1) | Exactness grades, full GSM8K regression check; GH200 Poisson ShareGPT/Alpaca runs using reference answer lengths. Reports median E2E latency per generated token. | Optional `--exactloop-reference-dir` runs the reference-length anchor with matched request budgets and median E2E milliseconds/token. Full GSM8K free-generation sequence match and paired accuracy are separate from replay integrity. Native Huginn boundary layers already have their own KV banks. | Original ShareGPT/Alpaca sample IDs, GH200 engine, prefix caching or disaggregation. The original prompt tapes are not bundled. PlaneFuse is not an r0/r1 exact optimization. |

The named Native PackLoop and LoopFill arms are **in-tree schedule implementations**
with identical serving infrastructure. They are not the authors' executables or an
oracle over all modern baselines. Do not describe cross-paper speedups as direct wins.
PackLoop v1's Code Availability section promises a release; it does not provide its
benchmark runner. ExactLoop names `vllm-rlt@66920da` as its starting engine, not as
a complete release of the paper's modifications and request tapes.
The Spec-Bench turn count and LongBench task caps are taken from the pinned upstream
`question.jsonl` and `dataset2maxlen.json` recorded by `prepare_assets.py`.

## Decision rules and evidence

| Paper panel | Artifact | Reading rule |
| --- | --- | --- |
| Long-context scaling and memory | Stage 1 `jobs.csv`, `groups.csv`, `comparisons.csv` | Report actual clean CUDA OOM boundaries and best **tested** throughput separately. Full-token probes include prefill and decode; both fits and OOMs must be clean. Doubling and bisection assume fit is monotonic. Measured replays warm the target batch with up to 512 prompt tokens and four output tokens, outside timed service. This is batch warmup, not full-context warmup. |
| Dual speed anchors | Stage 1 `comparisons.csv` | Distinct AR, Fill and Pack denominators. Each pair uses identical whole cohorts: its request count is the smallest common multiple of the two batch sizes at least 24. Pairs with the same request count share jobs; co-prime batches can require a longer tape. Use `best-tested-throughput` and `same-batch` separately. Forced-output replay checks the transaction path; it does not establish identical free-generation distributions. |
| Confidence of main 4K/8K replay results | Stage 1 `groups.csv` | Fixed B1 and best-batch points are distinct. Three matched prompt slices for all three 4K/8K 384-output sampler points and selected ablations, including both narrow settings. Cohort SLO headlines use the median across matched repeats, not the fastest individual repeat. 95% paired median bootstrap intervals are descriptive at n=3. No independence claim if a tape reuses MATH-500 rows. |
| Mechanism | Stage 1 plus Stage 5 | Native Fill vs Unfused isolates compact layout, Unfused vs Fused isolates row fusion, Fused vs Narrow2 isolates tree size, Narrow2 vs Narrow1 isolates one vs two planes at the same tree, and Mid2 vs Fused isolates the boundary at fixed plane count and tree. At each profiled batch, compact arms share the fused schedule up to the captured block, then differ only in packing that block. Compare input hash, request-bound logical-query fingerprint, block index and layer count. Keep Native Fill's raw counters even if its independent schedule does not match the work. |
| Online latency and Goodput | Stage 2 `jobs.csv`, `groups.csv`, per-request traces | Decode interleaves one 512-token prefill chunk per turn. Sweep rate to observed overload, including a point near its onset. Every arm retunes all its candidate caps at each common rate. Report the selected policies on three held-out seeds and use common clean seeds and matching input hashes for pair differences. Goodput includes drain; a single-token completion has no TPOT wait. Offline cohort Goodput is separate. |
| Quality and Pareto | Stage 3 scores and deltas | Complete named dataset IDs. Free generation continuously refills slots released by shorter requests, rather than waiting for whole cohorts to finish. Generation OOM retries the same IDs at a lower batch. Binary tasks get McNemar; all score comparisons get paired bootstrap and one-sided 1/2/5 pp noninferiority sensitivity. Spec-Bench is performance-only: 480 conversations, 560 validated turns. RULER and LongBench use upstream task-specific caps and a task-macro score. Report full-suite tokens per GPU-second, serving time, EOS/cap rates and mean output separately from replay. |
| Cross-model boundary | Stages 3–4 | Four Ouro checkpoint/depth combinations: 512-token prompt with 2,048/4,096 outputs vs 4K/8K prompt with 128 outputs. Full S07 MATH-500 free generation at the four checkpoint/depth settings measures reasoning quality separately from forced-output replay. |

## Campaign size and offline/online decisions

- The full quality/performance matrix schedules 1,259,280 conversation turns across the
  seven checkpoint/depth settings, including the four Ouro MATH-500 panels,
  Spec-Bench second turns and the B1 anchor. This
  excludes probes and all other stages. It is not a short smoke test. Eight cards
  reduce elapsed time; neither duration nor utilization is inferred from GPU count.
- `PAPER_TABLES.md` maps every planned manuscript H100 table to generated CSVs and its
  comparison key. `--plan` shows the exact suite and arm coverage without a GPU.
- Online trials test B1–B4 where feasible, powers of two, the actual capacity ceiling,
  and the fastest measured batch and half that batch. Sweep upward to observed overload,
  and downward if the initial rate is already overloaded. Each arrival window is at
  least 60 s, extended to eight expected arrivals at low rates. Report each joint SLO
  on fresh arrival seeds, not the tuning peak.
  `online-same-load.csv` separates three matched clean seeds from incomplete pairs;
  if baseline Goodput is zero, use the absolute delta without a multiplier.
- The OOM frontier is uncapped. Throughput is sampled, not claimed globally optimal.
  Decode-selected and E2E-selected configurations are reported separately when they
  differ. No timing contaminated by another GPU process is used to select an offline
  headline point; missing clean evidence is not filled with a contaminated result.
- This covers the main systems-paper evidence categories: baseline speed and capacity,
  online SLO, quality, cross-family/loop-depth results and causal hardware attribution.
  A direct claim against an external engine still needs that engine on the same
  workload and hardware. A general near-lossless claim needs the full paired scores
  and a justified margin; non-significance or replay equality is not that evidence.
