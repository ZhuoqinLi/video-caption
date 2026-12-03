# video-caption: PlaneFuse 8× H100 Benchmark Guide

On an eight-H100 Linux node with Python 3.11, a C++17 compiler, Git and a CUDA 12.8-compatible NVIDIA driver:

```bash
bash setup_h100.sh
bash run_h100_all.sh --gpus 0,1,2,3,4,5,6,7
cat results/FINAL_SCREENSHOT_REPORT.txt
```

Send back the screenshot, `results/h100_summary_dashboard.png`, `results/jobs.csv`,
`results/comparisons.csv`, `results/groups.csv`, `results/dispatch.json`,
`results/environment.json`, `results/campaign-plan.json`, `results/gpu-samples.csv`
and the `results/paper-tables/` directory.
Use `python3 run_h100.py --plan` to inspect the full workload without CUDA. The
completed run exports `results/paper-tables/` for all six planned H100 panels;
see `PAPER_TABLES.md` for the table-to-evidence mapping and coverage rules.
The default plan has 959 GPU groups plus seven model/depth parity groups, 672 capacity arms,
2,766 replay protocols before adaptive batch expansion, 162 online holdout cells and
1,259,280 planned full-suite generation turns.
Each GPU runs one job at a time. Models are replicated, not tensor-parallel; every
comparison group stays on one physical GPU UUID. Idle cards dynamically pull another
group, including from other stages. GSM8K, MATH-500, BBH, Spider, LongBench and RULER
are split across cards without sampling; all arms of each shard stay together.
A CPU pool prepares RULER while GPU workers run other ready groups.
Use `--gpus 0` for a single card. Put weights and
HF/Triton caches on node-local SSD rather than a shared filesystem when possible.
Rerun the same command to resume. Clean quality shards restore measurements for
aggregation and do not run the model again. Use `--stages 1,2,3,4,5` to select a stage subset.
Earlier worker and GPU telemetry is preserved in `results/telemetry-history/` on resume.
Use a different `--results` directory when changing code, hardware, or model assets.

## Smoke test and local weights

```bash
bash run_h100_all.sh --dry-run --gpus 0,1,2,3,4,5,6,7
cat results/dry-run/FINAL_SCREENSHOT_REPORT.txt
```

`--dry-run` uses short fixtures and can run on non-H100 NVIDIA GPUs. Its timings
and scores are not benchmark evidence. Use `--models` to select specific entries
from `models_config.py`. Pass `--huginn-path`, `--raven-path`, `--ouro-path` and
`--ouro-thinking-path` to use local checkpoints. `HF_ENDPOINT` selects a mirror.
For offline data preparation, pass `--asset-dir` with the prepared asset tree.
Formal stages 2–3 download official assets if they are missing. Run code-generation
scorers in an isolated account or disposable container without credentials.

To add the ExactLoop reference-length Poisson panels, pass `--exactloop-reference-dir DIR`.
Supply `sharegpt.jsonl` and `alpaca.jsonl` with string fields `prompt` and `answer`.
The runner hashes both inputs, selects eligible lengths (≤1,024 input / ≤256 output
tokens), and generates exactly the tokenized reference **length**, not its text.
These are workload-protocol anchors, not an execution of the external engine.

To reproduce the authors' LoopSpec benchmark in its separate environment, run
`python loopspec_reference.py --gpus 0,1,2,3,4,5,6,7` after the PlaneFuse campaign.
It uses the four complete upstream experiment files (math, thinking, code and BBH),
changing only the GPU list. It needs Linux, `uv`, Docker Compose and NVIDIA Container
Toolkit with CUDA 13.3 compatibility. Add `--plan-only` to inspect the configurations
without starting containers. Results stay in `assets/loopspec/results`; they are not
divided into PlaneFuse timing measured on different tapes or settings.

## What the numbers mean

| Stage | Measurement |
| --- | --- |
| 1 | Huginn T32/T64 and Raven T32, 1K–32K, 128/384 outputs; native AR/Fill/Pack and fused/narrow variants, plus GSM8K paper-shape anchors. Unfused isolates cross-depth row fusion. |
| 2 | Open-loop Poisson arrivals, short and long mixes, three samplers; at least 60 s, extended at low rates. Separate per-method peaks and matched same-rate holdouts. |
| 3 | Free-generation benchmark suites; paired score intervals and full-suite service rates. Spec-Bench reports all turns. Ouro has four full MATH-500 reasoning panels. |
| 4 | Ouro and Ouro-Thinking T4/T8 with protected prompt KV; long-generation and long-prompt comparisons. |
| 5 | Nsight Compute read-byte and L2 counters; absent tooling and counter permission denial are recorded separately. |

- The offline search doubles batch until a clean CUDA OOM, then binary-searches the
  boundary. It samples intermediate batches around throughput and SLO knees. The
  best tested throughput batch and the largest fitting batch can differ.
- Replay ratios use identical prompt hashes and full output token streams on the
  same GPU. Each pair uses the smallest common multiple of its two batches at
  least 24 requests, so neither arm has a tail batch. Pairs with equal tape size
  reuse the same jobs. Main 4K/8K anchors have three paired slices and keep
  same-batch separate from high-throughput comparisons.
- Joint Goodput is the number of requests meeting both SLOs divided by wall time.
  A one-token completion has no inter-token wait; it satisfies the TPOT component.
  At each common online comparison rate, every method retunes the same set of its
  tested concurrency policies before the held-out runs.
  Reported SLOs: TPOT/TTFT of 250 ms/10 s, 250 ms/15 s, and 300 ms/15 s.
- `G` is greedy; `S07` is temperature 0.7, top-p 0.7; `T1` is temperature 1.0,
  top-p 0.9. The separate B1 `T1P07` anchor is temperature 1.0, top-p 0.7.
- Every method uses request-local 512-token prefill chunks. Packed paths use the
  same host C++ rowpack backend. AR does not invoke speculative row packing.
  Setup sets `TORCH_CUDA_ARCH_LIST=9.0`; Triton attention compiles for the active GPU.
- Default assets pin the Huginn, Raven-Llama, Ouro and Ouro-Thinking revisions in
  `models_config.py`. `compact-early2` uses depths 4 and T as the two representatives.
  The full suites are GSM8K (1,319), MATH-500 (500), HumanEval+ (164), MBPP+ (378),
  Spec-Bench (480 conversations, 560 turns), BBH (6,511), Spider dev (1,034;
  throughput only), LongBench v1 (4,750) and RULER
  (13 × 500 per context length). The runner records asset hashes in the manifest.
- `CONTENDED` marks another resident CUDA process detected in the 2-second samples.
  `UNKNOWN` means process visibility was unavailable. Only `CLEAN` qualifies for
  headline paired ratios or a capacity OOM boundary.
- `planned-groups.json` records the planned campaign coverage; `dispatch.json` and
  `jobs.csv` distinguish worker occupancy, model load, warmup and serving time.
  `gpu-samples.csv` records observed device activity separately from worker occupancy.

See `PROTOCOL.md` for the paper-by-paper crosswalk, how to read the measurements, and
the limits of the in-tree baseline implementations.

This checkout is a review draft. See the smoke report and job logs for tested
coverage. Passing a fixture does not establish compatibility with every checkpoint
or full-suite protocol, nor does it measure H100 speedup.
