import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from math import lcm
from pathlib import Path
from random import Random
from statistics import median
from threading import Event, Lock, Thread
from time import perf_counter

from dispatch import archive_telemetry, dispatch, gpu_telemetry, save_json
from models_config import DEEP, METHODS, MODELS, OURO, asset_arguments, model_paths, model_revision
from workloads import COUNTS, ICML6H_PER_TASK, LONGBENCH, PERFORMANCE_ONLY, RULER, quality, quality_shards, read_jsonl, reference_requests, render, ruler_task, synthetic, tokenizer, user, warm_tokenizer_import


ROOT = Path(__file__).resolve().parent
SEED = 20261203
FP = ('native-pack', 'fused', 'narrow2')
SWEEP = tuple(name for name in METHODS if name != 'unfused')
QUALITY_ANCHORS = ('gsm8k', 'math500', 'humaneval', 'mbpp')
METRICS = 'dram__bytes_read.sum,lts__t_sectors_op_read.sum,lts__t_sector_op_read_hit_rate.pct,gpu__time_duration.sum'
SLO_FIELDS = ('goodput_250_10', 'goodput_250_15', 'goodput_300_15')
HOLDOUT_SEEDS = tuple(SEED + salt for salt in (1, 2, 3))
ONLINE_WINDOW = 60.
ONLINE_EXPECTED_ARRIVALS = 8


def same_load_pair(baseline, target, field):
    shared = sorted(baseline.keys() & target.keys())
    matching = [seed for seed in shared if baseline[seed]['input_hash'] == target[seed]['input_hash']]
    status = ('INPUT_HASH_MISMATCH' if matching != shared else
              'MATCHED' if set(matching) == set(HOLDOUT_SEEDS) else
              'PARTIAL' if matching else 'MISSING')
    left = [baseline[seed][field] for seed in matching]
    right = [target[seed][field] for seed in matching]
    return dict(status=status, matched_seeds=len(matching), seeds=','.join(map(str, matching)),
                baseline_req_min=median(left) if left else None,
                target_req_min=median(right) if right else None,
                delta_req_min=median([after - before for before, after in zip(left, right)]) if left else None,
                goodput_x=median([after / before for before, after in zip(left, right)]) if left and all(left) else None,
                baseline_jobs=','.join(baseline[seed]['job'] for seed in matching),
                target_jobs=','.join(target[seed]['job'] for seed in matching))


def quality_group(model, dataset, context, sampler, shard):
    suite = f'{model}-{dataset}-{context}-{sampler}'
    suffix = hashlib.sha256(json.dumps(shard).encode()).hexdigest()[:8] if shard else ''
    return suite, f'{suite}-{suffix}' if suffix else suite


def quality_methods(model, dataset, sampler, profile='full'):
    if model not in DEEP or dataset not in QUALITY_ANCHORS:
        return FP
    if profile == 'icml-6h' and model != 'huginn-t32':
        return FP
    return (*FP, 'narrow1', *(('mid2',) if dataset in ('gsm8k', 'math500') else ()),
            *(('native-ar',) if sampler == 'G' else ()))


def quality_count(dataset, dry=False, profile='full'):
    if dry:
        return 2
    if dataset == 'ruler':
        return (ICML6H_PER_TASK['ruler'] if profile == 'icml-6h' else 500) * len(RULER)
    if dataset == 'longbench':
        return ICML6H_PER_TASK['longbench'] * len(LONGBENCH) if profile == 'icml-6h' else 4750
    return COUNTS[dataset]


def quality_turns(dataset, dry=False, profile='full'):
    return (4 if dry else 560) if dataset == 'specbench' else quality_count(dataset, dry, profile=profile)


def scale_registry(stage, model, context, tokens, sampler, source='math500', *, dry=False):
    group = f'{model}-{context}x{tokens}-{sampler}'
    if source == 'gsm8k':
        return group + '-gsm8k-anchor', ('native-ar', 'native-fill', 'native-pack', 'fused')
    methods = SWEEP if stage == 1 else ('native-ar', 'native-fill', 'native-pack', 'fused')
    if stage == 1 and (dry or sampler == 'S07' and context in (4096, 8192, 16384)):
        methods = (*methods, 'unfused')
    if stage == 1 and (dry or sampler == 'S07' and context in (4096, 8192) and tokens == 384):
        methods = (*methods, 'mid2')
    return group, methods


def paired_ratio_interval(values, draws=2000):
    rng = Random(SEED)
    samples = sorted(median(rng.choices(values, k=len(values))) for _ in range(draws))
    return median(values), samples[draws // 40], samples[-draws // 40 - 1]


def scaling_curve(stage, context, tokens, sampler, source, dry):
    return source == 'gsm8k' or (stage == 1 and source == 'math500' and (dry or (
        sampler == 'S07' and context in (4096, 8192, 16384) and tokens == 384)))


def scale_repeats(stage, context, tokens, sampler, source, dry, profile='full'):
    if dry or profile == 'icml-6h':
        return 1
    if source == 'gsm8k':
        return 4
    return 3 if scaling_curve(stage, context, tokens, sampler, source, dry) or (
        stage == 1 and context in (4096, 8192) and tokens == 384) else 1


def replay_protocols(stage, context, tokens, sampler, source, methods, dry=False):
    paper_anchor = source == 'gsm8k'
    cohort_slo = stage == 1 and context in (4096, 8192) and tokens == 384
    boundary_anchor = cohort_slo and sampler == 'S07'
    for method in ('fused', 'narrow2', 'narrow1'):
        for base in ('native-ar', 'native-fill', 'native-pack'):
            if base not in methods or method not in methods:
                continue
            yield base, method, 'best-tested-throughput'
            if not dry:
                yield base, method, 'best-tested-e2e'
            if paper_anchor or stage == 1 and (context in (4096, 8192) or dry):
                yield base, method, 'matched-b1'
            if stage == 1 and method == 'fused':
                yield base, method, 'same-batch'
            if method == 'fused' and scaling_curve(stage, context, tokens, sampler, source, dry):
                yield base, method, 'same-batch-scaling'
            if cohort_slo:
                for field in SLO_FIELDS:
                    yield base, method, 'cohort-' + field
    if 'unfused' in methods:
        yield 'unfused', 'fused', 'same-batch-fusion'
    if 'mid2' in methods:
        yield 'mid2', 'fused', 'same-batch-plane-boundary'
    if boundary_anchor:
        yield 'native-fill', 'unfused', 'same-batch-layout'
        yield 'fused', 'narrow2', 'same-batch-tree'
        yield 'fused', 'narrow1', 'same-batch-tree-and-layout'
        yield 'narrow2', 'narrow1', 'same-batch-narrow-layout'


def replay_points(protocol, baseline, target):
    shared = min(baseline[1], target[1])
    if not shared:
        return ()
    if protocol == 'matched-b1':
        return ((1, 1),)
    if protocol == 'same-batch-scaling':
        boundary = min(baseline[0], target[0])
        tested = set(baseline[2]) | set(target[2]) | {1, boundary}
        return tuple((batch, batch) for batch in sorted(tested) if 1 <= batch <= boundary)
    if protocol == 'same-batch-fusion':
        shared = min(baseline[0], target[1])
        return tuple((batch, batch) for batch in sorted({max(1, shared // 2), shared}))
    if protocol.startswith('same-batch'):
        return ((shared, shared),)
    if protocol == 'best-tested-throughput':
        return ((baseline[1], target[1]),)
    field = 'e2e_tok_s' if protocol == 'best-tested-e2e' else protocol.removeprefix('cohort-')
    return (tuple(max(arm[2], key=lambda batch: (arm[2][batch][field], -batch)) for arm in (baseline, target)),)


def cuda_devices(selected):
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,driver_version',
                                    '--format=csv,noheader,nounits'], text=True)
    rows = {row[0]: dict(zip(('index', 'uuid', 'name', 'mib', 'driver'), row))
            for row in ([value.strip() for value in row] for row in csv.reader(text.splitlines()))}
    if not selected or len(set(selected)) != len(selected) or any(index not in rows for index in selected):
        raise ValueError(f'GPU selection {selected} does not match visible inventory {list(rows)}')
    return [rows[index] for index in selected]


def discover(probe, tolerance=1, refine=True, start=1):
    success, boundary = 0, max(1, start)
    good = {}

    def attempt(batch):
        row = probe(batch)
        if row['status'] == 'OK' and row.get('competition') == 'CLEAN':
            good[batch] = row
            return True
        if row['status'] == 'OOM' and row.get('competition') == 'CLEAN':
            return False
        raise RuntimeError(f'B{batch} is not a capacity observation: {row["status"]}/{row.get("competition")}')

    if boundary > 1:
        if attempt(boundary):
            success, boundary = boundary, boundary * 2
        else:
            boundary = 1
    while attempt(boundary):
        success, boundary = boundary, boundary * 2
    if not refine:
        return success, good
    while boundary - success > tolerance:
        middle = (success + boundary) // 2
        if attempt(middle):
            success = middle
        else:
            boundary = middle
    return success, good


def cohort_size(batch_sizes, dry=False):
    multiple = lcm(*batch_sizes)
    return ((1 if dry else 23) // multiple + 1) * multiple


def complete_suite(shards):
    ids = set()
    for requested in shards:
        shard = set(requested)
        if len(shard) != len(requested) or not ids.isdisjoint(shard):
            raise ValueError('Duplicate evaluation IDs across suite shards')
        ids.update(shard)
    return ids


def refinement_points(good, maximum, fields):
    sizes = sorted(good)
    points = set()
    for field in fields:
        best = max(sizes, key=lambda size: (good[size][field], -size))
        index = sizes.index(best)
        neighbors = sizes[max(0, index - 1):index + 2]
        points.update((left + right) // 2 for left, right in zip(neighbors, neighbors[1:]))
        points.update((best - 1, best + 1))
    return sorted(batch for batch in points - good.keys() if 1 <= batch <= maximum)


def poisson(count, rate, seed):
    rng = Random(seed)
    current = 0.
    for _ in range(count):
        current += rng.expovariate(rate)
        yield current


def poisson_window(seconds, rate, seed):
    rng = Random(seed)
    arrival = 0.
    while True:
        arrival += rng.expovariate(rate)
        if arrival >= seconds:
            return
        yield arrival


def process_snapshot(uuid):
    result = subprocess.run(['nvidia-smi', '-i', uuid, '--query-compute-apps=pid,used_memory',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
    if result.returncode:
        return None
    return {int(fields[0]): fields[1].strip() for fields in csv.reader(result.stdout.splitlines())
            if len(fields) >= 2 and fields[0].strip().isdigit()}


def monitor_job(gpu, command, environment, home, output):
    samples = []
    done = Event()

    def sample():
        try:
            samples.append(process_snapshot(gpu['uuid']))
        except (OSError, subprocess.TimeoutExpired):
            samples.append(None)

    def poll():
        while not done.wait(2):
            sample()

    sample()
    started = perf_counter()
    child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT)
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        status = child.wait()
    finally:
        elapsed = perf_counter() - started
        done.set()
        thread.join()
    worker_pid_file = home / 'worker.pid'
    own = {child.pid}
    if worker_pid_file.exists():
        own.update(map(int, worker_pid_file.read_text().split()))
    sample()
    (home / 'gpu-processes.json').write_text(json.dumps(dict(own=sorted(own), samples=samples), indent=2))
    if any(set(snapshot) - own for snapshot in samples if snapshot is not None):
        state = 'CONTENDED'
    elif any(snapshot is None for snapshot in samples):
        state = 'UNKNOWN'
    else:
        state = 'CLEAN'
    return status, state, elapsed


class Runner:
    def __init__(self, args, devices, paths):
        self.args, self.devices, self.paths = args, devices, paths
        self.output = Path(args.results).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.jobs = self.output / 'jobs'
        self.jobs.mkdir(exist_ok=True)
        self.inputs = self.output / 'inputs'
        self.inputs.mkdir(exist_ok=True)
        self.revisions = {model: model_revision(model, path) for model, path in paths.items()}
        self.lock = Lock()
        self.stage3_lock = Lock()
        self.stage3_batches = {}
        self.stage3_locks = {}
        self.environment = dict(os.environ, PLANEFUSE_CPP_ROWPACK='1', OMP_NUM_THREADS='1',
                                MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        self.results = self.output / 'jobs.csv'
        self.pairs = self.output / 'comparisons.csv'
        self.replay_plan = self.output / 'replay-operating-points.csv'
        self.summary = self.output / 'groups.csv'
        self.online_pairs = self.output / 'online-pairs.csv'
        self.emitted = {}
        self.counter_access = {}
        runtime = ('run_h100', 'dispatch', 'worker', 'models_config', 'workloads', 'scoring', 'prepare_assets', 'check_env')
        sources = [ROOT / f'{name}.py' for name in runtime] + sorted((ROOT / 'engine').glob('*.py'))
        sources.append(ROOT / 'engine/planefuse_rowpack.cpp')
        self.code_id = hashlib.sha256(b''.join(path.read_bytes() for path in sources)).hexdigest()[:16]

    def emit(self, path, row):
        with self.lock:
            serialized = tuple(str(value) if value is not None else '' for value in row.values())
            if path not in self.emitted:
                self.emitted[path] = set()
                if path.exists():
                    with path.open(newline='') as previous:
                        reader = csv.reader(previous)
                        if next(reader, None) != list(row):
                            raise RuntimeError(f'CSV schema changed; use a new --results directory: {path}')
                        self.emitted[path].update(map(tuple, reader))
            if serialized in self.emitted[path]:
                return
            with path.open('a') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if not handle.tell():
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
            self.emitted[path].add(serialized)

    def revision(self, model):
        return self.revisions[model]

    def tape(self, model, context, tokens, count, offset=0, source='math500'):
        return list(synthetic(self.paths[model], self.revision(model), context, tokens, count,
                              dry=self.args.dry_run, assets=self.args.asset_dir, offset=offset, source=source))

    def store_input(self, signature, payload, destination):
        shared = self.inputs / f'{signature}.jsonl'
        with self.lock:
            if not shared.exists():
                temporary = shared.with_suffix('.tmp')
                temporary.write_text(payload, encoding='utf-8')
                temporary.replace(shared)
            if not destination.exists():
                os.link(shared, destination)

    def launch(self, gpu, stage, group, model, method, batch, sampler, tokens, entries, *, replay=False,
               online=False, repeat='main', ncu=False, cpp=True, oom_probe=False, arrival_window=None,
               reference_length=False, budget_tokens=None):
        payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in entries)
        signature = hashlib.sha256(payload.encode()).hexdigest()
        job = dict(stage=stage, group=group, model=model, method=method, batch=batch, sampler=sampler,
                   tokens=tokens, requests=len(entries), replay=replay, online=online, repeat=repeat,
                   path=self.paths[model], revision=self.revision(model), seed=SEED, gpu_uuid=gpu['uuid'],
                   input_hash=signature, code=self.code_id, ncu=ncu, cpp=cpp, oom_probe=oom_probe,
                   arrival_window=arrival_window, reference_length=reference_length, prefill_quantum=1 if online else 8)
        if budget_tokens is not None and budget_tokens != tokens:
            job['budget_tokens'] = budget_tokens
        key = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:20]
        home = self.jobs / key
        home.mkdir(exist_ok=True)
        result = home / 'result.json'
        persisted = home / 'run.json'
        if persisted.exists():
            row = json.loads(persisted.read_text())
            if (row['competition'] == 'CLEAN' and row['status'] in ('OK', 'OOM')) or (
                    self.args.dry_run and (row['status'] == 'OK' or oom_probe and row['status'] == 'OOM')):
                return row
        job['input'] = str(home / 'inputs.jsonl')
        self.store_input(signature, payload, home / 'inputs.jsonl')
        metadata = home / 'job.json'
        metadata.write_text(json.dumps(job, indent=2) + '\n')
        result.unlink(missing_ok=True)
        (home / 'scores.json').unlink(missing_ok=True)
        environment = self.environment | dict(CUDA_VISIBLE_DEVICES=gpu['uuid'], PLANEFUSE_CPP_ROWPACK='1' if cpp else '0')
        command = [sys.executable, '-u', str(ROOT / 'worker.py'), str(metadata), str(result)]
        print(f'S{stage} GPU{gpu["index"]} {group} {method} B{batch} {repeat}', flush=True)
        (home / 'worker.pid').unlink(missing_ok=True)
        binary = shutil.which('ncu') if ncu else None
        if ncu and not binary:
            exit_status, competition, stdout, wall_s = 127, 'UNKNOWN', '', 0.
        else:
            if binary:
                (home / 'ncu.csv').unlink(missing_ok=True)
                command = [binary, '--profile-from-start', 'off', '--target-processes', 'all', '--csv',
                           '--kernel-name', 'regex:row_attention', '--page', 'raw', '--print-units', 'base',
                           '--log-file', str(home / 'ncu.csv'), '--metrics', METRICS, *command]
            with (home / 'stdout.log').open('w') as output:
                exit_status, competition, wall_s = monitor_job(gpu, command, environment, home, output)
            stdout = (home / 'stdout.log').read_text(errors='replace')
        profiler = home / 'ncu.csv'
        profiler_log = profiler.read_text(errors='replace') if profiler.exists() else ''
        if ncu and ('ERR_NVGPUCTRPERM' in stdout or 'ERR_NVGPUCTRPERM' in profiler_log):
            metrics = {'status': 'NCU_SKIPPED_NO_PERM'}
        elif ncu and exit_status == 127:
            metrics = {'status': 'NCU_NOT_INSTALLED'}
        elif exit_status or not result.exists():
            metrics = dict(status='ERROR', error=stdout[-1200:])
        else:
            metrics = json.loads(result.read_text())
        if ncu and metrics['status'] == 'OK':
            metrics['ncu_metrics'] = read_ncu(profiler_log)
            if metrics['ncu_metrics'].get('kernel_count') != metrics['profile_layers']:
                metrics['status'] = 'ERROR'
                metrics['error'] = 'Nsight output does not cover all recurrent attention layers'
            else:
                metrics['ncu_metrics'].update(query_rows=metrics['profile_query_rows'],
                                              recurrent_block=metrics['profile_block'],
                                              physical_rows=metrics['physical_core_rows'],
                                              work_hash=metrics['profile_work_hash'])
        row = dict(job=key, stage=stage, gpu=gpu['index'], gpu_uuid=gpu['uuid'], group=group, model=model, method=method,
                   batch=batch, sampler=sampler, tokens=tokens, requests=len(entries), repeat=repeat, input_hash=signature,
                   status=metrics['status'], competition=competition, replay=metrics.get('replay', 'N/A'),
                   decode_tok_s=metrics.get('decode_confirmed_tokens_s'), e2e_req_min=metrics.get('e2e_req_min'),
                   e2e_tok_s=metrics.get('e2e_confirmed_tokens_s'), output_tokens=metrics.get('confirmed'),
                   ttft_p50_ms=metrics.get('p50_ttft_ms'), tpot_p50_ms=metrics.get('p50_tpot_ms'),
                   e2e_per_token_p50_ms=metrics.get('p50_e2e_ms_per_token'),
                   elapsed_s=metrics.get('elapsed_s'), child_wall_s=wall_s, mean_latency_s=metrics.get('mean_request_s'),
                   model_load_s=metrics.get('model_load_s'), warmup_s=metrics.get('warmup_s'),
                   prefill_s=metrics.get('prefill_s'),
                   drafted=metrics.get('drafted'), accepted=metrics.get('accepted'),
                   commit_epochs=metrics.get('epochs'), recurrent_cells=metrics.get('recurrent_cells'),
                   ttft_p99_ms=metrics.get('p99_ttft_ms'), tpot_p99_ms=metrics.get('p99_tpot_ms'),
                   goodput_250_10=metrics.get('goodput_250_10'), goodput_250_15=metrics.get('goodput_250_15'),
                   goodput_300_15=metrics.get('goodput_300_15'), allocated_gb=metrics.get('peak_allocated_gb'),
                   reserved_gb=metrics.get('peak_reserved_gb'), rows=metrics.get('physical_core_rows'),
                   advances=metrics.get('engine_advances'), eos_rate=metrics.get('eos_rate'),
                   mean_output=metrics.get('mean_output'), ncu_metrics=metrics.get('ncu_metrics'), artifact=str(home),
                   arrival_window_s=arrival_window)
        self.emit(self.results, row)
        (home / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        temporary = persisted.with_suffix('.tmp')
        temporary.write_text(json.dumps(row, indent=2) + '\n')
        temporary.replace(persisted)
        print(f'  {row["status"]} {competition} REPLAY={row["replay"]} {row["decode_tok_s"] or 0:.2f} tok/s', flush=True)
        if row['status'] == 'ERROR':
            raise RuntimeError(f'{home}: {metrics.get("error", "unknown error")}')
        return row

    def paired(self, name, stage, baseline, target, protocol):
        if baseline['status'] != 'OK' or target['status'] != 'OK':
            return
        keys = ('gpu_uuid', 'input_hash', 'model', 'sampler', 'tokens', 'requests')
        if any(baseline[key] != target[key] for key in keys):
            raise ValueError('Invalid pairing: different UUID or request tape')
        if baseline['replay'] != 'PASS' or target['replay'] != 'PASS':
            raise ValueError('Cannot compute replay multiplier without verification')
        def ratio(field):
            return target[field] / baseline[field] if baseline[field] and target[field] is not None else None

        self.emit(self.pairs, dict(stage=stage, group=name, protocol=protocol, repeat=baseline['repeat'],
                                   gpu_uuid=target['gpu_uuid'], model=target['model'],
                                   sampler=target['sampler'], baseline=baseline['method'], target=target['method'],
                                   baseline_batch=baseline['batch'], target_batch=target['batch'], requests=target['requests'],
                                   tokens_per_request=target['tokens'], competition=('CLEAN' if baseline['competition'] == target['competition'] == 'CLEAN' else 'CHECK'),
                                   decode_x=ratio('decode_tok_s'), e2e_x=ratio('e2e_req_min'), memory_x=ratio('allocated_gb'),
                                   physical_row_x=ratio('rows'), gp_250_10_x=ratio('goodput_250_10'),
                                   gp_250_15_x=ratio('goodput_250_15'), gp_300_15_x=ratio('goodput_300_15'),
                                   baseline_job=baseline['job'], target_job=target['job']))
        return dict(decode_x=ratio('decode_tok_s'), e2e_x=ratio('e2e_req_min'),
                    **{field + '_x': ratio(field) for field in SLO_FIELDS})

    def scale(self, gpu, stage, model, context, tokens, sampler, source='math500'):
        group, methods = scale_registry(stage, model, context, tokens, sampler, source, dry=self.args.dry_run)
        result = {}
        cohort_slo = stage == 1 and context in (4096, 8192) and tokens == 384
        fields = ('decode_tok_s', 'e2e_tok_s', *(SLO_FIELDS if cohort_slo else ()))
        profile = getattr(self.args, 'profile', 'full')
        probe_tokens = min(tokens, 16) if profile == 'icml-6h' and not self.args.dry_run else tokens
        issues = []
        for method in methods:
            def run_batch(batch, repeat='capacity'):
                step_tokens = probe_tokens if repeat == 'capacity' else tokens
                entries = self.tape(model, context, step_tokens, batch, source=source)
                kwargs = {'budget_tokens': tokens} if step_tokens != tokens else {}
                return self.launch(gpu, stage, group, model, method, batch, sampler, step_tokens, entries,
                                   replay=True, repeat=repeat, **kwargs)

            try:
                if self.args.dry_run:
                    good = {batch: row for batch in (1, 2) if (row := run_batch(batch))['status'] == 'OK'}
                    maximum = max(good, default=0)
                elif profile == 'icml-6h':
                    donor = ('fused' if method in ('unfused', 'narrow2', 'mid2') else
                             'native-fill' if method == 'native-pack' else None)
                    if donor and donor in result and result[donor][0] > 0:
                        batch = result[donor][0]
                        good = {}
                        while batch >= 1:
                            row = run_batch(batch)
                            if row['status'] == 'OK' and row.get('competition') == 'CLEAN':
                                good[batch] = row
                                break
                            if row['status'] != 'OOM':
                                raise RuntimeError(f'B{batch} is not a capacity observation: {row["status"]}/{row.get("competition")}')
                            batch //= 2
                        maximum = max(good, default=0)
                    else:
                        start = result['fused'][0] if method == 'narrow1' and 'fused' in result and result['fused'][0] > 0 else 1
                        maximum, good = discover(run_batch, refine=False, start=start)
                else:
                    maximum, good = discover(run_batch)
            except RuntimeError as error:
                issues.append(f'{method}: {error}')
                continue
            if good and not self.args.dry_run and getattr(self.args, 'profile', 'full') != 'icml-6h':
                for batch in refinement_points(good, maximum, fields):
                    try:
                        row = run_batch(batch, 'refinement')
                        if row['status'] == 'OK':
                            good[batch] = row
                    except RuntimeError as error:
                        issues.append(f'{method} refinement B{batch}: {error}')
            if not self.args.dry_run:
                good = {batch: row for batch, row in good.items() if row['competition'] == 'CLEAN'}
            if getattr(self.args, 'profile', 'full') == 'icml-6h' and good:
                def smooth(value):
                    if value % 4 == 0:
                        return True
                    while value % 2 == 0:
                        value //= 2
                    return value in (1, 3)
                smooth_good = {batch: row for batch, row in good.items() if smooth(batch)}
                if smooth_good:
                    good = smooth_good
            fastest = max(good, key=lambda batch: good[batch]['decode_tok_s']) if good else 0
            result[method] = (maximum, fastest, good)
            self.emit(self.summary, dict(stage=stage, group=group, model=model, gpu_uuid=gpu['uuid'], metric='max_b_dry_lower_bound' if self.args.dry_run else 'max_b',
                                         method=method, value=maximum, notes=f'best_tested_decode_batch={fastest}'))

        repeats = scale_repeats(stage, context, tokens, sampler, source, self.args.dry_run,
                                getattr(self.args, 'profile', 'full'))
        pairs = defaultdict(list)
        for base, method, protocol in replay_protocols(stage, context, tokens, sampler, source, methods, self.args.dry_run):
            if base in result and method in result:
                for left, right in replay_points(protocol, result[base], result[method]):
                    count = cohort_size((left, right), self.args.dry_run)
                    pairs[count].append((base, method, left, right, protocol))
                    self.emit(self.replay_plan, dict(stage=stage, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                    sampler=sampler, protocol=protocol, baseline=base, target=method,
                                                    baseline_batch=left, target_batch=right, requests=count,
                                                    tokens_per_request=tokens, expected_repeats=repeats))
        for count, comparisons in sorted(pairs.items()):
            samples_by_pair = defaultdict(list)
            for repeat in range(repeats):
                tape = self.tape(model, context, tokens, count, offset=count * repeat, source=source)
                measured = {}
                for comparison in comparisons:
                    base, method, left, right, protocol = comparison
                    arms = [(base, left), (method, right)]
                    for arm, batch in arms[::(-1 if repeat % 2 else 1)]:
                        key = arm, batch
                        if key not in measured:
                            try:
                                measured[key] = self.launch(gpu, stage, group, model, arm, batch, sampler, tokens, tape,
                                                            replay=True, repeat=f'matched-{repeat + 1}')
                            except RuntimeError as error:
                                measured[key] = None
                                issues.append(f'{arm} paired B{batch}/{count} repeat {repeat + 1}: {error}')
                    baseline, target = (measured[key] for key in arms)
                    if baseline is None or target is None:
                        continue
                    ratios = self.paired(group, stage, baseline, target, protocol)
                    if ratios and baseline['competition'] == target['competition'] == 'CLEAN':
                        samples_by_pair[comparison].append(ratios)
            for (base, method, left, right, protocol), samples in samples_by_pair.items():
                if len(samples) == repeats and repeats > 1:
                    for metric in samples[0]:
                        values = [row[metric] for row in samples if row[metric] is not None]
                        if len(values) != repeats:
                            continue
                        point, lower, upper = paired_ratio_interval(values)
                        self.emit(self.summary, dict(stage=stage, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                     metric=metric, method=method, value=point,
                                                     notes=f'{protocol}: {base} B{left}->B{right}; n={repeats}; CI95=[{lower:.4f},{upper:.4f}]'))
        if issues:
            raise RuntimeError('; '.join(issues))

    def online(self, gpu, model, sampler, workload):
        path, revision = self.paths[model], self.revision(model)
        group = f'{model}-poisson-{workload}-{sampler}'
        sources = [('gsm8k', 4096), ('humaneval', 4096), ('mbpp', 4096)]
        if workload == 'long-mix':
            sources.extend((('longbench', 4096), ('longbench', 8192)))
        pool = [quality(task, path, revision, self.args.asset_dir, context, self.args.dry_run)
                for task, context in sources]
        if not self.args.dry_run:
            for index, dataset in enumerate(pool):
                Random(SEED + index).shuffle(dataset)
        tokens = 4 if self.args.dry_run else 1024
        longest = [max((row for dataset in pool for row in dataset), key=lambda row: len(row['token_ids']))]
        policies, issues = {}, []
        for method in FP:
            try:
                policies[method] = self.capacity(gpu, 2, group, model, method, tokens, sampler, longest,
                                                 limit_to_requests=False, online_policies=True)
            except RuntimeError as error:
                issues.append(f'{method} capacity: {error}')
        peaks = {method: {} for method in policies}
        observations = defaultdict(dict)
        rate = 4. if self.args.dry_run else .25
        initial_rate = rate

        profile = getattr(self.args, 'profile', 'full')
        online_window = 30. if profile == 'icml-6h' else ONLINE_WINDOW
        expected_arrivals = 4 if profile == 'icml-6h' else ONLINE_EXPECTED_ARRIVALS

        def trial(method, cap, rate, seed=SEED):
            window = None if self.args.dry_run else max(online_window, expected_arrivals / rate)
            arrivals = poisson(8, rate, seed) if self.args.dry_run else poisson_window(window, rate, seed)
            entries = []
            for index, when in enumerate(arrivals):
                dataset = pool[index % len(pool)]
                row = dataset[(index // len(pool)) % len(dataset)]
                entries.append(dict(row, id=f'poisson/{index}/{row["id"]}', arrival_s=when))
            result = self.launch(gpu, 2, group, model, method, min(cap, len(entries)), sampler, tokens, entries,
                                 online=True, repeat=f'lambda-{rate:.8g}-seed{seed}-cap{cap}', arrival_window=window)
            if result['status'] != 'OK':
                raise RuntimeError(f'Open-loop failure at {rate:g} req/s: {result["status"]}')
            times = {row['id']: row['latency_s'] for row in read_jsonl(Path(result['artifact']) / 'result.jsonl')}
            quarter = max(1, len(entries) // 4)
            head = [times[row['id']] for row in entries[:quarter]]
            tail = [times[row['id']] for row in entries[-quarter:]]
            horizon = window or entries[-1]['arrival_s']
            drain = max(0., max(row['arrival_s'] + times[row['id']] for row in entries) - horizon)
            offered = sum(row['arrival_s'] + times[row['id']] <= horizon for row in entries)
            overloaded = sum(tail) > 2 * sum(head) and drain > .2 * horizon
            self.emit(self.summary, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'], metric='overload_observed',
                                         method=method, value=int(overloaded), notes=f'cap={cap}; lambda={rate:g}; seed={seed}; '
                                         f'n={len(entries)}; done_in_window={offered}; drain_s={drain:.3f}'))
            return result, overloaded

        def consider(method, cap, rate):
            result, overloaded = trial(method, cap, rate)
            if result['competition'] != 'CLEAN' and not self.args.dry_run:
                raise RuntimeError(f'No clean observation of open-loop rate {rate:g} req/s')
            if result['competition'] == 'CLEAN':
                observations[method, rate][cap] = result
                for field in SLO_FIELDS:
                    peak = (result[field], -rate, -cap)
                    if peak > peaks[method].get(field, (-1., -rate, -cap)):
                        peaks[method][field] = peak
            return overloaded

        searching = [(method, cap) for method, caps in policies.items() for cap in caps]
        while searching:
            for method, cap in searching[:]:
                try:
                    if consider(method, cap, rate) and not self.args.dry_run:
                        upper, lower = rate, rate / 2
                        if rate == initial_rate:
                            while consider(method, cap, lower):
                                upper, lower = lower, lower / 2
                        consider(method, cap, (upper + lower) / 2)
                        searching.remove((method, cap))
                except RuntimeError as error:
                    issues.append(f'{method} cap={cap}: {error}')
                    searching.remove((method, cap))
            if self.args.dry_run:
                break
            rate *= 2

        def holdout_rows(method, cap, rate):
            key = method, cap, rate
            if key not in confirmed:
                confirmed[key] = {}
                for seed in HOLDOUT_SEEDS:
                    try:
                        row, _ = trial(method, cap, rate, seed)
                        if row['competition'] != 'CLEAN':
                            raise RuntimeError(f'{row["competition"]} holdout')
                        confirmed[key][seed] = row
                    except RuntimeError as error:
                        issues.append(f'{method} holdout B{cap}/{rate:g} seed={seed}: {error}')
            return confirmed[key]

        confirmed = {}
        for method, values in peaks.items():
            for field, (value, neg_rate, neg_cap) in values.items():
                best_rate, cap = -neg_rate, -neg_cap
                self.emit(self.summary, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'],
                                             metric='tuned_' + field, method=method, value=value,
                                             notes=f'lambda={best_rate:g} req/s; cap={cap}'))
                clean = [] if self.args.dry_run else holdout_rows(method, cap, best_rate)
                if clean:
                    self.emit(self.summary, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                 metric='holdout_' + field, method=method,
                                                 value=median(row[field] for row in clean.values()),
                                                 notes=f'lambda={best_rate:g} req/s; cap={cap}; clean={len(clean)}/3'))
        if not self.args.dry_run:
            self.online_common_rates(gpu, group, model, peaks, policies, observations, trial, holdout_rows, issues)
        if issues:
            raise RuntimeError('; '.join(issues))

    def online_common_rates(self, gpu, group, model, peaks, policies, observations, trial, holdout_rows, issues):
        attempted = set()
        for field in SLO_FIELDS:
            rates = sorted({-values[field][1] for values in peaks.values() if field in values})
            for rate in rates:
                measured, caps_chosen = {}, {}
                for method, values in peaks.items():
                    if field not in values:
                        continue
                    try:
                        caps = observations[method, rate]
                        for candidate in policies[method]:
                            key = method, rate, candidate
                            if candidate in caps or key in attempted:
                                continue
                            attempted.add(key)
                            try:
                                row, _ = trial(method, candidate, rate)
                                if row['competition'] != 'CLEAN':
                                    raise RuntimeError('Contended tuning trial')
                                caps[candidate] = row
                            except RuntimeError as error:
                                issues.append(f'{method} same-load tuning B{candidate}/{rate:g}: {error}')
                        if not caps:
                            continue
                        cap = max(caps, key=lambda candidate: (caps[candidate][field], -candidate))
                        caps_chosen[method] = cap, set(caps) == set(policies[method])
                        clean = holdout_rows(method, cap, rate)
                        if clean:
                            measured[method] = clean
                            self.emit(self.summary, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                         metric=f'common_rate_{field}', method=method,
                                                         value=median(row[field] for row in clean.values()),
                                                         notes=f'lambda={rate:g} req/s; cap={cap}; clean={len(clean)}/3'))
                    except RuntimeError as error:
                        issues.append(f'{method} same-load {field}/{rate:g}: {error}')
                base = 'native-pack'
                for method in ('fused', 'narrow2'):
                    pair = same_load_pair(measured.get(base, {}), measured.get(method, {}), field)
                    base_cap, base_tuned = caps_chosen.get(base, (None, False))
                    target_cap, target_tuned = caps_chosen.get(method, (None, False))
                    tuned = base_tuned and target_tuned
                    if pair['status'] == 'INPUT_HASH_MISMATCH':
                        issues.append(f'{base}/{method} {field}/{rate:g}: holdout input hash mismatch')
                    elif pair['status'] == 'MATCHED' and not tuned:
                        pair['status'] = 'INCOMPLETE_TUNING'
                    self.emit(self.online_pairs, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                       slo=field, rate_req_s=rate, baseline=base, target=method,
                                                       baseline_cap=base_cap, target_cap=target_cap,
                                                       tuning_complete=tuned, **pair))
                    if pair['status'] == 'MATCHED':
                        self.emit(self.summary, dict(stage=2, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                     metric=f'common_rate_delta_{field}', method=method,
                                                     value=pair['delta_req_min'],
                                                     notes=f'lambda={rate:g} req/s; vs native-pack req/min; pairs=3/3'))

    def reference_online(self, gpu, model, dataset):
        group = f'{model}-{dataset}-reference-length'
        entries = reference_requests(self.paths[model], self.revision(model),
                                     Path(self.args.exactloop_reference_dir) / f'{dataset}.jsonl')
        is_ouro = model in OURO
        count = 2 if self.args.dry_run else 256 if is_ouro else 80
        if len(entries) < count:
            raise ValueError(f'{dataset}: {len(entries)} eligible reference requests; need {count}')
        entries = Random(SEED).sample(entries, count)
        rates = (4.,) if self.args.dry_run else (2, 4, 6, 8, 12, 16) if is_ouro else (.25, .5, .75, 1., 1.5)
        methods = FP[:2] if is_ouro else FP
        active = {method: self.capacity(gpu, 2, group, model, method, 256, 'G', entries) for method in methods}
        for rate in rates:
            arrivals = [dict(row, arrival_s=arrival) for row, arrival in zip(entries, poisson(count, rate, SEED))]
            for method, batch in active.items():
                if not batch:
                    continue
                self.launch(gpu, 2, group, model, method, batch, 'G', 256, arrivals, online=True,
                            repeat=f'reference-lambda-{rate:g}', reference_length=True)

    def stage3_cache_key(self, gpu, model, context, tokens, method):
        bucket = ((context + 511) // 512) * 512
        return f'{gpu.get("mib", "")}|{model}|{bucket}|{tokens}|{method}'

    def stage3_cached_batch(self, key, value=None):
        lock = getattr(self, 'stage3_lock', None)
        batches = getattr(self, 'stage3_batches', None)
        if lock is None or batches is None:
            return value
        cache_path = self.output / 'stage3-batches.json' if hasattr(self, 'output') else None
        with lock:
            if not batches and cache_path is not None and cache_path.exists():
                batches.update(json.loads(cache_path.read_text()))
            if value is None:
                return batches.get(key)
            batches[key] = value
            if cache_path is not None:
                save_json(cache_path, batches)
            return value

    def capacity(self, gpu, stage, group, model, method, tokens, sampler, entries, *, limit_to_requests=True,
                 online_policies=False):
        if self.args.dry_run:
            return (2,) if online_policies else min(2, len(entries)) if limit_to_requests else 2
        longest = max(entries, key=lambda row: len(row['token_ids']))
        context = len(longest['token_ids'])
        if stage == 3:
            cache_key = self.stage3_cache_key(gpu, model, context, tokens, method)
            lock = getattr(self, 'stage3_lock', None)
            locks = getattr(self, 'stage3_locks', None)
            key_lock = None
            if lock is not None and locks is not None:
                with lock:
                    key_lock = locks.setdefault(cache_key, Lock())
            with (key_lock if key_lock is not None else Lock()):
                cached = self.stage3_cached_batch(cache_key)
                if cached is not None:
                    return min(cached, len(entries)) if limit_to_requests else cached
                probe_tokens = min(tokens, 8)
                probe_group = f'{model}-s3cap-{((context + 511) // 512) * 512}x{tokens}'

                def probe(batch):
                    fixed = [dict(record, token_ids=longest['token_ids'])
                             for record in self.tape(model, context, probe_tokens, batch)]
                    return self.launch(gpu, stage, probe_group, model, method, batch, sampler, probe_tokens,
                                       fixed, replay=True, repeat='capacity', budget_tokens=tokens)

                is_fast = getattr(self.args, 'profile', 'full') == 'icml-6h'
                maximum, good = discover(probe, refine=False) if is_fast else discover(probe)
                if not maximum:
                    self.stage3_cached_batch(cache_key, 0)
                    return 0
                selected = max(1, (maximum * 4) // 5) if maximum > 2 else maximum
                self.stage3_cached_batch(cache_key, selected)
                return min(selected, len(entries)) if limit_to_requests else selected

        profile = getattr(self.args, 'profile', 'full')
        probe_tokens = (min(tokens, 8) if stage == 2 else min(tokens, 16)) if profile == 'icml-6h' else tokens

        def probe(batch):
            fixed = [dict(record, token_ids=longest['token_ids']) for record in self.tape(model, context, probe_tokens, batch)]
            kwargs = {'budget_tokens': tokens} if probe_tokens != tokens else {}
            return self.launch(gpu, stage, group, model, method, batch, sampler, probe_tokens, fixed, replay=True, repeat='capacity', **kwargs)

        maximum, good = discover(probe, refine=False) if profile == 'icml-6h' else discover(probe)
        if stage == 5:
            self.emit(self.summary, dict(stage=5, group=group, model=model, gpu_uuid=gpu['uuid'],
                                         metric='max_b', method=method, value=maximum, notes='Counter capacity'))
        if online_policies:
            clean = {batch: row for batch, row in good.items() if row['competition'] == 'CLEAN'}
            if not clean:
                return ()
            typical = max(clean, key=lambda batch: clean[batch]['decode_tok_s'])
            if getattr(self.args, 'profile', 'full') == 'icml-6h':
                return tuple(sorted({1, max(1, maximum // 2), maximum}))
            geometric = {1 << power for power in range(maximum.bit_length())}
            small_batches = set(range(1, min(4, maximum) + 1))
            return tuple(sorted({maximum, typical, max(1, typical // 2)} | geometric | small_batches))
        return min(maximum, len(entries)) if limit_to_requests else maximum

    def evaluate(self, gpu, model, dataset, context, sampler, shard=()):
        from worker import digest

        path, revision = self.paths[model], self.revision(model)
        suite, group = quality_group(model, dataset, context, sampler, shard)
        checkpoint = self.output / 'quality-shards' / f'{group}.json'
        if checkpoint.exists():
            return json.loads(checkpoint.read_text())
        profile = getattr(self.args, 'profile', 'full')
        entries = quality(dataset, path, revision, self.args.asset_dir, context, self.args.dry_run, shard, profile=profile)
        tokens = 4 if self.args.dry_run else {'gsm8k': 512, 'math500': 4096, 'humaneval': 1024,
                                               'mbpp': 1024, 'specbench': 1024, 'bbh': 1024, 'spider': 1024,
                                               'ruler': 128, 'longbench': 512}[dataset]
        if not self.args.dry_run and dataset in ('ruler', 'longbench'):
            tokens = max(entry['max_new_tokens'] for entry in entries)
        baseline_traces = None
        prompt_hashes = {entry['id']: digest(entry['token_ids']) for entry in entries}
        expected = prompt_hashes.keys()
        measured, blocked = {}, {}
        for method in quality_methods(model, dataset, sampler, profile=profile):
            batch = 1 if sampler == 'T1P07' else self.capacity(gpu, 3, group, model, method, tokens, sampler, entries)
            used_batch = batch or 1
            result = self.generate_suite(gpu, group, model, method, used_batch, sampler, tokens, entries)
            if result['status'] == 'OK' and result.get('batch', used_batch) < used_batch and sampler != 'T1P07':
                longest = max(entries, key=lambda row: len(row['token_ids']))
                key = self.stage3_cache_key(gpu, model, len(longest['token_ids']), tokens, method)
                self.stage3_cached_batch(key, result['batch'])
            if result['status'] == 'OOM':
                blocked[method] = result
                continue
            home = Path(result['artifact'])
            traces = read_jsonl(home / 'result.jsonl')
            by_id = {row['id']: row for row in traces}
            if len(traces) != len(expected) or expected != by_id.keys():
                raise ValueError(f'{group}/{method}: missing or duplicated evaluation IDs')
            if any(by_id[key]['prompt_hash'] != prompt_hashes[key] for key in expected):
                raise ValueError(f'{group}/{method}: different evaluation prompts')
            if method == 'native-pack':
                baseline_traces = by_id
            matches = (sum(by_id[key]['confirmed_ids'] == baseline_traces[key]['confirmed_ids'] for key in expected)
                       if baseline_traces is not None else None)
            measured[method] = dict(artifact=str(home), matches=matches, runs=[result])
            if dataset == 'specbench':
                tok = tokenizer(path, revision)
                later = []
                for entry in entries:
                    messages = []
                    for index, turn in enumerate(entry['turns']):
                        messages.append(user(turn))
                        if index == 0:
                            answer = tok.decode(by_id[entry['id']]['confirmed_ids'], skip_special_tokens=True)
                            messages.append({'role': 'assistant', 'content': answer})
                        elif index == 1:
                            later.append(dict(entry, token_ids=render(tok, messages)))
                        else:
                            raise ValueError('Unexpected third Spec-Bench turn')
                if not later:
                    continue
                next_batch = self.capacity(gpu, 3, group + '-turn2', model, method, tokens, sampler, later)
                second = self.generate_suite(gpu, group, model, method, next_batch or 1, sampler, tokens, later, repeat='turn2')
                if second['status'] == 'OOM':
                    blocked[method] = second
                    continue
                later_traces = read_jsonl(Path(second['artifact']) / 'result.jsonl')
                manifest = {entry['id']: digest(entry['token_ids']) for entry in later}
                actual = {row['id']: row['prompt_hash'] for row in later_traces}
                if len(later_traces) != len(manifest) or manifest != actual:
                    raise ValueError(f'{group}/{method}: incomplete Spec-Bench second turns')
                measured[method]['runs'].append(second)
        measurement = dict(suite=suite, group=group, dataset=dataset, model=model, sampler=sampler, uuid=gpu['uuid'],
                           ids=sorted(expected), arms=measured, blocked=blocked)
        runs = [run for arm in measured.values() for run in arm['runs']] + list(blocked.values())
        if self.args.dry_run or all(run['competition'] == 'CLEAN' for run in runs):
            checkpoint.parent.mkdir(exist_ok=True)
            save_json(checkpoint, measurement)
        return measurement

    def generate_suite(self, gpu, group, model, method, batch, sampler, tokens, entries, repeat='main'):
        while True:
            row = self.launch(gpu, 3, group, model, method, batch, sampler, tokens, entries, repeat=repeat)
            if row['status'] == 'OK' or row['status'] == 'OOM' and batch == 1:
                return row
            if row['status'] != 'OOM':
                raise RuntimeError(f'{group}/{method}: {row["status"]} at B{batch} on the complete request set')
            batch //= 2

    def score_quality(self, measurement):
        dataset = measurement['dataset']
        for arm in measurement['arms'].values():
            home = Path(arm['artifact'])
            command = [sys.executable, str(ROOT / 'scoring.py'), dataset, str(home), self.args.asset_dir]
            if self.args.dry_run:
                command.append('--dry-run')
            if not (home / 'scores.json').exists():
                with (home / 'scoring.log').open('w') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            arm['scores'] = json.loads((home / 'scores.json').read_text())
        return measurement

    def summarize_quality(self, shards):
        from scoring import paired

        profile = getattr(self.args, 'profile', 'full')
        group = shards[0]['suite']
        dataset, model = shards[0]['dataset'], shards[0]['model']
        wanted = quality_count(dataset, self.args.dry_run, profile=profile)
        ids = complete_suite(shard['ids'] for shard in shards)
        if len(ids) != wanted:
            raise ValueError(f'{group}: coverage {len(ids)}/{wanted}; no full-suite result')
        uuids = {shard['uuid'] for shard in shards}
        uuid = next(iter(uuids)) if len(uuids) == 1 else 'multi-uuid-shards'
        scores_by_method = {}
        for method in quality_methods(model, dataset, shards[0]['sampler'], profile=profile):
            arms = [shard['arms'][method] for shard in shards if method in shard['arms']]
            blocked = [shard['blocked'][method] for shard in shards if method in shard.get('blocked', {})]
            runs = [row for arm in arms for row in arm['runs']]
            requests = sum(row['requests'] for row in runs)
            expected_turns = quality_turns(dataset, self.args.dry_run, profile=profile)
            if blocked:
                status = 'B1_OOM' if all(row['competition'] == 'CLEAN' for row in blocked) else 'UNVERIFIED_B1_OOM'
                self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid,
                                             metric='suite_arm_coverage', method=method, value=requests,
                                             notes=json.dumps(dict(status=status, jobs=[row['job'] for row in blocked]))))
                continue
            if len(arms) != len(shards) or requests != expected_turns:
                raise ValueError(f'{group}/{method}: {requests}/{expected_turns} generation turns')
            outputs = sum(row['output_tokens'] for row in runs)
            wall = sum(row['elapsed_s'] for row in runs)
            prefill = sum(row['prefill_s'] for row in runs)
            eos = sum(row['requests'] * row['eos_rate'] for row in runs) / requests
            flags = ','.join(sorted({row['competition'] for row in runs}))
            self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid,
                                         metric='suite_turns', method=method, value=requests,
                                         notes=f'{len(shards)} shards; {flags}'))
            metrics = dict(suite_e2e_tok_s_per_gpu=outputs / wall, suite_decode_tok_s_per_gpu=outputs / (wall - prefill),
                           suite_gpu_serving_s=wall, suite_mean_output=outputs / requests, suite_eos_rate=eos,
                           suite_cap_rate=1 - eos)
            for field in ('recurrent_cells', 'rows'):
                if all(row.get(field) is not None for row in runs):
                    metrics[f'suite_{field}_per_output'] = sum(row[field] for row in runs) / outputs
            epochs = sum(row.get('commit_epochs') or 0 for row in runs)
            if epochs:
                for field in ('accepted', 'drafted'):
                    metrics[f'suite_{field}_per_epoch'] = sum(row[field] for row in runs) / epochs
            for metric, value in metrics.items():
                self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid,
                                             metric=metric, method=method, value=value,
                                             notes=f'{requests} turns; {len(shards)} shards; {flags}'))
            if method != 'native-pack' and all(arm['matches'] is not None for arm in arms):
                matches = sum(arm['matches'] for arm in arms)
                self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid,
                                             metric='free_token_sequence_match', method=method, value=matches / wanted,
                                             notes=f'{matches}/{wanted} vs native-pack; {len(shards)} shard(s)'))
            if dataset in PERFORMANCE_ONLY and not self.args.dry_run:
                continue
            scores = {key: value for arm in arms for key, value in arm['scores'].items()}
            if scores.keys() != ids:
                raise ValueError(f'{group}/{method}: scorer coverage does not match generation IDs')
            strata = {key: key.rsplit('/', 1)[0] for key in ids} if dataset in ('ruler', 'longbench') and not self.args.dry_run else None
            baseline = scores_by_method.get('native-pack')
            stats = dict(n=len(scores), shards=len(shards), **(paired(baseline, scores, strata=strata) if baseline is not None else {}))
            score = sum(scores.values()) / wanted
            if strata:
                task_scores = defaultdict(list)
                for key, value in scores.items():
                    task_scores[strata[key]].append(value)
                means = {task: sum(values) / len(values) for task, values in task_scores.items()}
                stats['micro_example_score'] = score
                stats['task_scores'] = means
                score = sum(means.values()) / len(means)
            scores_by_method[method] = scores
            self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid, metric='accuracy',
                                         method=method, value=score, notes=json.dumps(stats)))
        for control, treatment, contrast in (('mid2', 'fused', 'early-vs-midpoint'), ('narrow1', 'narrow2', 'two-vs-one')):
            if control in scores_by_method and treatment in scores_by_method:
                stats = paired(scores_by_method[control], scores_by_method[treatment], strata=strata)
                self.emit(self.summary, dict(stage=3, group=group, model=model, gpu_uuid=uuid,
                                             metric=f'quality_contrast_{contrast}', method=treatment,
                                             value=stats['delta'], notes=json.dumps(dict(control=control, **stats))))

    def profile(self, gpu, model, context):
        group = f'{model}-ncu-{context}'
        tokens = 4 if self.args.dry_run else 128
        fixture = self.tape(model, context, tokens, 2)
        methods = ('native-fill', 'unfused', 'fused')
        if shutil.which('ncu') is None:
            for method in methods:
                self.launch(gpu, 5, group, model, method, 1, 'S07', tokens, fixture[:1], replay=True, ncu=True)
            return
        uuid = gpu['uuid']
        if uuid not in self.counter_access:
            access = self.launch(gpu, 5, group, model, 'fused', 1, 'S07', 4,
                                 self.tape(model, 96, 4, 1), replay=True, ncu=True, repeat='permission-check')
            self.counter_access[uuid] = access['status']
        if self.counter_access[uuid] == 'NCU_SKIPPED_NO_PERM':
            self.emit(self.summary, dict(stage=5, group=group, model=model, gpu_uuid=uuid,
                                         metric='NCU_SKIPPED_NO_PERM', method='fused', value=None,
                                         notes='Counter permission checked once on this UUID'))
            return
        capacities = {method: self.capacity(gpu, 5, group, model, method, tokens, 'S07', fixture,
                                            limit_to_requests=False) for method in methods}
        compact = min(capacities[method] for method in ('unfused', 'fused'))
        common = min(compact, capacities['native-fill'])
        for batch in sorted({compact, common, max(1, compact // 2) if compact else 0} - {0}):
            entries = self.tape(model, context, tokens, batch)
            measured = {}
            for method in methods:
                if batch <= capacities[method]:
                    row = self.launch(gpu, 5, group, model, method, batch, 'S07', tokens, entries, replay=True, ncu=True)
                    if row['status'] == 'OK' and row['competition'] == 'CLEAN':
                        measured[method] = row['ncu_metrics']
            fused = measured.get('fused')
            if fused is None:
                continue
            for baseline in ('native-fill', 'unfused'):
                control = measured.get(baseline)
                if control is None:
                    continue
                coordinates = ('query_rows', 'kernel_count', 'recurrent_block', 'work_hash')
                matched_work = all(fused[key] == control[key] for key in coordinates)
                if not matched_work:
                    continue
                for metric in METRICS.split(','):
                    if fused[metric] is None or control[metric] is None:
                        continue
                    if metric.endswith('.pct'):
                        label, value = 'l2_hit_pp_delta', fused[metric] - control[metric]
                    elif control[metric] > 0:
                        label, value = metric + '_fused_over_control', fused[metric] / control[metric]
                    else:
                        continue
                    self.emit(self.summary, dict(stage=5, group=group, model=model, gpu_uuid=gpu['uuid'],
                                                 metric=label, method='fused', value=value,
                                                 notes=f'vs {baseline} B{batch}; matched_work={fused["work_hash"]}'))

    def selfcheck(self, gpu, model):
        path, revision = self.paths[model], self.revision(model)
        entries = list(synthetic(path, revision, 520, 6, 2, dry=True))
        from worker import digest

        rows = [self.launch(gpu, 0, model, model, 'fused', 2, 'G', 6, entries,
                            repeat='rowpack-parity', cpp=cpp) for cpp in (False, True)]
        keys = ('rows', 'advances')
        if any(row['status'] != 'OK' for row in rows) or any(rows[0][key] != rows[1][key] for key in keys):
            raise RuntimeError('Python/C++ rowpack serving parity failed')
        streams = [{row['id']: digest(row['confirmed_ids'])
                    for row in read_jsonl(Path(result['artifact']) / 'result.jsonl')} for result in rows]
        if streams[0] != streams[1]:
            raise RuntimeError('Python/C++ free-greedy token parity failed')
        if self.args.dry_run:
            result = self.launch(gpu, 0, model, model, 'native-ar', 1, 'G', 6, entries, repeat='cuda-oom-check', oom_probe=True)
            if result['status'] != 'OOM':
                raise RuntimeError('CUDA OOM check failed')
        self.emit(self.summary, dict(stage=0, group=model, model=model, gpu_uuid=gpu['uuid'],
                                     metric='cpp_greedy_parity', method='fused', value=1,
                                     notes='C++ = Python: free greedy tokens, rows and advances; 520-token prefill'))


def read_ncu(text):
    rows = list(csv.reader(text.splitlines()))
    header = next((index for index, row in enumerate(rows) if 'ID' in row and any(metric in row for metric in METRICS.split(','))), None)
    if header is None:
        return {}
    def value(raw):
        try:
            return float(raw.replace(',', ''))
        except (AttributeError, ValueError):
            return None

    launches = []
    for row in csv.DictReader(text.splitlines()[header:]):
        if not (row.get('ID') or '').isdigit():
            continue
        launches.append({metric: value(row.get(metric)) for metric in METRICS.split(',')})
    if not launches:
        return {}
    hit = 'lts__t_sector_op_read_hit_rate.pct'
    sectors = 'lts__t_sectors_op_read.sum'
    totals = {metric: sum(row[metric] for row in launches) if all(row[metric] is not None for row in launches) else None
              for metric in METRICS.split(',') if metric != hit}
    totals[hit] = (sum(row[sectors] * row[hit] for row in launches) / totals[sectors]
                   if totals[sectors] and all(row[hit] is not None for row in launches) else None)
    return dict(kernel_count=len(launches), **totals)


def stage_tasks(args, stage):
    models = set(args.models.split(','))
    deep = [model for model in DEEP if model in models]
    ouro = [model for model in OURO if model in models]
    profile = getattr(args, 'profile', 'full')
    if profile == 'icml-6h' and not args.dry_run:
        if stage == 1:
            tasks = []
            if 'huginn-t32' in deep:
                tasks.extend(('huginn-t32', size, 384, 'S07') for size in (1024, 4096, 8192, 16384, 32768))
                tasks.append(('huginn-t32', 4096, 384, 'G'))
            for model in ('huginn-t64', 'raven-t32'):
                if model in deep:
                    tasks.extend((model, size, 384, 'S07') for size in (4096, 8192))
            return tasks
        if stage == 2:
            tasks = []
            if 'huginn-t32' in deep:
                tasks.extend((('huginn-t32', 'S07', 'short'), ('huginn-t32', 'S07', 'long-mix')))
            if 'raven-t32' in deep:
                tasks.append(('raven-t32', 'S07', 'long-mix'))
            return tasks
        if stage == 3:
            tasks = []
            if 'huginn-t32' in deep:
                tasks.extend((
                    ('huginn-t32', 'gsm8k', 4096, 'S07'),
                    ('huginn-t32', 'math500', 4096, 'S07'),
                    ('huginn-t32', 'humaneval', 4096, 'S07'),
                    ('huginn-t32', 'humaneval', 4096, 'G'),
                    ('huginn-t32', 'mbpp', 4096, 'S07'),
                    ('huginn-t32', 'ruler', 4096, 'S07'),
                    ('huginn-t32', 'ruler', 8192, 'S07'),
                    ('huginn-t32', 'ruler', 16384, 'S07'),
                    ('huginn-t32', 'longbench', 4096, 'S07'),
                    ('huginn-t32', 'longbench', 8192, 'S07'),
                ))
            for model in ('huginn-t64', 'raven-t32'):
                if model in deep:
                    tasks.extend(((model, 'humaneval', 4096, 'S07'), (model, 'ruler', 8192, 'S07')))
            if 'ouro-thinking-t8' in ouro:
                tasks.append(('ouro-thinking-t8', 'math500', 4096, 'S07'))
            return tasks
        if stage == 4:
            return [(model, size, tokens, 'S07') for model in ouro
                    for size, tokens in ((512, 2048), (8192, 128))]
        return [(model, context) for model, context in (
            ('huginn-t32', 8192), ('huginn-t32', 16384), ('huginn-t64', 8192), ('raven-t32', 8192)
        ) if model in deep]
    if stage == 1:
        sizes = (96,) if args.dry_run else (1024, 4096, 8192, 16384, 32768)
        lengths = (4,) if args.dry_run else (128, 384)
        tasks = [(model, size, tokens, sampler) for model in deep for size in sizes for tokens in lengths
                 for sampler in (('G', 'S07', 'T1') if size in (4096, 8192) else ('S07',))]
        tasks.extend((model, size, tokens, sampler, 'gsm8k') for model in deep
                     for size, tokens in ([(96, 4)] if args.dry_run else [(256, 128), (1024, 128), (4096, 128), (850, 64)])
                     for sampler in (('G',) if args.dry_run or size == 850 else ('G', 'S07')))
        return tasks
    if stage == 2:
        return [(model, sampler, workload) for model in deep
                for sampler in (('S07',) if args.dry_run else ('G', 'S07', 'T1'))
                for workload in (('long-mix',) if args.dry_run else ('short', 'long-mix'))]
    if stage == 3:
        datasets = ('gsm8k', 'math500', 'humaneval', 'mbpp', 'specbench', 'bbh', 'spider', 'ruler', 'longbench')
        tasks = [(model, suite, context, sampler) for model in deep for suite in datasets
                for context in ((4096,) if args.dry_run or suite not in ('ruler', 'longbench') else (4096, 8192, 16384))
                for sampler in (('G',) if args.dry_run else ('G', 'T1') if suite == 'specbench' else ('G', 'S07', 'T1'))]
        tasks.extend((model, 'gsm8k', 4096, 'T1P07') for model in deep)
        tasks.extend((model, 'math500', 4096, 'S07') for model in ouro)
        return tasks
    if stage == 4:
        shapes = [(96, 4)] if args.dry_run else [(512, 2048), (512, 4096), (4096, 128), (8192, 128)]
        tasks = [(model, size, tokens, sampler) for model in ouro for size, tokens in shapes
                 for sampler in (('S07',) if args.dry_run else ('G', 'S07', 'T1'))]
        if not args.dry_run:
            tasks.extend((model, size, 128, 'G', 'gsm8k') for model in ouro for size in (256, 1024, 4096))
        return tasks
    return [(model, context) for model in deep for context in ((96,) if args.dry_run else (8192, 16384))]


def work_estimate(stage, item):
    depth = MODELS[item[0]].depth
    if stage in (1, 4):
        context, tokens = item[1:3]
        return depth * (context + 16 * tokens)
    if stage == 3:
        dataset, context, sampler, shard = item[1:]
        if dataset in ('ruler', 'longbench'):
            count = len(shard) * (500 if dataset == 'ruler' else 225)
        else:
            count = COUNTS[dataset] / len(quality_shards(dataset))
        return depth * (context + (65536 if dataset == 'math500' else 8192)) * count / 32
    if stage == 2:
        return depth * (30000 if item[-1] == 'long-mix' else 10000)
    return depth * (item[1] if stage == 5 else 0)


def campaign_plan(args, tasks):
    profile = getattr(args, 'profile', 'full')
    quality_panels = []
    capacity_panels = []
    replay_panels = []
    online_panels = []
    counter_panels = []
    stages = {}
    parity_models = [model for model in args.models.split(',')
                     if (model in DEEP and 1 in tasks) or (model in OURO and 4 in tasks)]
    for stage, entries in tasks.items():
        stages[stage] = dict(logical_groups=len(entries), gpu_groups=len(entries))
        if stage in (1, 4):
            for item in entries:
                group, methods = scale_registry(stage, *item, dry=args.dry_run)
                capacity_panels.append(dict(stage=stage, group=group, methods=methods))
                _, context, tokens, sampler, *sources = item
                protocols = replay_protocols(stage, context, tokens, sampler,
                                             sources[0] if sources else 'math500', methods, args.dry_run)
                repeats = scale_repeats(stage, context, tokens, sampler,
                                        sources[0] if sources else 'math500', args.dry_run, profile=profile)
                replay_panels.append(dict(stage=stage, group=group, protocols=list(protocols), repeats=repeats))
        if stage == 2:
            for model, sampler, workload in entries:
                online_panels.append(dict(group=f'{model}-poisson-{workload}-{sampler}', methods=FP,
                                          metrics=[f'holdout_{field}' for field in SLO_FIELDS],
                                          source_cap_when_feasible=32, holdout_seeds=HOLDOUT_SEEDS))
        if stage == 5:
            counter_panels.extend(f'{model}-ncu-{context}' for model, context in entries)
        if stage != 3:
            continue
        stages[stage]['gpu_groups'] = 0
        for model, dataset, context, sampler in entries:
            shards = len(quality_shards(dataset, args.dry_run))
            methods = quality_methods(model, dataset, sampler, profile=profile)
            stages[stage]['gpu_groups'] += shards
            quality_panels.append(dict(group=f'{model}-{dataset}-{context}-{sampler}', model=model,
                                       dataset=dataset, context=context, sampler=sampler, shards=shards,
                                       methods=methods, turns_per_method=quality_turns(dataset, args.dry_run, profile=profile),
                                       scored=dataset not in PERFORMANCE_ONLY))
    return dict(dry_run=args.dry_run, profile=profile, gpus=args.gpus.split(','), stages=stages, parity_models=parity_models,
                quality_panels=quality_panels,
                capacity_panels=capacity_panels, replay_panels=replay_panels, online_panels=online_panels,
                counter_panels=counter_panels,
                quality_generation_turns=sum(len(row['methods']) * row['turns_per_method'] for row in quality_panels))


def prepare_ruler_shards(runner, groups, executor):
    work, dependencies = {}, {}
    profile = getattr(runner.args, 'profile', 'full')
    per_task = ICML6H_PER_TASK['ruler'] if profile == 'icml-6h' else 500

    def prepare(*key):
        ruler_task(*key, num_samples=per_task)

    for stage, item, _ in groups:
        if stage != 3 or item[1] != 'ruler':
            continue
        _, group = quality_group(*item)
        if (runner.output / 'quality-shards' / f'{group}.json').exists():
            continue
        model, _, context, _, shard = item
        required = []
        for task in shard:
            key = runner.paths[model], runner.revision(model), runner.args.asset_dir, context, task
            if key not in work:
                work[key] = executor.submit(prepare, *key)
            required.append(work[key])
        dependencies[json.dumps([stage, *item], separators=(',', ':'))] = required
    return dependencies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--stages', default='1,2,3,4,5')
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--profile', choices=('full', 'icml-6h'), default='full')
    parser.add_argument('--allow-code-update', action='store_true',
                        help='Allow resuming an existing --results directory after harness/profile updates')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--plan', action='store_true', help='Print the workload matrix without accessing GPUs or weights')
    parser.add_argument('--results')
    parser.add_argument('--exactloop-reference-dir')
    asset_arguments(parser)
    args = parser.parse_args()
    args.asset_dir = str(Path(args.asset_dir).expanduser().resolve())
    args.results = args.results or ('results/dry-run' if args.dry_run else 'results')
    models = args.models.split(',')
    stages = [int(value) for value in args.stages.split(',')]
    if not set(models) <= MODELS.keys() or not set(stages) <= set(range(1, 6)):
        parser.error('Unknown model or stage')
    tasks = {stage: stage_tasks(args, stage) for stage in stages}
    plan = campaign_plan(args, tasks)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    devices = cuda_devices(args.gpus.split(','))
    if not args.dry_run and set(stages) & {2, 3}:
        from prepare_assets import prepare

        prepare(Path(args.asset_dir))
    runner = Runner(args, devices, model_paths(args, models))
    from check_env import rowpack_check
    from importlib.metadata import version
    from reporting import report
    from paper_tables import export

    warm_tokenizer_import()
    environment = dict(dry_run=args.dry_run, devices=devices, models=runner.paths, rowpack=rowpack_check(),
                       revisions=runner.revisions, arch=os.getenv('TORCH_CUDA_ARCH_LIST'), stages=stages,
                       packages={name: version(name) for name in ('torch', 'triton', 'transformers')},
                       code=runner.code_id, python=sys.version.split()[0])
    manifest = Path(args.asset_dir) / 'manifest.json'
    if manifest.exists():
        environment['asset_manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if args.exactloop_reference_dir:
        reference = Path(args.exactloop_reference_dir).expanduser().resolve()
        args.exactloop_reference_dir = str(reference)
        environment['reference_sha256'] = {name: hashlib.sha256((reference / f'{name}.jsonl').read_bytes()).hexdigest()
                                          for name in ('sharegpt', 'alpaca')}
    environment_path = runner.output / 'environment.json'
    if environment_path.exists():
        previous = json.loads(environment_path.read_text())
        keys = ('dry_run', 'models', 'revisions', 'packages', 'asset_manifest_sha256', 'reference_sha256')
        if not args.allow_code_update:
            keys = ('code', *keys)
        inventory = lambda data: {gpu['uuid']: {key: value for key, value in gpu.items() if key != 'index'}
                                  for gpu in data['devices']}
        if (any(previous.get(key) != environment.get(key) for key in keys)
                or not inventory(previous).items() <= inventory(environment).items()):
            parser.error('Resume needs the same code, assets and original GPUs; additional GPUs are allowed')
        if args.allow_code_update and previous.get('code'):
            runner.code_id = previous['code']
            environment['code'] = runner.code_id
    environment_path.write_text(json.dumps(environment, indent=2) + '\n')
    (runner.output / 'campaign-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    queues = [(stage, deque(items)) for stage, items in tasks.items()]
    with ThreadPoolExecutor(max_workers=1) as reports, ThreadPoolExecutor(max_workers=2) as scoring:
        updates = []
        suites = defaultdict(list)

        def measure_quality(gpu, *item):
            measured = runner.evaluate(gpu, *item)
            future = scoring.submit(runner.score_quality, measured)
            with runner.lock:
                suites[measured['suite']].append(future)

        actions = {1: lambda gpu, *item: runner.scale(gpu, 1, *item), 2: runner.online, 3: measure_quality,
                   4: lambda gpu, *item: runner.scale(gpu, 4, *item), 5: runner.profile}
        groups = []
        groups.extend((0, (model,), runner.selfcheck) for model in plan['parity_models'])
        while any(queue for _, queue in queues):
            for stage, queue in queues:
                if not queue:
                    continue
                item = queue.popleft()
                if stage == 3:
                    shards = quality_shards(item[1], args.dry_run)
                    groups.extend((stage, (*item, shard), actions[stage]) for shard in shards)
                else:
                    groups.append((stage, item, actions[stage]))
        if 2 in stages and args.exactloop_reference_dir:
            groups.extend((2, (model, dataset), runner.reference_online) for model in models
                          if model in ('huginn-t32', 'ouro-t4') for dataset in ('sharegpt', 'alpaca'))
        if not args.dry_run:
            if args.profile == 'icml-6h':
                priority = {0: 0, 2: 1, 1: 2, 4: 3, 5: 4, 3: 5}
                groups.sort(key=lambda task: (priority.get(task[0], 6), -work_estimate(task[0], task[1])))
            else:
                groups.sort(key=lambda task: (task[0] != 0, -work_estimate(task[0], task[1])))
        planned = {stage: sum(task[0] == stage for task in groups) for stage in {task[0] for task in groups}}
        (runner.output / 'planned-groups.json').write_text(json.dumps(planned, indent=2) + '\n')

        def finalize(stage):
            errors = []
            if stage == 3:
                for suite, futures in sorted(suites.items()):
                    try:
                        runner.summarize_quality([future.result() for future in futures])
                    except Exception as error:
                        errors.append(f'S3 {suite}: {error}')
                (runner.output / 'scoring_failures.json').write_text(json.dumps(errors, indent=2) + '\n')
            report(runner.output)
            export(runner.output)
            return errors

        def refresh(stage):
            print(f'S{stage} work drained; refreshing report', flush=True)
            updates.append(reports.submit(finalize, stage))

        archive_telemetry(runner.output)
        with (ThreadPoolExecutor(max_workers=1) as preparation,
              gpu_telemetry(devices, runner.output)):
            dependencies = {} if args.dry_run else prepare_ruler_shards(runner, groups, preparation)
            failures = dispatch(devices, groups, runner.output, refresh, dependencies)
        for update in updates:
            failures.extend(update.result())
    report(runner.output)
    export(runner.output)
    for failure in failures:
        print(failure, file=sys.stderr)
    print((runner.output / 'FINAL_SCREENSHOT_REPORT.txt').read_text(), end='')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
