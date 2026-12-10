import argparse
import importlib
import json
import os
import sys
from hashlib import blake2b
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from models_config import MODELS


sys.path.insert(0, str(Path(__file__).resolve().parent / 'engine'))


def digest(tokens):
    return blake2b(json.dumps(tokens).encode(), digest_size=16).hexdigest()


def meets_slo(row, tpot_ms, ttft_s):
    tpot = row['tpot_s']
    return row['ttft_s'] <= ttft_s and (tpot is None or tpot <= tpot_ms / 1000)


def prefill_schedule(job):
    online = job['online']
    return dict(prefill_batch_size=1, prefill_chunk_size=512,
                prefill_chunks_per_turn=job.get('prefill_quantum', 8),
                prefill_startup_batch=not online, prefill_cohort_only=job['replay'] and not online)


def equal_replay(entries, details, tokens):
    expected = {entry['id']: entry for entry in entries}
    if len(expected) != len(entries) or len(details) != len(entries):
        raise ValueError('Replay request count mismatch')
    for row in details:
        entry = expected.pop(row['id'])
        if row['prompt_hash'] != digest(entry['token_ids']) or row['confirmed_ids'] != tokens[row['id']]:
            raise ValueError(f'Replay mismatch: {row["id"]}')
    if expected:
        raise ValueError('Missing replay requests')


def build_engine(model, spec, method, entries, length, batch, seed):
    from ouro_serve import NODE_BUDGET

    prompts = sorted((len(row['token_ids']) for row in entries), reverse=True)
    prompt_slots = sum(prompts[:batch])
    budget = length - prompts[0]
    ar = method == 'native-ar'
    speculative = not method.startswith('native-')
    narrow = method.startswith('narrow')
    if spec.family.startswith('ouro'):
        from ouro_rows import OuroRows

        slots = prompt_slots + batch * (budget + (0 if ar else NODE_BUDGET))
        engine = OuroRows(model, slots, prompt_slots, 2 * NODE_BUDGET * batch if speculative else 0,
                          spec.depth, method == 'unfused')
        engine.planefuse = 'dp2-protected' if speculative else None
        stride = 0
    else:
        from huginn_rows import HuginnRows

        stride = length if ar else 0
        slots = batch * stride if ar else prompt_slots + batch * (budget + NODE_BUDGET)
        groups = (spec.depth,) if method == 'narrow1' else (spec.depth // 2 if method == 'mid2' else 4, spec.depth)
        engine = HuginnRows(model, slots, entries, length, seed, spec.depth,
                            scratch_slots=2 * NODE_BUDGET * batch if speculative else 0,
                            group_ends=groups if speculative else None, autoregressive=ar)
        engine.planefuse = 'compact' if speculative else None
        engine.fuse_recurrent_rows = method != 'unfused'
    mode = {'native-ar': 'ar', 'native-pack': 'pack'}.get(method, 'fill')
    if spec.family.startswith('ouro'):
        engine.configure(mode)
    else:
        engine.configure(mode, batch, pack_draft_depth=8, fill_draft_depth=4 if narrow else None)
    return engine, mode, stride


def extend_rope(model, length, family):
    if family.startswith('ouro'):
        return
    if family == 'raven':
        if length > model.config.max_position_embeddings:
            raise ValueError(f'Raven context {length} exceeds its configured RoPE range')
        return
    if length <= model.freqs_cis.size(1):
        return
    source = importlib.import_module(type(model).__module__)
    existing = model.freqs_cis
    full = source.precompute_freqs_cis(model.config.head_dim, length, model.config.rope_base)
    model.freqs_cis = __import__('torch').cat((existing, full[:, existing.size(1):].to(existing)), dim=1)


class ProfileComplete(Exception):
    pass


def warmup_entries(entries, batch, replay, tokens):
    warm = [{'id': f'warm-up/{index}', 'token_ids': entry['token_ids'][:512]}
            for index, entry in enumerate(entries[:batch])]
    return warm, ({row['id']: replay[entry['id']][:tokens] for row, entry in zip(warm, entries)} if replay else {})


def profile_work_hash(nodes, owners=None):
    def ancestry(node):
        lineage = []
        while node is not None:
            lineage.append((node.position, node.token))
            node = node.parent
        return lineage

    return digest(sorted((owners[node] if owners else '', node.depth, ancestry(node)) for node in nodes))


def profile_decode(engine, args, mode, stops, entries, unfused=False):
    import torch
    from ouro_serve import Serving

    original_blocks = engine.blocks
    original_advance = engine.advance
    steps = 0
    minimum = 1 if len(entries[0]['token_ids']) < 512 else 12
    owners = {}

    def advance(rows, requests):
        if rows and steps + 1 == minimum:
            owners.update((node, req.ident) for req in requests for node in req.all_nodes)
            if unfused:
                engine.fuse_recurrent_rows = False
        return original_advance(rows, requests)

    def blocks(hidden, layers, banks, plan):
        nonlocal steps
        if banks is not engine.core_bank:
            return original_blocks(hidden, layers, banks, plan)
        steps += 1
        if steps < minimum:
            return original_blocks(hidden, layers, banks, plan)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            original_blocks(hidden, layers, banks, plan)
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        raise ProfileComplete(dict(physical_core_rows=plan.grid, profile_query_rows=len(plan.nodes),
                                   profile_work_hash=profile_work_hash(plan.nodes, owners),
                                   profile_layers=len(layers), profile_block=steps, replay='PARTIAL_PROFILE'))

    engine.blocks = blocks
    engine.advance = advance
    try:
        Serving(engine, args, mode, -1, stops=stops).run(entries)
    except ProfileComplete as event:
        return event.args[0]
    finally:
        engine.blocks = original_blocks
        engine.advance = original_advance
    raise RuntimeError('No recurrent attention step reached for ncu')


def run(job, output):
    import torch
    from transformers import AutoModelForCausalLM
    from ouro_serve import Serving

    torch.set_num_threads(1)
    spec = MODELS[job['model']]
    entries = [json.loads(line) for line in Path(job['input']).read_text().splitlines()]
    if job['batch'] > len(entries):
        raise ValueError('Batch exceeds request set')
    replay = {entry['id']: entry['replay'] for entry in entries} if job['replay'] else {}
    if replay and any(len(tokens) != job['tokens'] for tokens in replay.values()):
        raise ValueError('Replay length differs from output budget')
    load_start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(job['path'], revision=job.get('revision'),
                                                trust_remote_code=True, dtype=torch.bfloat16,
                                                device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
    model_load_s = perf_counter() - load_start
    length = max(len(entry['token_ids']) for entry in entries) + job.get('budget_tokens', job['tokens'])
    extend_rope(model, length, spec.family)
    engine, mode, stride = build_engine(model, spec, job['method'], entries, length, job['batch'], job['seed'])
    capture_unfused = job.get('ncu') and job['method'] == 'unfused'
    if capture_unfused:
        engine.fuse_recurrent_rows = True
    eos = model.generation_config.eos_token_id
    ends = tuple(eos) if isinstance(eos, (list, tuple)) else (() if eos is None else (eos,))
    args = SimpleNamespace(model=spec.family, dataset='benchmark', sampler=job['sampler'], paired_fill=True,
                           seed=job['seed'], requests=len(entries), concurrent=job['batch'],
                           ar_stride=stride, tokens=job['tokens'], replay_tokens=replay,
                           measure_from_offset=True, fill_tree_nodes=8 if job['method'].startswith('narrow') else 16,
                           fill_branch_width=1 if job['method'].startswith('narrow') else 2,
                           **prefill_schedule(job))
    with torch.inference_mode():
        warmup_start = perf_counter()
        warm_tokens = min(4, job['tokens'])
        warm_batch = 1 if job['repeat'] == 'capacity' else job['batch']
        warm, warm_replay = warmup_entries(entries, warm_batch, replay, warm_tokens)
        warm_args = SimpleNamespace(**(vars(args) | {'requests': len(warm), 'concurrent': warm_batch, 'tokens': warm_tokens,
                                                     'replay_tokens': warm_replay, 'prefill_cohort_only': True,
                                                     'prefill_startup_batch': True}))
        Serving(engine, warm_args, mode, -1).run(warm)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        warmup_s = perf_counter() - warmup_start
        engine.core_rows = 0
        measured_stops = () if replay or job.get('reference_length') else ends
        if job.get('ncu'):
            return profile_decode(engine, args, mode, measured_stops, entries, unfused=capture_unfused)
        metrics, details = Serving(engine, args, mode, -1, stops=measured_stops).run(entries)

    if replay:
        equal_replay(entries, details, replay)
        if metrics['peak_decode_batch'] != job['batch']:
            raise ValueError('Replay did not hit the requested batch size')
    if mode == 'ar' and (metrics['drafted'] or metrics['accepted'] or metrics['rejected_native_cells']):
        raise ValueError('Unexpected speculative work in AR')
    for row in details:
        trace = row['confirmed_at_s']
        row['tpot_s'] = (trace[-1] - trace[0]) / (len(trace) - 1) if len(trace) > 1 else None
        row['stop'] = 'eos' if row['confirmed_ids'][-1] in measured_stops else 'cap'
    if job.get('reference_length'):
        counts = {entry['id']: entry['max_new_tokens'] for entry in entries}
        if len(details) != len(entries) or any(len(row['confirmed_ids']) != counts[row['id']] for row in details):
            raise ValueError('Reference-length run changed the output budget')
    metrics.update(physical_core_rows=engine.core_rows, peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                   model_load_s=model_load_s, warmup_s=warmup_s,
                   replay='PASS' if replay else 'N/A', mean_output=metrics['confirmed'] / len(details),
                   e2e_req_min=60 * len(details) / metrics['elapsed_s'],
                   eos_rate=sum(row['stop'] == 'eos' for row in details) / len(details))
    metrics['p50_ttft_ms'] = 1000 * median(row['ttft_s'] for row in details)
    tpots = [row['tpot_s'] for row in details if row['tpot_s'] is not None]
    metrics['p50_tpot_ms'] = 1000 * median(tpots) if tpots else None
    metrics['p50_e2e_ms_per_token'] = 1000 * median(row['latency_s'] / len(row['confirmed_ids']) for row in details)
    wall = max(job.get('arrival_window') or 0., metrics['elapsed_s'])
    if job.get('online'):
        metrics['arrival_span_s'] = entries[-1]['arrival_s']
        metrics['decode_confirmed_tokens_s'] = None
        metrics['e2e_req_min'] = 60 * len(details) / wall
        metrics['e2e_confirmed_tokens_s'] = metrics['confirmed'] / wall
    for tpot, ttft in ((250, 10), (250, 15), (300, 15)):
        metrics[f'goodput_{tpot}_{ttft}'] = 60 * sum(meets_slo(row, tpot, ttft) for row in details) / wall
    output.with_suffix('.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in details))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('job', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.with_name('worker.pid').write_text(str(os.getpid()))
    import torch

    job = json.loads(args.job.read_text())
    try:
        if job.get('oom_probe'):
            total = torch.cuda.get_device_properties(0).total_memory
            torch.empty(total + 1, dtype=torch.uint8, device='cuda')
            raise RuntimeError('Expected oversize CUDA allocation to fail')
        metrics = run(job, args.output)
    except torch.cuda.OutOfMemoryError as error:
        print(error, file=sys.stderr)
        metrics = {'status': 'OOM', 'oom': str(error)}
    else:
        metrics['status'] = 'OK'
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(metrics) + '\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
