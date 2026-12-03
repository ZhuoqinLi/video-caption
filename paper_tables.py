import argparse
import ast
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from reporting import read_table, summary_identity


IDENTITY = ('stage', 'group', 'model', 'gpu_uuid', 'method')
PAIR_FIELDS = ('stage', 'group', 'model', 'gpu_uuid', 'sampler', 'protocol', 'baseline', 'target',
               'baseline_batch', 'target_batch', 'requests', 'tokens_per_request')
RATIOS = ('decode_x', 'e2e_x', 'memory_x', 'physical_row_x', 'gp_250_10_x', 'gp_250_15_x', 'gp_300_15_x')
ABSOLUTE = ('decode_tok_s', 'e2e_tok_s', 'e2e_req_min', 'allocated_gb', 'reserved_gb', 'rows',
            'recurrent_cells', 'advances', 'prefill_s', 'elapsed_s', 'ttft_p50_ms', 'tpot_p50_ms',
            'ttft_p99_ms', 'tpot_p99_ms',
            'goodput_250_10', 'goodput_250_15', 'goodput_300_15')
QUALITY = ('suite_turns', 'accuracy', 'suite_decode_tok_s_per_gpu', 'suite_e2e_tok_s_per_gpu',
           'suite_gpu_serving_s', 'suite_mean_output', 'suite_eos_rate', 'suite_cap_rate', 'free_token_sequence_match',
           'suite_recurrent_cells_per_output', 'suite_rows_per_output', 'suite_accepted_per_epoch',
           'suite_drafted_per_epoch')
STATISTICS = ('n', 'delta', 'ci95_low', 'ci95_high', 'lower95_one_sided', 'mcnemar_p', 'wins', 'losses')
REPLAY_KEY = ('group', 'baseline', 'target', 'protocol')
ONLINE_PAIR_FIELDS = ('stage', 'group', 'model', 'gpu_uuid', 'slo', 'rate_req_s', 'baseline', 'target',
                      'baseline_cap', 'target_cap', 'tuning_complete', 'status', 'matched_seeds', 'seeds',
                      'baseline_req_min', 'target_req_min', 'delta_req_min', 'goodput_x', 'baseline_jobs', 'target_jobs')
COUNTER_CONTROLS = ('native-fill', 'unfused')
COUNTER_METRICS = ('dram__bytes_read.sum', 'lts__t_sectors_op_read.sum', 'lts__t_sector_op_read_hit_rate.pct',
                   'gpu__time_duration.sum')
COUNTER_COORDS = ('query_rows', 'kernel_count', 'recurrent_block', 'work_hash')


def group_key(row, fields=IDENTITY):
    return tuple(row[field] for field in fields)


def median_field(rows, field):
    values = [row.get(field) for row in rows]
    return median(map(float, values)) if values and all(value not in (None, '') for value in values) else None


def replay_rows(pairs, jobs):
    grouped = defaultdict(list)
    for row in pairs:
        baseline, target = (jobs[row[field]] for field in ('baseline_job', 'target_job'))
        paired = all(baseline.get(field) == target.get(field)
                     for field in ('gpu_uuid', 'input_hash', 'requests', 'tokens', 'model', 'sampler')) and all(
                         arm['replay'] == 'PASS' and arm['status'] == 'OK' for arm in (baseline, target))
        status = 'CLEAN' if paired and baseline['competition'] == target['competition'] == 'CLEAN' else (
            'CONTENDED_OR_UNKNOWN' if paired else 'UNVERIFIED')
        grouped[(*group_key(row, PAIR_FIELDS), status)].append((row, baseline, target))
    for key, samples in sorted(grouped.items()):
        comparisons, baseline, target = zip(*samples)
        full_batches = all(int(comparisons[0]['requests']) % int(comparisons[0][field]) == 0
                           for field in ('baseline_batch', 'target_batch'))
        yield (dict(zip((*PAIR_FIELDS, 'status'), key)) | dict(repeats=len(samples), full_batches=full_batches)
               | {field: median_field(comparisons, field) if key[-1] != 'UNVERIFIED' else None for field in RATIOS}
               | {f'{side}_{field}': median_field(rows, field)
                  for side, rows in (('baseline', baseline), ('target', target)) for field in ABSOLUTE}
               | {f'{side}_jobs': ' '.join(row['job'] for row in rows)
                  for side, rows in (('baseline', baseline), ('target', target))})


def capacity_rows(groups, jobs):
    probes = {(*group_key(row), int(row['batch'])): row for row in jobs if row['repeat'] == 'capacity'}
    for row in groups:
        if row['metric'] not in ('max_b', 'max_b_dry_lower_bound'):
            continue
        maximum = int(row['value'])
        key = group_key(row)
        fit = probes.get((*key, maximum), {})
        oom = probes.get((*key, maximum + 1), {})
        fit_verified = not maximum or (fit.get('status'), fit.get('competition'), fit.get('replay')) == ('OK', 'CLEAN', 'PASS')
        verified = fit_verified and (oom.get('status'), oom.get('competition')) == ('OOM', 'CLEAN')
        status = ('DRY_RUN_LOWER_BOUND' if row['metric'] == 'max_b_dry_lower_bound' else
                  'CLEAN_BOUNDARY' if verified else 'UNVERIFIED_BOUNDARY')
        yield (dict(zip(IDENTITY, key)) | dict(max_batch=maximum, fit_job=fit.get('job'), oom_job=oom.get('job'),
                                               peak_fit_allocated_gb=fit.get('allocated_gb'),
                                               peak_fit_reserved_gb=fit.get('reserved_gb'),
                                               status=status))


def quality_rows(groups):
    by_arm = defaultdict(dict)
    for row in groups:
        if row['stage'] == '3' and row['metric'] in QUALITY:
            by_arm[group_key(row)][row['metric']] = row
    for key, rows in sorted(by_arm.items()):
        stats = json.loads(rows['accuracy']['notes']) if 'accuracy' in rows else {}
        low, high = stats.get('ci95', (None, None))
        yield (dict(zip(IDENTITY, key)) | {metric: row['value'] for metric, row in rows.items()}
               | {field: stats.get(field) for field in STATISTICS} | dict(ci95_low=low, ci95_high=high,
                  execution=rows.get('suite_turns', {}).get('notes')))


def write_table(root, name, fields, rows, evidence):
    path = root / f'{name}.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('evidence', *fields))
        writer.writeheader()
        writer.writerows(dict(evidence=evidence, **row) for row in rows)
    temporary.replace(path)


def counter_pairs(counters):
    blocks = defaultdict(dict)
    for row in counters:
        if row['repeat'] != 'permission-check':
            blocks[group_key(row, ('group', 'model', 'gpu_uuid', 'batch', 'repeat'))][row['method']] = row
    for (group, model, uuid, batch, repeat), arms in sorted(blocks.items()):
        fused = arms.get('fused')
        if not fused:
            continue
        for method in COUNTER_CONTROLS:
            control = arms.get(method)
            if not control:
                continue
            status = next((arm['status'] for arm in (control, fused) if arm['status'] != 'OK'), None)
            if not status:
                status = ('CONTENDED_OR_UNKNOWN' if fused['competition'] != 'CLEAN' or control['competition'] != 'CLEAN' else
                          'MISMATCHED_WORK' if any(not fused.get(key) or fused[key] != control.get(key)
                                                  for key in (*COUNTER_COORDS, 'input_hash')) else
                          'MATCHED_COUNTERS' if all(arm.get(metric) is not None for metric in COUNTER_METRICS
                                                    for arm in (control, fused)) else 'PARTIAL_COUNTERS')
            metrics = {}
            if status in ('MATCHED_COUNTERS', 'PARTIAL_COUNTERS'):
                for metric in COUNTER_METRICS:
                    left, right = control.get(metric), fused.get(metric)
                    if left is not None and right is not None:
                        if metric.endswith('.pct'):
                            metrics['l2_hit_pp_delta'] = right - left
                        elif left > 0:
                            metrics[metric + '_fused_over_control'] = right / left
            yield dict(group=group, model=model, gpu_uuid=uuid, batch=batch, repeat=repeat, baseline=method,
                       target='fused', status=status, baseline_job=control['job'], target_job=fused['job'],
                       baseline_rows=control.get('physical_rows'), target_rows=fused.get('physical_rows'),
                       **metrics)


def replay_point_coverage(points, measurements):
    by_point = defaultdict(list)
    for row in measurements:
        by_point[group_key(row, PAIR_FIELDS)].append(row)
    for point in points:
        observations = by_point[group_key(point, PAIR_FIELDS)]
        required = int(point['expected_repeats'])
        clean = max((row['repeats'] for row in observations if row['full_batches'] and row['status'] == 'CLEAN'), default=0)
        contended = max((row['repeats'] for row in observations if row['full_batches']
                         and row['status'] == 'CONTENDED_OR_UNKNOWN'), default=0)
        status = ('CLEAN_REPLAY' if clean >= required else
                  'VERIFIED_CONTENDED_OR_UNKNOWN' if clean + contended >= required else
                  'INCOMPLETE_REPLAY' if observations else 'MISSING')
        yield point | dict(clean_repeats=clean, verified_contended_repeats=contended, status=status)


def panel_coverage(plan, capacity, groups, counters, replay=(), online_pairs=(), hardware_pairs=(), points=()):
    bounds = {(row['group'], row['method']): row['status'] for row in capacity}
    for row in plan.get('capacity_panels', ()):
        for method in row['methods']:
            yield dict(panel='capacity', group=row['group'], arm=method,
                       status=bounds.get((row['group'], method), 'MISSING'))
    no_fit = {(row['group'], row['method']) for row in capacity
              if row['status'] == 'CLEAN_BOUNDARY' and row['max_batch'] == 0}
    replays, points_by_arm = defaultdict(list), defaultdict(list)
    for row in replay:
        replays[group_key(row, REPLAY_KEY)].append(row)
    for row in points:
        points_by_arm[group_key(row, REPLAY_KEY)].append(row['status'])
    for row in plan.get('replay_panels', ()):
        group = row['group']
        for base, method, protocol in row['protocols']:
            key = group, base, method, protocol
            observations = replays[key]
            planned_points = set(points_by_arm[key])
            complete = {item['status'] for item in observations
                        if item['full_batches'] and item['repeats'] >= row['repeats']}
            if planned_points:
                status = ('CLEAN_REPLAY' if planned_points == {'CLEAN_REPLAY'} else
                          'VERIFIED_CONTENDED_OR_UNKNOWN' if planned_points <= {'CLEAN_REPLAY', 'VERIFIED_CONTENDED_OR_UNKNOWN'} else
                          'MISSING' if planned_points == {'MISSING'} else 'INCOMPLETE_REPLAY')
            elif protocol in ('same-batch-scaling', 'same-batch-fusion') and observations:
                status = 'OPERATING_POINT_PLAN_MISSING'
            elif 'CLEAN' in complete:
                status = 'CLEAN_REPLAY'
            elif 'CONTENDED_OR_UNKNOWN' in complete:
                status = 'VERIFIED_CONTENDED_OR_UNKNOWN'
            elif (group, base) in no_fit or (group, method) in no_fit:
                status = 'B1_OOM_NO_COMPARISON'
            else:
                status = 'INCOMPLETE_REPLAY' if observations else 'MISSING'
            yield dict(panel=protocol, group=group, arm=f'{base}->{method}', status=status)
    online = {(row['group'], row['method'], row['metric']): row for row in groups if row['stage'] == '2'}
    rates = defaultdict(set)
    for actual in online.values():
        if actual['metric'].startswith('tuned_goodput_'):
            rate = actual['notes'].split()[0].removeprefix('lambda=')
            rates[actual['group'], actual['metric'].removeprefix('tuned_')].add(rate)
    matched = {(row['group'], row['slo'], row['target'], f'{float(row["rate_req_s"]):g}'): row['status']
               for row in online_pairs}
    for row in plan.get('online_panels', ()):
        for method in row['methods']:
            for metric in row['metrics']:
                actual = online.get((row['group'], method, metric))
                if actual:
                    status = 'MEASURED' if actual['notes'].endswith('clean=3/3') else 'INCOMPLETE_HOLDOUT'
                else:
                    status = 'NOT_APPLICABLE_DRY_RUN' if plan['dry_run'] else 'MISSING'
                yield dict(panel=metric, group=row['group'], arm=method,
                           status=status)
        for metric in row['metrics']:
            field = metric.removeprefix('holdout_')
            for method in ('fused', 'narrow2'):
                for rate in sorted(rates[row['group'], field], key=float) or [None]:
                    status = matched.get((row['group'], field, method, rate),
                                         'NOT_APPLICABLE_DRY_RUN' if plan['dry_run'] else 'MISSING')
                    yield dict(panel=f'same-load-{field}', group=row['group'],
                               arm=f'native-pack->{method} lambda={rate or "unselected"}', status=status)
    for group in plan.get('counter_panels', ()):
        flags = {row['metric'] for row in groups if row['stage'] == '5' and row['group'] == group
                 and row['metric'].startswith('NCU_')}
        flags.update(row['status'] for row in counters if row['group'] == group and row['status'].startswith('NCU_'))
        for method in COUNTER_CONTROLS:
            states = {row['status'] for row in hardware_pairs if row['group'] == group and row['baseline'] == method}
            if 'MATCHED_COUNTERS' in states:
                status = 'MATCHED_COUNTERS'
            elif (group, method) in no_fit or (group, 'fused') in no_fit:
                status = 'B1_OOM_NO_COMPARISON'
            else:
                status = ','.join(sorted(states | flags)) or 'MISSING'
            yield dict(panel='hardware-counters', group=group, arm=f'{method}->fused', status=status)


def export(results):
    root = results / 'paper-tables'
    root.mkdir(exist_ok=True)
    environment = json.loads((results / 'environment.json').read_text())
    evidence = ('DRY_RUN' if environment['dry_run'] else 'H100' if environment['devices'] and
                all('H100' in gpu['name'] for gpu in environment['devices']) else 'OTHER_HARDWARE')
    jobs = read_table(results, 'jobs.csv', ('job',))
    groups = read_table(results, 'groups.csv', summary_identity)
    pairs = read_table(results, 'comparisons.csv', ('baseline_job', 'target_job', 'protocol'))
    absolute_fields = tuple(f'{side}_{field}' for side in ('baseline', 'target') for field in ABSOLUTE)
    replay = list(replay_rows(pairs, {row['job']: row for row in jobs}))
    write_table(root, 'replay', (*PAIR_FIELDS, 'status', 'repeats', 'full_batches', *RATIOS, *absolute_fields,
                                 'baseline_jobs', 'target_jobs'), replay, evidence)
    points = list(replay_point_coverage(read_table(results, 'replay-operating-points.csv', PAIR_FIELDS), replay))
    write_table(root, 'replay-point-coverage', (*PAIR_FIELDS, 'expected_repeats', 'clean_repeats',
                                               'verified_contended_repeats', 'status'), points, evidence)
    capacity = list(capacity_rows(groups, jobs))
    write_table(root, 'capacity', (*IDENTITY, 'max_batch', 'peak_fit_allocated_gb', 'peak_fit_reserved_gb',
                                   'status', 'fit_job', 'oom_job'), capacity, evidence)
    online = [row for row in jobs if row['stage'] == '2' and 'lambda-' in row['repeat']]
    fields = (*IDENTITY, 'job', 'repeat', 'requests', 'batch', 'input_hash', 'status', 'competition',
              'arrival_rate_req_s', 'arrival_window_s', 'seed', 'policy_cap', 'mean_latency_s', 'e2e_per_token_p50_ms',
              'tpot_p50_ms', 'ttft_p50_ms', 'tpot_p99_ms', 'ttft_p99_ms', 'e2e_req_min', 'e2e_tok_s',
              'goodput_250_10', 'goodput_250_15', 'goodput_300_15', 'eos_rate', 'output_tokens')
    online_rows = []
    for row in online:
        rate, seed, cap = re.search(r'lambda-([^ ]+?)(?:-seed(\d+)-cap(\d+))?$', row['repeat']).groups()
        online_rows.append({field: row.get(field) for field in fields} |
                           dict(arrival_rate_req_s=rate, seed=seed, policy_cap=cap))
    write_table(root, 'online-trials', fields, online_rows, evidence)
    fields = (*IDENTITY, 'metric', 'value', 'notes')
    write_table(root, 'online-slo', fields, (row for row in groups if row['stage'] == '2'), evidence)
    online_pairs = read_table(results, 'online-pairs.csv',
                              ('group', 'gpu_uuid', 'slo', 'rate_req_s', 'baseline', 'target'))
    write_table(root, 'online-same-load', ONLINE_PAIR_FIELDS, online_pairs, evidence)
    quality = list(quality_rows(groups))
    write_table(root, 'quality', (*IDENTITY, *QUALITY, *STATISTICS, 'execution'), quality, evidence)
    write_table(root, 'quality-ablations', (*IDENTITY, 'metric', 'value', 'notes'),
                (row for row in groups if row['metric'].startswith('quality_contrast_')), evidence)
    plan = results / 'campaign-plan.json'
    if plan.is_file():
        planned = json.loads(plan.read_text())
        seen = {(row['group'], row['method']): row for row in quality}
        blocked = {(row['group'], row['method']): row for row in groups
                   if row['metric'] == 'suite_arm_coverage'}
        coverage = []
        for row in planned['quality_panels']:
            for method in row['methods']:
                result = seen.get((row['group'], method), {})
                turns = result.get('suite_turns')
                scored = 'accuracy' in result
                complete = turns == str(row['turns_per_method']) and (scored or not row['scored'])
                observation = blocked.get((row['group'], method), {})
                details = json.loads(observation.get('notes', '{}'))
                status = 'COMPLETE' if complete else details.get('status', 'PARTIAL' if turns else 'MISSING')
                coverage.append(dict(group=row['group'], method=method, planned_turns=row['turns_per_method'],
                                     measured_turns=turns or observation.get('value'), score_present=scored,
                                     complete=complete, status=status, oom_jobs=','.join(details.get('jobs', ()))))
        write_table(root, 'quality-coverage', ('group', 'method', 'planned_turns', 'measured_turns', 'score_present',
                                               'complete', 'status', 'oom_jobs'), coverage, evidence)
    counter_fields = (*COUNTER_METRICS, *COUNTER_COORDS, 'physical_rows')
    fields = (*IDENTITY, 'job', 'batch', 'repeat', 'input_hash', 'status', 'competition')
    counters = []
    for row in jobs:
        if row['stage'] != '5' or row['repeat'] == 'capacity':
            continue
        counters.append({field: row[field] for field in fields}
                        | (ast.literal_eval(row['ncu_metrics']) if row['ncu_metrics'] else {}))
    write_table(root, 'hardware-counters', (*fields, *counter_fields), counters, evidence)
    hardware_pairs = list(counter_pairs(counters))
    counter_ratios = (*(metric + '_fused_over_control' for metric in COUNTER_METRICS if not metric.endswith('.pct')),
                      'l2_hit_pp_delta')
    write_table(root, 'hardware-comparisons', ('group', 'model', 'gpu_uuid', 'batch', 'repeat', 'baseline', 'target',
                                             'status', 'baseline_job', 'target_job', 'baseline_rows', 'target_rows',
                                             *counter_ratios), hardware_pairs, evidence)
    if plan.is_file():
        write_table(root, 'panel-coverage', ('panel', 'group', 'arm', 'status'),
                    panel_coverage(planned, capacity, groups, counters, replay, online_pairs, hardware_pairs, points), evidence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    export(parser.parse_args().results)
