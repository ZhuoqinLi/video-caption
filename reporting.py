import argparse
import csv
import json
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def read_table(root, name, keys):
    path = root / name
    if not path.is_file():
        return []
    with path.open(newline='') as handle:
        identity = keys if callable(keys) else lambda row: tuple(row[key] for key in keys)
        unique = {identity(row): row for row in csv.DictReader(handle)}
    return list(unique.values())


def summary_identity(row):
    metric, notes = row['metric'], row['notes']
    coordinate = (notes.split(';', 1)[0] if metric.startswith('common_rate_') or 'CI95=' in notes else
                  notes.split('; n=', 1)[0] if metric == 'overload_observed' else
                  notes if row['stage'] == '5' else '')
    return row['stage'], row['group'], row['gpu_uuid'], metric, row['method'], coordinate


def number(value, precision=2):
    return f'{float(value):.{precision}f}' if value not in (None, '') else '-'


def offline_slo_frontiers(pairs, field):
    protocol = 'cohort-goodput_' + field.removeprefix('gp_').removesuffix('_x')
    measurements = defaultdict(dict)
    for row in pairs:
        if row['baseline'] == 'native-pack' and row['protocol'] == protocol and row[field]:
            key = (row['target'], row['group'], row['gpu_uuid'], row['baseline_batch'], row['target_batch'])
            measurements[key][row['repeat']] = float(row[field])
    best = {}
    for (method, group, uuid, left, right), repeats in sorted(measurements.items()):
        point = median(repeats.values()), group, left, right, len(repeats)
        if method not in best or point[0] > best[method][0]:
            best[method] = point
    return best


def report(root):
    root = Path(root)
    environment = json.loads((root / 'environment.json').read_text())
    path = root / 'failures.json'
    failures = json.loads(path.read_text()) if path.is_file() else []
    score_failures = root / 'scoring_failures.json'
    if score_failures.is_file():
        failures.extend(json.loads(score_failures.read_text()))
    jobs = read_table(root, 'jobs.csv', ('job',))
    pairs = read_table(root, 'comparisons.csv', ('baseline_job', 'target_job', 'protocol'))
    groups = read_table(root, 'groups.csv', summary_identity)
    online_pairs = read_table(root, 'online-pairs.csv', ('group', 'gpu_uuid', 'slo', 'rate_req_s', 'target'))
    counts = Counter(row['status'] for row in jobs)
    checks = Counter(row['competition'] for row in jobs)
    replay = Counter(row['replay'] for row in jobs)
    devices = environment['devices']
    hardware = '/'.join(sorted({gpu['name'] for gpu in devices}))
    lines = ['[HEADER]', 'PlaneFuse / ' + ('DRY-RUN (not performance evidence)' if environment['dry_run'] else hardware),
             f'GPUs={len(devices)} code={environment["code"]} Python={environment["python"]} '
             f'rowpack={environment["rowpack"]}',
             *(f'GPU{gpu["index"]}: {gpu["name"]} {gpu["mib"]} MiB driver {gpu["driver"]}' for gpu in devices),
             f'Jobs={len(jobs)} status={dict(counts)}', f'Competition={dict(checks)} Replay={dict(replay)}',
             f'Group failures={len(failures)}', '', '[EXECUTIVE HIGHLIGHTS]',
             'Capacity (OOM boundary; dry-run rows are lower bounds): AR / Fill / Pack -> PlaneFuse']
    timed = [row for row in jobs if row.get('model_load_s') and row.get('child_wall_s') and row.get('elapsed_s')]
    if timed:
        gpu_wall = sum(float(row['child_wall_s']) for row in timed)
        loaded = sum(float(row['model_load_s']) for row in timed)
        warmed = sum(float(row.get('warmup_s') or 0) for row in timed)
        served = sum(float(row['elapsed_s']) for row in timed)
        lines.insert(lines.index('[EXECUTIVE HIGHLIGHTS]') - 1,
                     f'Child wall shares: model load {loaded/gpu_wall:.1%}, warmup {warmed/gpu_wall:.1%}, '
                     f'serving {served/gpu_wall:.1%} (n={len(timed)})')
    packages = environment.get('packages', {})
    lines.insert(3, ' '.join(f'{name}={version}' for name, version in packages.items()))
    parity = [row for row in groups if row['metric'] == 'cpp_greedy_parity']
    if parity:
        lines.insert(3, 'C++ / Python serving parity PASS: ' + ', '.join(sorted(row['group'] for row in parity)))
    schedule_path = root / 'dispatch.json'
    if schedule_path.exists():
        schedule = json.loads(schedule_path.read_text())
        expected_path = root / 'planned-groups.json'
        if expected_path.exists():
            planned = json.loads(expected_path.read_text())
            passed = Counter(str(task['stage']) for task in schedule if task['error'] is None)
            lines.insert(6, 'Groups finished without errors: ' + ' '.join(
                f'S{stage} {passed[stage]}/{total}' for stage, total in sorted(planned.items())))
        span = max((task['end_s'] for task in schedule), default=0.)
        if (root / 'telemetry-history').exists():
            lines.insert(lines.index('[EXECUTIVE HIGHLIGHTS]') - 1,
                         'Dispatch and GPU busy samples are for this invocation; see telemetry-history/ for prior runs.')
        for gpu in devices:
            work = [task for task in schedule if task['uuid'] == gpu['uuid']]
            active = sum(task['end_s'] - task['begin_s'] for task in work)
            tail = span - max((task['end_s'] for task in work), default=0.)
            assigned = 100 * active / span if span else 0.
            lines.insert(lines.index('[EXECUTIVE HIGHLIGHTS]') - 1,
                         f'GPU{gpu["index"]} dispatch: {len(work)} groups, assigned {assigned:.1f}%, idle tail {tail:.1f}s')
    telemetry = defaultdict(list)
    for sample in read_table(root, 'gpu-samples.csv', ('uuid', 'elapsed_s')):
        if sample['gpu_busy_pct'].isdigit():
            telemetry[sample['uuid']].append(int(sample['gpu_busy_pct']))
    for gpu in devices:
        samples = telemetry[gpu['uuid']]
        if samples:
            lines.insert(lines.index('[EXECUTIVE HIGHLIGHTS]') - 1,
                         f'GPU{gpu["index"]} device busy: median {median(samples):g}%, '
                         f'idle samples {samples.count(0)}/{len(samples)} (includes other processes)')
    capacity = defaultdict(dict)
    for row in groups:
        if row['metric'].startswith('max_b'):
            capacity[row['group'], row['gpu_uuid']][row['method']] = row['value']
    for (group, uuid), sizes in sorted(capacity.items()):
        native = '/'.join(sizes.get(method, '-') for method in ('native-ar', 'native-fill', 'native-pack'))
        lines.append(f'{group} {uuid[-8:]}: {native} -> {sizes.get("fused", "-")} '
                     f'(narrow2={sizes.get("narrow2", "-")} narrow1={sizes.get("narrow1", "-")})')
    clean = [row for row in pairs if row['competition'] == 'CLEAN' and row['decode_x']]
    anchors = defaultdict(dict)
    for row in clean:
        if row['target'] == 'fused' and row['protocol'] in ('best-tested-throughput', 'best-tested-e2e', 'same-batch-fusion'):
            key = row['group'], row['baseline'], row['baseline_batch'], row['target_batch'], row['protocol']
            anchors[key][row['repeat']] = row
    lines.append('Replay anchors (decode x / E2E x; matching tape and UUID):')
    for (group, baseline, left, right, protocol), repeats in sorted(anchors.items()):
        ratios = [median(float(row[field]) for row in repeats.values()) for field in ('decode_x', 'e2e_x')]
        tag = 'E2E-selected' if protocol == 'best-tested-e2e' else 'fused rows' if protocol == 'same-batch-fusion' else 'decode-selected'
        lines.append(f'{group} vs {baseline} B{left}->B{right}: {ratios[0]:.2f}x/{ratios[1]:.2f}x n={len(repeats)} ({tag})')
    if not anchors:
        lines.append('No clean paired timing yet.')
    if any(row['stage'] == '3' and row['metric'] == 'accuracy' for row in groups):
        lines.append('Full-suite scores: native-pack -> each arm (gap in percentage points):')
        scores = defaultdict(dict)
        for row in groups:
            if row['stage'] == '3' and row['metric'] == 'accuracy':
                scores[row['group']][row['method']] = float(row['value'])
        for group, arms in sorted(scores.items()):
            if {'native-pack', 'fused', 'narrow2'} <= arms.keys():
                native = arms['native-pack']
                lines.append(f'{group}: native-pack {100 * native:.2f} -> '
                             + ' / '.join(f'{arm} {100 * arms[arm]:.2f} ({100 * (arms[arm] - native):+.2f}pp)'
                                          for arm in ('fused', 'narrow2', 'narrow1', 'mid2', 'native-ar') if arm in arms))
    served = defaultdict(dict)
    for row in groups:
        if row['stage'] == '2' and row['metric'].startswith('holdout_goodput_') and row['notes'].endswith('clean=3/3'):
            served[row['group'], row['gpu_uuid'], row['metric']][row['method']] = float(row['value'])
    lines.append('Online own-peak holdout (rates may differ): PackLoop -> PlaneFuse joint-SLO req/min:')
    for (group, uuid, metric), measured in sorted(served.items()):
        if 'native-pack' not in measured or 'fused' not in measured:
            continue
        native, fused = measured['native-pack'], measured['fused']
        ratio = f' {fused/native:.2f}x' if native else ''
        lines.append(f'{group} {uuid[-8:]} {metric.removeprefix("holdout_goodput_")}: {native:.2f}->{fused:.2f}{ratio}')
    lines.append('Online same offered load (three clean paired seeds):')
    for row in online_pairs:
        if row['status'] == 'MATCHED':
            lines.append(f'{row["group"]} {row["slo"].removeprefix("goodput_")} {row["target"]} '
                         f'{number(row["rate_req_s"], 3)} req/s cap {row["baseline_cap"]}->{row["target_cap"]}')
            lines.append(f'  {number(row["baseline_req_min"])}->{number(row["target_req_min"])} req/min '
                         f'delta={number(row["delta_req_min"])} ratio={number(row["goodput_x"])}x')
    if online_pairs:
        lines.append(f'Same-load outcomes: {dict(Counter(row["status"] for row in online_pairs))}')
    for field, label in (('gp_250_10_x', '250ms/10s'), ('gp_250_15_x', '250ms/15s'),
                         ('gp_300_15_x', '300ms/15s')):
        for method, (ratio, group, left, right, repeats) in offline_slo_frontiers(clean, field).items():
            lines.append(f'Cohort {label} {method}: {ratio:.2f}x vs PackLoop B{left}->{right} '
                         f'n={repeats} ({group})')
    lines.extend(('', '[STAGE 1–5 COMPACT TABLES]'))
    stage_tables = {1: 'capacity.csv / replay.csv', 2: 'online-trials.csv / online-slo.csv / online-same-load.csv',
                    3: 'quality.csv / quality-coverage.csv / quality-ablations.csv', 4: 'capacity.csv / replay.csv',
                    5: 'hardware-counters.csv / hardware-comparisons.csv'}
    for stage in range(1, 6):
        lines.append(f'--- S{stage} ---')
        selected = [row for row in jobs if row['stage'] == str(stage)]
        lines.append(f'Status: {dict(Counter(row["status"] for row in selected))}')
        lines.append(f'Full rows in paper-tables/: {stage_tables[stage]}')
        if stage == 5:
            for row in (row for row in groups if row['stage'] == '5' and not row['metric'].startswith('max_b')):
                lines.append(f'{row["group"]} {row["metric"]}={number(row["value"], 4)} {row["notes"]}')
    if failures:
        lines.extend(('', '[INCOMPLETE]', *failures))
    text = '\n'.join(part for line in lines for part in (textwrap.wrap(line, width=100) or [''])) + '\n'
    temporary = root / 'FINAL_SCREENSHOT_REPORT.tmp'
    temporary.write_text(text)
    temporary.replace(root / 'FINAL_SCREENSHOT_REPORT.txt')
    dashboard(root, environment, counts, clean, capacity)


def dashboard(root, environment, counts, pairs, capacity):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plot

    figure, axes = plot.subplots(2, 2, figsize=(14, 8), layout='constrained')
    hardware = '/'.join(sorted({gpu['name'] for gpu in environment['devices']}))
    title = 'PlaneFuse | ' + ('Dry-run, not performance evidence' if environment['dry_run'] else hardware)
    figure.suptitle(title)
    axes[0, 0].bar(list(counts), list(counts.values()))
    axes[0, 0].set_title('Job outcomes')
    axes[0, 0].tick_params(axis='x', labelrotation=15)
    for axis, field, label in ((axes[0, 1], 'decode_x', 'Matched decode speedup'),
                               (axes[1, 0], 'e2e_x', 'Matched end-to-end speedup')):
        for index, method in enumerate(('native-ar', 'native-pack', 'unfused')):
            samples = [float(row[field]) for row in pairs if row['baseline'] == method and row[field]
                       and row['target'] == 'fused']
            axis.scatter([index] * len(samples), samples, alpha=.4)
        axis.set_xticks(range(3), ('AR', 'PackLoop', 'Unfused'))
        axis.axhline(1, color='grey', linestyle='--')
        axis.set_title(label)
    axis = axes[1, 1]
    for methods in capacity.values():
        if 'native-pack' in methods and 'fused' in methods:
            axis.scatter(float(methods['native-pack']), float(methods['fused']), color='tab:orange', alpha=.45)
    axis.set(xlabel='PackLoop batch', ylabel='PlaneFuse batch', title='Measured capacity')
    figure.savefig(root / 'h100_summary_dashboard.png', dpi=230)
    plot.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    report(parser.parse_args().results)
