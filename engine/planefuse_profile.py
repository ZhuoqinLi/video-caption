from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, thread_time

import torch


def stage(enabled, name):
    return torch.profiler.record_function('pf/' + name) if enabled else nullcontext()


class RowPackTiming:
    def __init__(self):
        self.samples = defaultdict(list)

    @staticmethod
    def clock():
        return perf_counter(), thread_time()

    def add(self, batch, native_wall, native_cpu, start, split, end):
        self.samples[batch].append((native_wall + split[0] - start[0], native_cpu + split[1] - start[1],
                                    end[0] - split[0], end[1] - split[1]))

    def save(self, path):
        fields = ('plan_wall_ms', 'plan_thread_ms', 'submit_wall_ms', 'submit_thread_ms')
        batches = {}
        for batch, samples in sorted(self.samples.items()):
            batches[batch] = {'calls': len(samples)}
            for name, seconds in zip(fields, zip(*samples)):
                values = sorted(value * 1000 for value in seconds)
                batches[batch][name] = dict(total=sum(values), mean=sum(values) / len(values),
                                            p50=median(values), p95=values[(95 * len(values) - 1) // 100])
        path.write_text(json.dumps(batches, indent=2) + '\n')


class PhaseProfile:
    def __init__(self, early=False):
        self.windows = []
        self.profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=(torch.profiler.schedule(wait=4, warmup=2, active=16, repeat=1) if early else
                      torch.profiler.schedule(wait=256, warmup=4, active=32, repeat=5)),
            on_trace_ready=self.collect,
        )

    def collect(self, profiler):
        with TemporaryDirectory() as directory:
            trace = Path(directory) / 'trace.json'
            profiler.export_chrome_trace(str(trace))
            self.windows.append(attribute(json.loads(trace.read_text())['traceEvents']))

    def save(self, path, summary):
        merged = defaultdict(lambda: dict(calls=0, cpu_ms=0., gpu_ms=0., gpu_calls=0))
        for window in self.windows:
            for stage_name, stats in window.items():
                stage_totals = merged[stage_name]
                for metric, value in stats.items():
                    stage_totals[metric] = stage_totals.get(metric, 0) + value
        path.write_text(json.dumps(dict(run=summary, windows=len(self.windows), stages=merged), indent=2) + '\n')


def attribute(events):
    stats = defaultdict(lambda: dict(calls=0, cpu_ms=0., gpu_ms=0., gpu_calls=0))
    annotations, launches = defaultdict(list), defaultdict(list)
    for event in events:
        kind, name = event.get('cat'), event.get('name', '')
        if kind == 'user_annotation' and (name.startswith('pf/') or name.startswith('ProfilerStep')):
            label = name.removeprefix('pf/') if name.startswith('pf/') else 'sampled_wall'
            stats[label]['calls'] += 1
            stats[label]['cpu_ms'] += event['dur'] / 1000
            if label != 'sampled_wall':
                annotations[event['pid'], event['tid']].append((event['ts'], event['ts'] + event['dur'], label))
        elif kind in ('cuda_runtime', 'cuda_driver') and 'correlation' in event.get('args', {}):
            launches[event['pid'], event['tid']].append((event['ts'], event['args']['correlation'], name,
                                                        event.get('dur', 0)))
    labels = {}
    for thread, operations in launches.items():
        ranges = iter(sorted(annotations[thread], key=lambda item: (item[0], -item[1])))
        upcoming, active = next(ranges, None), []
        for stamp, correlation, name, duration in sorted(operations):
            while upcoming is not None and upcoming[0] <= stamp:
                while active and active[-1][1] <= upcoming[0]:
                    active.pop()
                active.append(upcoming)
                upcoming = next(ranges, None)
            while active and active[-1][1] <= stamp:
                active.pop()
            labels[correlation] = active[-1][2] if active else 'unattributed'
            if name in ('cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaEventSynchronize',
                        'cuStreamSynchronize', 'cuCtxSynchronize', 'cuEventSynchronize'):
                bucket = stats[labels[correlation]]
                bucket['cuda_sync_ms'] = bucket.get('cuda_sync_ms', 0.) + duration / 1000
                bucket['cuda_sync_calls'] = bucket.get('cuda_sync_calls', 0) + 1
    for event in events:
        if event.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            label = labels.get(event.get('args', {}).get('correlation'), 'unattributed')
            stats[label]['gpu_ms'] += event['dur'] / 1000
            stats[label]['gpu_calls'] += 1
    return stats
