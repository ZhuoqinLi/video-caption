import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch
import triton

import huginn_rows
from huginn_rows import HuginnRows, Packed
from ouro_rows import row_attention
from planefuse_rows import recurrent_rows


class SnapshotComplete(Exception):
    pass


class CaptureKernel:
    def __init__(self, destination, fused, unfused):
        self.destination, self.fused, self.unfused = destination, fused, unfused

    def __getitem__(self, grid):
        def capture(query, keys, values, queries, slots, bounds, counts, output,
                    width, heads, dim, block_dim, **kwargs):
            assert grid == (self.fused.grid, heads) and width == self.fused.width
            for actual, expected in zip((queries, slots, bounds, counts),
                                        (self.fused.queries, self.fused.keys, self.fused.bounds, self.fused.counts)):
                assert torch.equal(actual, expected)
            snapshot = dict(keys=keys.cpu(), values=values.cpu(), heads=heads, dim=dim)
            indices = {node: index for index, node in enumerate(self.fused.nodes)}
            for name, plan in (('fused', self.fused), ('unfused', self.unfused)):
                permutation = [indices[node] for node in plan.nodes]
                snapshot[name] = dict(query=query[permutation].cpu(), queries=plan.queries.cpu(),
                                      slots=plan.keys.cpu(), bounds=plan.bounds.cpu(), counts=plan.counts.cpu(),
                                      permutation=permutation, grid=plan.grid, width=plan.width)
            temporary = self.destination.with_suffix('.tmp')
            torch.save(snapshot, temporary)
            temporary.replace(self.destination)
            print(json.dumps(dict(fused_rows=self.fused.grid, unfused_rows=self.unfused.grid,
                                  query_cells=len(indices), heads=heads, head_dim=dim)), flush=True)
            raise SnapshotComplete
        return capture


def capture(destination, serving_args, minimum_advance, expected_batch):
    class CaptureRows(HuginnRows):
        plans = None
        configurations = 0

        def configure(self, *args, **kwargs):
            super().configure(*args, **kwargs)
            self.steps = 0
            self.configurations += 1

        def advance(self, rows, requests):
            self.steps += 1
            if (self.configurations > 1 and self.steps >= minimum_advance and rows and len(requests) == expected_batch
                    and self.compact and self.fuse_recurrent_rows):
                common = (rows, requests, self.capacity, self.compact.depth_map, False)
                fused, unfused = (recurrent_rows(*common, fuse, self.compact) for fuse in (True, False))
                if len(fused) < len(unfused):
                    self.plans = Packed(fused), Packed(unfused)
            return super().advance(rows, requests)

        def blocks(self, hidden, layers, banks, plan):
            if self.plans is None or banks is not self.core_bank:
                return super().blocks(hidden, layers, banks, plan)
            previous = huginn_rows.row_attention
            huginn_rows.row_attention = CaptureKernel(destination, *self.plans)
            try:
                return super().blocks(hidden, layers, banks, plan)
            finally:
                huginn_rows.row_attention = previous

    sys.argv[1:] = serving_args
    huginn_rows.HuginnRows = CaptureRows
    from ouro_serve import main
    try:
        main()
    except SnapshotComplete:
        return
    raise RuntimeError(f'No eligible {expected_batch}-request grouped decode step found')


def measure(snapshot_path, selected, benchmark=False):
    snapshot = torch.load(snapshot_path, weights_only=True)
    keys, values = (snapshot[name].cuda() for name in ('keys', 'values'))
    heads, dim = snapshot['heads'], snapshot['dim']
    plans = {arm: {name: value.cuda() if torch.is_tensor(value) else value
                   for name, value in snapshot[arm].items()} for arm in ('fused', 'unfused')}
    outputs = {arm: torch.empty_like(plan['query']) for arm, plan in plans.items()}

    def launch(arm):
        plan = plans[arm]
        row_attention[(plan['grid'], heads)](plan['query'], keys, values, plan['queries'], plan['slots'],
                                            plan['bounds'], plan['counts'], outputs[arm], plan['width'],
                                            heads, dim, triton.next_power_of_2(dim), num_warps=4)

    for arm in plans:
        launch(arm)
    first, second = (outputs[arm][sorted(range(len(plans[arm]['permutation'])),
                                        key=plans[arm]['permutation'].__getitem__)].float() for arm in plans)
    torch.testing.assert_close(first, second, atol=2e-3, rtol=2e-2)
    print(json.dumps(dict(fused_rows=plans['fused']['grid'], unfused_rows=plans['unfused']['grid'],
                          query_cells=first.size(0), max_abs=(first - second).abs().max().item())), flush=True)
    if benchmark:
        graphs, samples = {}, {arm: [] for arm in plans}
        launches = 32
        for arm in plans:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(launches):
                    launch(arm)
            graphs[arm] = graph
        for trial in range(20):
            order = tuple(graphs) if trial % 2 == 0 else tuple(reversed(graphs))
            for arm in order:
                graph = graphs[arm]
                graph.replay()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[arm].append(start.elapsed_time(end) * 1000 / launches)
        medians = {arm: median(times) for arm, times in samples.items()}
        print(json.dumps(dict(heads=heads, head_dim=dim, launches_per_trial=launches,
                              median_us=medians, samples_us=samples,
                              speedup=medians['unfused'] / medians['fused'])), flush=True)
        return
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push('planefuse_dram')
    try:
        launch(selected)
    finally:
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('capture', 'measure', 'benchmark'))
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--minimum-advance', type=int, default=96)
    parser.add_argument('--expected-batch', type=int, default=3)
    parser.add_argument('--arm', choices=('fused', 'unfused'), default='fused')
    args, remaining = parser.parse_known_args()
    if args.mode == 'capture':
        capture(args.snapshot, remaining, args.minimum_advance, args.expected_batch)
    else:
        if remaining:
            parser.error(f'unrecognized arguments: {remaining}')
        measure(args.snapshot, args.arm, benchmark=args.mode == 'benchmark')
