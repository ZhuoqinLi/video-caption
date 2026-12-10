import csv
import json
import unittest
from collections import defaultdict
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import patch

from dispatch import archive_telemetry, dispatch, gpu_telemetry
from paper_tables import COUNTER_METRICS, capacity_rows, counter_pairs, export, panel_coverage, replay_point_coverage, replay_rows
from reporting import offline_slo_frontiers, report, summary_identity
from run_h100 import HOLDOUT_SEEDS, Runner, campaign_plan, cohort_size, complete_suite, discover, poisson, poisson_window, prepare_ruler_shards, quality_methods, read_ncu, refinement_points, same_load_pair, stage_tasks
from scoring import bbh_score, paired
from worker import digest, equal_replay, meets_slo, prefill_schedule, profile_work_hash, warmup_entries
from workloads import COUNTS, LONGBENCH, RULER, quality, quality_shards, reference_requests, spider_schema


class HarnessTests(unittest.TestCase):
    def test_dispatch_runs_ready_groups_without_waiting_for_cpu_preparation(self):
        prerequisite = Future()
        order = []

        def heavy(gpu, name):
            order.append(name)

        def ready(gpu, name):
            order.append(name)
            prerequisite.set_result(None)

        groups = [(3, ('ruler',), heavy), (1, ('replay',), ready)]
        with TemporaryDirectory() as directory:
            failures = dispatch([{'uuid': 'gpu-a'}], groups, Path(directory), lambda stage: None,
                                {'[3,"ruler"]': (prerequisite,)})
        self.assertEqual(failures, [])
        self.assertEqual(order, ['replay', 'ruler'])

    def test_ruler_preparation_reuses_context_task_per_tokenizer(self):
        runner = object.__new__(Runner)
        runner.paths = {'huginn-t32': 'shared', 'huginn-t64': 'shared'}
        runner.revisions = dict.fromkeys(runner.paths)
        runner.args = SimpleNamespace(asset_dir='assets')
        with TemporaryDirectory() as directory, patch('run_h100.ruler_task'), patch('run_h100.ThreadPoolExecutor') as executor:
            runner.output = Path(directory)
            groups = [(3, (model, 'ruler', 16384, 'G', ('niah',)), None) for model in runner.paths]
            dependencies = prepare_ruler_shards(runner, groups, executor)
            self.assertEqual(len(dependencies), 2)
            executor.submit.assert_called_once()

    def test_eight_workers_fill_and_resume_with_uuid_affinity(self):
        devices = [{'uuid': f'gpu-{index}'} for index in range(8)]
        barrier = Barrier(8, timeout=5)
        active, seen = set(), {}
        lock = Lock()

        def work(gpu, identifier):
            with lock:
                self.assertNotIn(gpu['uuid'], active)
                active.add(gpu['uuid'])
                seen[identifier] = gpu['uuid']
            if identifier < 8:
                barrier.wait()
            with lock:
                active.remove(gpu['uuid'])

        groups = [(1 + index % 5, (index,), work) for index in range(19)]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(dispatch(devices, groups, root, lambda stage: None), [])
            self.assertEqual(len({seen[index] for index in range(8)}), 8)
            self.assertEqual(len(seen), 19)
            original = seen.copy()
            self.assertEqual(dispatch(devices[::-1], groups, root, lambda stage: None), [])
            self.assertEqual(seen, original)

    def test_matched_replays_fill_every_batch_on_both_arms(self):
        self.assertEqual(cohort_size([127, 131]), 127 * 131)
        self.assertEqual(cohort_size([1, 5]), 25)
        self.assertEqual(cohort_size([1, 3, 8]), 24)
        self.assertEqual(cohort_size([1, 2], dry=True), 2)
        self.assertIn(9, refinement_points({8: {'speed': 2}, 16: {'speed': 1}}, 32, ('speed',)))

    def test_full_long_suites_and_b1_anchor_are_partitioned_not_sampled(self):
        for name, expected in (('ruler', RULER), ('longbench', LONGBENCH), ('gsm8k-b1', range(8)),
                               ('gsm8k', range(8)), ('math500', range(8)), ('bbh', range(8)), ('spider', range(8))):
            shards = quality_shards(name)
            self.assertEqual(len(shards), 8)
            self.assertEqual(complete_suite(shards), set(expected))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            complete_suite((['same'], ['same']))
        with patch('workloads.tokenizer'), patch('workloads.render', return_value=[123]):
            entries = [quality('gsm8k', '', None, '', 4096, True, shard)
                       for shard in quality_shards('gsm8k', dry=True)]
        self.assertEqual(complete_suite([row['id'] for row in shard] for shard in entries), {'gsm8k/0', 'gsm8k/1'})

    def test_formal_math_shards_cover_every_official_request(self):
        total = COUNTS['math500']
        records = [{'problem': f'problem {index}', 'answer': '42'} for index in range(total)]
        with patch('workloads.raw_dataset', return_value=records), patch('workloads.tokenizer'), \
             patch('workloads.render', return_value=[42]):
            shards = [quality('math500', 'fixture', None, 'assets', 4096, shard=shard)
                      for shard in quality_shards('math500')]
        self.assertEqual(complete_suite([row['id'] for row in shard] for shard in shards),
                         {f'math500/{index}' for index in range(total)})
        self.assertLessEqual(max(map(len, shards)) - min(map(len, shards)), 1)

    def test_single_token_eos_is_eligible_for_joint_slo(self):
        self.assertTrue(meets_slo({'ttft_s': 3, 'tpot_s': None}, 250, 10))
        self.assertFalse(meets_slo({'ttft_s': 11, 'tpot_s': None}, 250, 10))
        self.assertFalse(meets_slo({'ttft_s': 3, 'tpot_s': .251}, 250, 10))

    def test_free_generation_reuses_slots_before_the_prior_batch_drains(self):
        replay = prefill_schedule({'online': False, 'replay': True})
        offline = prefill_schedule({'online': False, 'replay': False})
        online = prefill_schedule({'online': True, 'replay': False, 'prefill_quantum': 1})
        self.assertTrue(replay['prefill_cohort_only'])
        self.assertFalse(offline['prefill_cohort_only'])
        self.assertTrue(offline['prefill_startup_batch'])
        self.assertFalse(online['prefill_startup_batch'])
        self.assertEqual({mode['prefill_chunk_size'] for mode in (replay, offline, online)}, {512})

    def test_quality_aggregation_does_not_treat_partial_shard_as_full_suite(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=True)
        runner.summary = None
        recorded = []
        runner.emit = lambda _, row: recorded.append(row)

        def shard(index):
            request = f'gsm8k/{index}'
            return dict(ids=[request], uuid=f'gpu-{index}', dataset='gsm8k', suite='fixture', model='huginn-t32', sampler='G',
                        arms={method: dict(matches=int(method == 'native-pack' or index == 0),
                                          scores={request: int(method == 'native-pack' or index == 0)},
                                          runs=[dict(requests=1, output_tokens=4, elapsed_s=2., prefill_s=.5,
                                                     eos_rate=index, competition='CLEAN')])
                              for method in quality_methods('huginn-t32', 'gsm8k', 'G')})

        with self.assertRaisesRegex(ValueError, 'coverage 1/2'):
            runner.summarize_quality([shard(0)])
        self.assertEqual(recorded, [])
        runner.summarize_quality([shard(0), shard(1)])
        fused = next(row for row in recorded if row['method'] == 'fused' and row['metric'] == 'accuracy')
        self.assertEqual(fused['gpu_uuid'], 'multi-uuid-shards')
        self.assertEqual(fused['value'], 0.5)
        self.assertEqual(json.loads(fused['notes'])['n'], 2)
        throughput = next(row for row in recorded if row['method'] == 'fused' and row['metric'] == 'suite_e2e_tok_s_per_gpu')
        self.assertEqual(throughput['value'], 2.)

    def test_quality_keeps_complete_compact_scores_when_native_ooms(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=True, asset_dir='fixtures')
        runner.paths = {'huginn-t32': 'fixture'}
        runner.revisions = {'huginn-t32': None}
        runner.capacity = lambda *_: 0
        offered = [dict(id=f'gsm8k/{index}', token_ids=[index, 2]) for index in range(2)]
        records = []
        runner.summary, runner.emit = None, lambda _, row: records.append(row)
        with TemporaryDirectory() as directory:
            runner.output = Path(directory)
            trace = runner.output / 'result.jsonl'
            trace.write_text(''.join(json.dumps(dict(id=row['id'], prompt_hash=digest(row['token_ids']),
                                                     confirmed_ids=[3])) + '\n' for row in offered))

            def launch(gpu, stage, group, model, method, batch, sampler, tokens, entries, **kwargs):
                self.assertEqual(batch, 1)
                self.assertIs(entries, offered)
                metrics = dict(status='OK', artifact=directory, requests=2, output_tokens=2, elapsed_s=1.,
                               prefill_s=.1, eos_rate=1., competition='CLEAN')
                return metrics | dict(status='OOM', job='native-b1-oom') if method == 'native-pack' else metrics

            runner.launch = launch
            with patch('run_h100.quality', return_value=offered):
                result = runner.evaluate({'uuid': 'gpu'}, 'huginn-t32', 'gsm8k', 4096, 'G')
            for arm in result['arms'].values():
                arm['scores'] = {row['id']: 1 for row in offered}
            runner.summarize_quality([result])
        status = next(row for row in records if row['metric'] == 'suite_arm_coverage')
        self.assertEqual(json.loads(status['notes']), {'status': 'B1_OOM', 'jobs': ['native-b1-oom']})
        fused = next(row for row in records if row['metric'] == 'accuracy' and row['method'] == 'fused')
        self.assertEqual(fused['value'], 1.)
        self.assertEqual(json.loads(fused['notes']), {'n': 2, 'shards': 1})
        self.assertFalse(any(row['metric'] == 'free_token_sequence_match' for row in records))

    def test_paper_plan_covers_each_method_on_full_anchor_suites(self):
        args = SimpleNamespace(dry_run=False, models='huginn-t32,ouro-t4', gpus='0,1,2,3,4,5,6,7')
        plan = campaign_plan(args, {3: stage_tasks(args, 3)})
        gsm = next(row for row in plan['quality_panels'] if row['group'] == 'huginn-t32-gsm8k-4096-G')
        self.assertEqual(gsm['turns_per_method'], 1319)
        self.assertEqual(gsm['shards'], 8)
        self.assertEqual(set(gsm['methods']), {'native-pack', 'fused', 'narrow1', 'narrow2', 'native-ar', 'mid2'})
        self.assertNotIn('narrow1', quality_methods('ouro-t4', 'math500', 'S07'))

    def test_scaling_keeps_matched_b1_and_uses_the_unfused_fit(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=True)
        runner.summary = None
        runner.replay_plan = None
        runner.emit = lambda *_: None
        runner.tape = lambda model, context, tokens, count, **kwargs: list(range(count))
        observed = []

        def launch(gpu, stage, group, model, method, batch, sampler, tokens, entries, **kwargs):
            return dict(method=method, batch=batch, status='OOM' if method == 'unfused' and batch == 2 else 'OK',
                        decode_tok_s=float(batch), requests=len(entries))

        def matched(group, stage, baseline, target, protocol):
            self.assertEqual(baseline['requests'], target['requests'])
            self.assertTrue(all(row['requests'] % row['batch'] == 0 for row in (baseline, target)))
            observed.append((protocol, baseline['method'], target['method'], baseline['batch'], target['batch']))

        runner.launch, runner.paired = launch, matched
        runner.scale({'uuid': 'gpu'}, 1, 'huginn-t32', 96, 4, 'S07')
        self.assertIn(('matched-b1', 'native-ar', 'fused', 1, 1), observed)
        self.assertIn(('same-batch-fusion', 'unfused', 'fused', 1, 1), observed)
        self.assertIn(('same-batch-plane-boundary', 'mid2', 'fused', 2, 2), observed)
        self.assertNotIn(('same-batch-fusion', 'unfused', 'fused', 2, 2), observed)

    def test_replay_curve_reports_missing_batch_even_when_other_point_passes(self):
        group = dict(group='offline', baseline='native-ar', target='fused', protocol='same-batch-scaling',
                     model='huginn-t32', stage='1', gpu_uuid='gpu', sampler='S07', tokens_per_request='384')
        points = [group | dict(baseline_batch=str(batch), target_batch=str(batch), requests='24', expected_repeats='3')
                  for batch in (1, 2)]
        runs = [points[0] | dict(full_batches=True, status='CLEAN', repeats=3)]
        coverage = list(replay_point_coverage(points, runs))
        self.assertEqual([row['status'] for row in coverage], ['CLEAN_REPLAY', 'MISSING'])
        plan = dict(replay_panels=[dict(group='offline', repeats=3, protocols=[('native-ar', 'fused', 'same-batch-scaling')])])
        self.assertEqual(next(panel_coverage(plan, [], [], [], runs, points=coverage))['status'], 'INCOMPLETE_REPLAY')

    def test_replay_continues_unrelated_pairs_after_one_worker_fails(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=True)
        runner.summary = runner.replay_plan = None
        runner.emit = lambda *_: None
        runner.tape = lambda *args, **kwargs: [0] * args[3]
        compared = []

        def launch(gpu, stage, group, model, method, batch, sampler, tokens, entries, *, repeat, **kwargs):
            if method == 'native-ar' and repeat.startswith('matched-'):
                raise RuntimeError('AR test worker failed')
            return dict(method=method, status='OK', decode_tok_s=float(batch))

        runner.launch = launch
        runner.paired = lambda group, stage, base, target, protocol: compared.append((base['method'], target['method']))
        with self.assertRaisesRegex(RuntimeError, 'AR test worker failed'):
            runner.scale({'uuid': 'gpu'}, 1, 'huginn-t32', 96, 4, 'S07')
        self.assertIn(('native-pack', 'fused'), compared)
        self.assertNotIn(('native-ar', 'fused'), compared)

    def test_paper_shape_anchors_include_greedy_ouro_and_flyingstart(self):
        args = SimpleNamespace(dry_run=False, models='huginn-t32,ouro-t4', gpus='0,1,2,3,4,5,6,7')
        stages = {stage: stage_tasks(args, stage) for stage in (1, 4)}
        self.assertIn(('huginn-t32', 850, 64, 'G', 'gsm8k'), stages[1])
        for stage, model in ((1, 'huginn-t32'), (4, 'ouro-t4')):
            for context in (256, 1024, 4096):
                self.assertIn((model, context, 128, 'G', 'gsm8k'), stages[stage])
        plan = campaign_plan(args, stages)
        anchor = next(row for row in plan['replay_panels'] if row['group'] == 'ouro-t4-256x128-G-gsm8k-anchor')
        self.assertIn(('native-pack', 'fused', 'same-batch-scaling'), anchor['protocols'])
        self.assertEqual(anchor['repeats'], 4)

    def test_capacity_table_requires_measured_adjacent_oom(self):
        common = dict(stage='1', group='huginn-t32-8192x384-S07', model='huginn-t32', gpu_uuid='gpu', method='fused')
        summary = common | dict(metric='max_b', value='173')
        fit = common | dict(repeat='capacity', job='fit', batch='173', status='OK', competition='CLEAN', replay='PASS')
        oom = common | dict(repeat='capacity', job='oom', batch='174', status='OOM', competition='CLEAN')
        self.assertEqual(next(capacity_rows([summary], [fit, oom]))['status'], 'CLEAN_BOUNDARY')
        self.assertNotEqual(next(capacity_rows([summary], [fit, oom | {'competition': 'CONTENDED'}]))['status'], 'CLEAN_BOUNDARY')

    def test_ncu_comparison_fingerprints_logical_queries_not_packing_order(self):
        root = SimpleNamespace(position=255, token=3, depth=32, parent=None)
        first = SimpleNamespace(position=256, token=5, depth=2, parent=root)
        second = SimpleNamespace(position=257, token=8, depth=8, parent=first)
        expected = profile_work_hash([first, second])
        self.assertEqual(expected, profile_work_hash([second, first]))
        root.token = 4
        self.assertNotEqual(expected, profile_work_hash([first, second]))

    def test_paper_replay_uses_matched_ratios_and_excludes_cross_tape_values(self):
        common = dict(stage='1', group='test', model='huginn-t32', gpu_uuid='gpu', sampler='S07',
                      protocol='matched-b1', baseline='native-ar', target='fused', baseline_batch='1',
                      target_batch='1', requests='24', tokens_per_request='384')
        pair = common | dict(baseline_job='left', target_job='right', decode_x='2.00')
        job = dict(gpu_uuid='gpu', input_hash='same', requests='24', tokens='384', replay='PASS',
                   status='OK', competition='CLEAN')
        jobs = {'left': job | dict(job='left', decode_tok_s='2'), 'right': job | dict(job='right', decode_tok_s='4')}
        row = next(replay_rows([pair], jobs))
        self.assertEqual((row['status'], row['decode_x'], row['target_decode_tok_s']), ('CLEAN', 2., 4.))
        jobs['right']['input_hash'] = 'different'
        self.assertEqual(next(replay_rows([pair], jobs))['status'], 'UNVERIFIED')

    def test_paper_export_marks_missing_quality_cells_without_fake_zeros(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'environment.json').write_text(json.dumps({'dry_run': True, 'devices': []}))
            (root / 'campaign-plan.json').write_text(json.dumps(dict(quality_panels=[
                dict(group='panel', methods=['fused'], turns_per_method=2, scored=True)])))
            export(root)
            with (root / 'paper-tables/quality-coverage.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual((row['evidence'], row['complete'], row['measured_turns']), ('DRY_RUN', 'False', ''))

    def test_paper_replay_coverage_distinguishes_tails_missing_repeats_and_b1_oom(self):
        plan = dict(replay_panels=[dict(group='offline', protocols=[('native-ar', 'fused', 'matched-b1')], repeats=3)])
        observation = dict(group='offline', baseline='native-ar', target='fused', protocol='matched-b1',
                           full_batches=True, repeats=3, status='CLEAN')
        for overrides, expected in (({}, 'CLEAN_REPLAY'), ({'full_batches': False}, 'INCOMPLETE_REPLAY'),
                                    ({'repeats': 2}, 'INCOMPLETE_REPLAY'),
                                    ({'status': 'CONTENDED_OR_UNKNOWN'}, 'VERIFIED_CONTENDED_OR_UNKNOWN')):
            result = next(panel_coverage(plan, [], [], [], [observation | overrides]))
            self.assertEqual(result['status'], expected)
        oom = [dict(group='offline', method='native-ar', status='CLEAN_BOUNDARY', max_batch=0)]
        self.assertEqual(next(panel_coverage(plan, oom, [], []))['status'], 'B1_OOM_NO_COMPARISON')
        self.assertEqual(next(panel_coverage(plan, [], [], []))['status'], 'MISSING')

    def test_panel_coverage_does_not_confuse_no_ncu_permission_with_success(self):
        plan = dict(dry_run=False, capacity_panels=[dict(group='offline', methods=['fused'])],
                    online_panels=[dict(group='online', methods=['fused'], metrics=['holdout_goodput_250_10'])],
                    counter_panels=['profiling'])
        counters = [dict(group='profiling', status='NCU_SKIPPED_NO_PERM')]
        states = {row['group']: row['status'] for row in panel_coverage(plan, [], [], counters)}
        self.assertEqual(states, {'offline': 'MISSING', 'online': 'MISSING', 'profiling': 'NCU_SKIPPED_NO_PERM'})
        online = dict(stage='2', group='online', method='fused', metric='holdout_goodput_250_10')
        for clean, status in ((1, 'INCOMPLETE_HOLDOUT'), (3, 'MEASURED')):
            rows = list(panel_coverage(plan, [], [online | {'notes': f'lambda=1.0; cap=4; clean={clean}/3'}], []))
            self.assertEqual(next(row for row in rows if row['group'] == 'online')['status'], status)

    def test_counter_pairs_require_the_same_work_separately_for_each_control(self):
        template = dict(group='profiling', model='huginn-t32', gpu_uuid='gpu', batch='14', repeat='main',
                        status='OK', competition='CLEAN', input_hash='tape', kernel_count=4, recurrent_block=12,
                        query_rows=100, work_hash='work', **dict.fromkeys(COUNTER_METRICS, 100.))
        counters = [template | dict(method=method, job=method) for method in ('native-fill', 'unfused', 'fused')]
        counters[0]['work_hash'] = 'different'
        pairs = list(counter_pairs(counters))
        plan = dict(counter_panels=['profiling'])
        states = {row['arm']: row['status'] for row in panel_coverage(plan, [], [], counters, hardware_pairs=pairs)}
        self.assertEqual(states, {'native-fill->fused': 'MISMATCHED_WORK', 'unfused->fused': 'MATCHED_COUNTERS'})
        self.assertNotIn('dram__bytes_read.sum_fused_over_control', pairs[0])
        self.assertEqual(pairs[1]['dram__bytes_read.sum_fused_over_control'], 1.)
        native_oom = [dict(group='profiling', method='native-fill', status='CLEAN_BOUNDARY', max_batch=0)]
        self.assertEqual(next(panel_coverage(plan, native_oom, [], []))['status'], 'B1_OOM_NO_COMPARISON')

    def test_same_load_pairs_track_zero_denominator_mismatch_and_partial_seeds(self):
        field = 'goodput_250_15'
        baseline = {seed: {'input_hash': str(seed), 'job': f'b-{seed}', field: 0.} for seed in HOLDOUT_SEEDS}
        target = {seed: row | {'job': f't-{seed}', field: 2.} for seed, row in baseline.items()}
        pair = same_load_pair(baseline, target, field)
        self.assertEqual((pair['status'], pair['baseline_req_min'], pair['delta_req_min'], pair['goodput_x']),
                         ('MATCHED', 0., 2., None))
        seed = HOLDOUT_SEEDS[0]
        self.assertEqual(same_load_pair(baseline, {seed: target[seed]}, field)['status'], 'PARTIAL')
        target[seed]['input_hash'] = 'different'
        self.assertEqual(same_load_pair(baseline, target, field)['status'], 'INPUT_HASH_MISMATCH')
        plan = dict(dry_run=False, online_panels=[dict(group='online', methods=['fused'], metrics=['holdout_' + field])])
        groups = [dict(stage='2', group='online', method='fused', metric='tuned_' + field, notes='lambda=2.5 req/s')]
        observation = dict(group='online', slo=field, target='fused', rate_req_s='2.5', status='PARTIAL')
        coverage = list(panel_coverage(plan, [], groups, [], online_pairs=[observation]))
        self.assertEqual([row['status'] for row in coverage], ['MISSING', 'PARTIAL', 'MISSING'])

    def test_reference_length_records_are_not_forced_tokens(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'sharegpt.jsonl'
            path.write_text(''.join(json.dumps(dict(prompt=prompt, answer=answer)) + '\n'
                                    for prompt, answer in [('usable', 'abc'), ('long', 'x' * 257), ('empty', '')]))
            with patch('workloads.tokenizer') as tokenizer, patch('workloads.render', return_value=[1, 2]):
                tokenizer.return_value.encode.side_effect = lambda answer, **_: list(answer)
                self.assertEqual(reference_requests('', None, path), [
                    {'id': 'sharegpt/0', 'token_ids': [1, 2], 'max_new_tokens': 3}])

    def test_replay_ncu_sums_per_recurrent_block(self):
        text = ('ID,dram__bytes_read.sum,lts__t_sectors_op_read.sum,lt'
                's__t_sector_op_read_hit_rate.pct,gpu__time_duration.sum\n'
                ',byte,sector,%,ns\n0,100,10,20,1\n1,200,30,40,2\n')
        result = read_ncu(text)
        self.assertEqual(result['kernel_count'], 2)
        self.assertEqual(result['dram__bytes_read.sum'], 300)
        self.assertEqual(result['lts__t_sector_op_read_hit_rate.pct'], 35)
        incomplete = read_ncu(text.replace('1,200,30,40,2', '1,200,30,N/A,2'))
        self.assertEqual(incomplete['kernel_count'], 2)
        self.assertEqual(incomplete['dram__bytes_read.sum'], 300)
        self.assertIsNone(incomplete['lts__t_sector_op_read_hit_rate.pct'])

    def test_noninferiority_is_not_mcnemar_nonsignificance(self):
        stats = paired({str(i): 1 for i in range(12)},
                       {str(i): int(i > 0) for i in range(12)}, repeats=100)
        self.assertEqual(stats['mcnemar_p'], 1.)
        self.assertFalse(stats['noninferiority']['0.05'])

    def test_bbh_scores_reasoning_final_answer_and_exact_label(self):
        self.assertEqual(bbh_score('Reasoning. So the answer is (C).\n', '(C)'), 1)
        self.assertEqual(bbh_score('False', 'false'), 1)
        self.assertEqual(bbh_score('reasoning mentions (C), final answer: (D).', '(C)'), 0)

    def test_spider_uses_original_names_without_global_wildcard(self):
        schema = dict(table_names_original=['User', 'Media'], column_names_original=[[-1, '*'], [0, 'UserID'], [1, 'File']],
                      column_types=['text', 'number', 'text'])
        self.assertEqual(spider_schema(schema), 'User (UserID number)\nMedia (File text)')

    def test_task_macro_bootstrap_follows_task_macro_point(self):
        baseline = {'a0': 0, 'b0': 0, 'b1': 0, 'b2': 0}
        target = baseline | {'a0': 1}
        tasks = {key: key[0] for key in baseline}
        stats = paired(baseline, target, repeats=100, strata=tasks)
        self.assertEqual(stats['delta'], .5)
        self.assertEqual(stats['ci95'], [.5, .5])

    def test_capacity_search_passes_conventional_batch_limits(self):
        tested = []

        def probe(batch):
            tested.append(batch)
            return {'status': 'OK' if batch <= 173 else 'OOM', 'competition': 'CLEAN'}

        maximum, successful = discover(probe)
        self.assertEqual(maximum, 173)
        self.assertIn(256, tested)
        self.assertIn(173, successful)
        self.assertIn(174, tested)

    def test_online_tunes_batch_and_rate_and_keeps_healthy_arms_when_one_fails(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=False, asset_dir='fixtures')
        runner.paths, runner.revisions = {'huginn-t32': 'fixture'}, {'huginn-t32': None}
        runner.summary, runner.online_pairs = 'summary', 'online-pairs'
        recorded, trials = [], []
        runner.emit = lambda path, row: recorded.append(row) if path == runner.summary else None

        def capacity(gpu, stage, group, model, method, *args, **kwargs):
            if method == 'narrow2':
                raise RuntimeError('simulated interrupted capacity')
            return (1, 4)

        runner.capacity = capacity
        with TemporaryDirectory() as directory:
            artifact = Path(directory)

            def launch(gpu, stage, group, model, method, batch, sampler, tokens, entries, *, repeat, **kwargs):
                _, rate, seed, cap = repeat.split('-')
                rate, seed, cap = float(rate), int(seed[4:]), int(cap[3:])
                trials.append((method, rate, seed, cap))
                slow = rate >= .125
                traces = [dict(id=row['id'], latency_s=60. if slow and index >= len(entries) // 2 else 1.)
                          for index, row in enumerate(entries)]
                (artifact / 'result.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in traces))
                value = 0. if slow else rate * batch
                return dict(status='OK', competition='CLEAN', artifact=str(artifact),
                            goodput_250_10=value, goodput_250_15=value, goodput_300_15=value,
                            input_hash=str((rate, seed)), job=f'{method}-{rate}-{seed}-{cap}')

            runner.launch = launch
            with patch('run_h100.quality', return_value=[{'id': 'fixture', 'token_ids': [1, 2]}]):
                with self.assertRaisesRegex(RuntimeError, 'simulated interrupted capacity'):
                    runner.online({'uuid': 'gpu'}, 'huginn-t32', 'G', 'short')
        self.assertEqual({(method, cap) for method, _, _, cap in trials},
                         {('native-pack', 1), ('native-pack', 4), ('fused', 1), ('fused', 4)})
        self.assertTrue({.25, .125, .0625, .09375} <= {rate for _, rate, _, _ in trials})
        for method in ('native-pack', 'fused'):
            holdout = [row for row in recorded if row['metric'] == 'holdout_goodput_250_10' and row['method'] == method]
            self.assertEqual(len(holdout), 1)
            self.assertIn('cap=4; clean=3/3', holdout[0]['notes'])
            self.assertEqual(holdout[0]['value'], .375)
        comparison = [row for row in recorded if row['metric'] == 'common_rate_delta_goodput_250_10']
        self.assertEqual(len(comparison), 1)
        self.assertEqual(comparison[0]['value'], 0.)
        self.assertIn('pairs=3/3', comparison[0]['notes'])

    def test_same_rate_comparison_tunes_even_when_one_cap_was_already_measured(self):
        runner = object.__new__(Runner)
        runner.summary = runner.online_pairs = None
        runner.emit = lambda *_: None
        field = 'goodput_250_10'
        peaks = {'native-pack': {field: (10., -1., -1)}, 'fused': {field: (20., -2., -4)}}
        policies = {'native-pack': (1, 4), 'fused': (1, 4)}
        observations = defaultdict(dict, {('native-pack', 1.): {1: {field: 10.}},
                                          ('fused', 2.): {4: {field: 20.}}})
        selected = []

        def trial(method, cap, rate):
            return {'competition': 'CLEAN', field: 12. if cap == 4 else 2.}, False

        def holdout(method, cap, rate):
            selected.append((method, cap, rate))
            return {1: {'input_hash': str(rate), 'job': f'{method}-{rate}', field: float(cap)}}

        issues = []
        runner.online_common_rates({'uuid': 'gpu'}, 'group', 'huginn-t32', peaks, policies,
                                   observations, trial, holdout, issues)
        self.assertEqual(issues, [])
        self.assertEqual(set(selected), {(method, 4, rate) for method in policies for rate in (1., 2.)})

    def test_non_cuda_failure_is_not_capacity_boundary(self):
        for row in ({'status': 'ERROR', 'competition': 'CLEAN'},
                    {'status': 'OOM', 'competition': 'CONTENDED'},
                    {'status': 'OK', 'competition': 'UNKNOWN'}):
            with self.subTest(row=row), self.assertRaises(RuntimeError):
                discover(lambda _: row)

    def test_target_batch_warmup_uses_bounded_prefix_and_replay(self):
        entries = [dict(id=str(index), token_ids=list(range(700)), arrival_s=float(index)) for index in range(5)]
        warm, replay = warmup_entries(entries, 3, {entry['id']: list(range(8)) for entry in entries}, 4)
        self.assertEqual(len(warm), 3)
        self.assertEqual([len(entry['token_ids']) for entry in warm], [512] * 3)
        self.assertEqual({key: value for key, value in replay.items()},
                         {f'warm-up/{index}': [0, 1, 2, 3] for index in range(3)})
        self.assertTrue(all('arrival_s' not in entry for entry in warm))

    def test_quality_oom_retries_full_same_requests(self):
        runner = object.__new__(Runner)
        entries = [{'id': f'math500/{index}'} for index in range(50)]
        calls = []

        def launch(gpu, stage, group, model, method, batch, sampler, tokens, offered, **kwargs):
            self.assertIs(entries, offered)
            calls.append(batch)
            return {'status': 'OOM' if batch > 3 else 'OK', 'batch': batch}

        runner.launch = launch
        result = runner.generate_suite({}, 'math', 'ouro-t8', 'fused', 127, 'S07', 4096, entries)
        self.assertEqual(calls, [127, 63, 31, 15, 7, 3])
        self.assertEqual(result['batch'], 3)

    def test_quality_resume_restores_the_inputs_to_score_aggregation(self):
        runner = object.__new__(Runner)
        runner.paths = {'huginn-t32': 'checkpoint'}
        runner.revisions = {'huginn-t32': 'revision'}
        measurement = dict(ids=['gsm8k/0'], uuid='gpu-a', arms={'native-pack': {'runs': [{'job': 'original'}]}})
        with TemporaryDirectory() as directory:
            runner.output = Path(directory)
            destination = runner.output / 'quality-shards'
            destination.mkdir()
            (destination / 'huginn-t32-gsm8k-4096-G.json').write_text(json.dumps(measurement))
            with patch('run_h100.quality') as load:
                recovered = runner.evaluate({'uuid': 'gpu-a'}, 'huginn-t32', 'gsm8k', 4096, 'G')
            load.assert_not_called()
        self.assertEqual(recovered, measurement)

    def test_online_adds_32_slot_source_anchor_without_limiting_maximum(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=False)
        good = {8: {'competition': 'CLEAN', 'decode_tok_s': 90}, 64: {'competition': 'CLEAN', 'decode_tok_s': 70}}
        for maximum, expected in ((64, (1, 2, 3, 4, 8, 16, 32, 64)), (8, (1, 2, 3, 4, 8))):
            with patch('run_h100.discover', return_value=(maximum, good if maximum == 64 else {8: good[8]})):
                policies = runner.capacity({}, 2, 'test', 'huginn-t32', 'fused', 128, 'G',
                                           [{'token_ids': [1]}], online_policies=True)
            self.assertEqual(policies, expected)

    def test_summary_coordinates_ignore_changing_outcomes_but_keep_distinct_rates(self):
        row = dict(stage='2', group='mix', gpu_uuid='gpu', metric='common_rate_goodput_250_10', method='fused')
        previous = row | dict(notes='lambda=1 req/s; cap=4; clean=1/3')
        updated = row | dict(notes='lambda=1 req/s; cap=8; clean=3/3')
        self.assertEqual(summary_identity(previous), summary_identity(updated))
        self.assertNotEqual(summary_identity(previous), summary_identity(updated | dict(notes='lambda=2 req/s; cap=8')))

    def test_offline_slo_uses_matched_median_not_the_fastest_repeat(self):
        field = 'gp_250_10_x'
        pair = dict(baseline='native-pack', target='fused', protocol='cohort-goodput_250_10',
                    gpu_uuid='gpu', baseline_batch='1', target_batch='2')
        rows = [dict(pair, group=group, repeat=str(repeat), gp_250_10_x=str(value))
                for group, values in (('noisy', (1, 1, 9)), ('stable', (2, 2, 2)))
                for repeat, value in enumerate(values)]
        self.assertEqual(offline_slo_frontiers(rows, field)['fused'], (2., 'stable', '1', '2', 3))

    def test_campaign_telemetry_records_only_assigned_gpus(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('dispatch.subprocess.check_output', return_value='gpu-a, 62, 8000\ngpu-b, 99, 24000\n'):
                with gpu_telemetry([{'uuid': 'gpu-a'}], root):
                    pass
            with (root / 'gpu-samples.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row['uuid'], row['gpu_busy_pct']) for row in rows], [('gpu-a', '62')])

    def test_resume_preserves_previous_invocation_dispatch_and_device_samples(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dispatch.json').write_text('old dispatch')
            (root / 'gpu-samples.csv').write_text('old samples')
            archive_telemetry(root)
            (root / 'gpu-samples.csv').write_text('new samples')
            history = next((root / 'telemetry-history').iterdir())
            self.assertEqual((history / 'dispatch.json').read_text(), 'old dispatch')
            self.assertEqual((history / 'gpu-samples.csv').read_text(), 'old samples')

    def test_replay_validates_prompt_and_every_output_token(self):
        request = {'id': 'fixture', 'token_ids': [4, 2]}
        row = {'id': 'fixture', 'prompt_hash': digest([4, 2]), 'confirmed_ids': [10, 21]}
        equal_replay([request], [row], {'fixture': [10, 21]})
        for changes in ({'prompt_hash': digest([2, 4])}, {'confirmed_ids': [10, 22]}):
            with self.assertRaises(ValueError):
                equal_replay([request], [row | changes], {'fixture': [10, 21]})

    def test_formal_stage_sizes_and_seeded_arrivals(self):
        args = SimpleNamespace(dry_run=False, models='huginn-t32,huginn-t64,raven-t32,ouro-t4,ouro-thinking-t8')
        stage_one = stage_tasks(args, 1)
        self.assertIn(('raven-t32', 32768, 384, 'S07'), stage_one)
        self.assertIn(('huginn-t64', 8192, 128, 'T1'), stage_one)
        self.assertIn(('huginn-t64', 256, 128, 'S07', 'gsm8k'), stage_one)
        self.assertIn(('raven-t32', 'gsm8k', 4096, 'T1P07'), stage_tasks(args, 3))
        self.assertIn(('ouro-thinking-t8', 'math500', 4096, 'S07'), stage_tasks(args, 3))
        self.assertIn(('ouro-thinking-t8', 512, 4096, 'G'), stage_tasks(args, 4))
        slower = list(poisson(20, .5, 12))
        faster = list(poisson(20, 1., 12))
        self.assertEqual(slower, [2 * value for value in faster])
        self.assertEqual(list(poisson_window(60, 1., 12)), [value for value in poisson(500, 1., 12) if value < 60])

    def test_report_has_all_stages_and_never_exceeds_100_columns(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'environment.json').write_text(json.dumps(dict(
                dry_run=True, devices=[], code='fixture', python='3.11', rowpack='PASS')))
            (root / 'failures.json').write_text(json.dumps(['long ' * 150]))
            with (root / 'groups.csv').open('w') as handle:
                writer = csv.writer(handle)
                writer.writerow(('stage', 'group', 'gpu_uuid', 'metric', 'method', 'notes', 'value'))
                writer.writerow((1, 'a' * 120, 'gpu', 'max_b', 'fused', '', 192))
            with patch('reporting.dashboard'):
                report(root)
            text = (root / 'FINAL_SCREENSHOT_REPORT.txt').read_text()
            self.assertLessEqual(max(map(len, text.splitlines())), 100)
            self.assertIn('DRY-RUN', text)
            for stage in range(1, 6):
                self.assertIn(f'--- S{stage} ---', text)


    def test_row_attention_uses_int64_indexing(self):
        source = Path('engine/ouro_rows.py').read_text()
        self.assertIn('row = tl.program_id(0).to(tl.int64)', source)
        self.assertIn('cell = tl.load(QuerySlot + row * 16 + query_index).to(tl.int64)', source)
        self.assertIn('slot = tl.load(KeySlot + offset, index < count, 0).to(tl.int64)', source)

    def test_stage3_capacity_caches_across_shards_with_short_probe_and_headroom(self):
        runner = object.__new__(Runner)
        runner.args = SimpleNamespace(dry_run=False)
        runner.stage3_lock = Lock()
        runner.stage3_batches = {}
        runner.stage3_locks = {}
        runner.tape = lambda model, context, tokens, count, **kwargs: [{'id': f'p/{i}', 'token_ids': [1] * context} for i in range(count)]
        probed = []

        def launch(gpu, stage, group, model, method, batch, sampler, tokens, entries, **kwargs):
            probed.append((tokens, kwargs.get('budget_tokens'), batch))
            return dict(status='OK' if batch <= 16 else 'OOM', competition='CLEAN', decode_tok_s=float(batch))

        runner.launch = launch
        entries = [{'id': f'q/{i}', 'token_ids': [1] * 1000} for i in range(60)]
        with TemporaryDirectory() as directory:
            runner.output = Path(directory)
            first = runner.capacity({'uuid': 'gpu-0', 'mib': '81920'}, 3, 'shard-0', 'huginn-t64', 'fused', 4096, 'S07', entries)
            second = runner.capacity({'uuid': 'gpu-1', 'mib': '81920'}, 3, 'shard-1', 'huginn-t64', 'fused', 4096, 'S07', entries)
            self.assertEqual(first, 12)
            self.assertEqual(second, 12)
            self.assertTrue(all(tok == 8 and budget == 4096 for tok, budget, _ in probed))
            count_after_first = len(probed)
            self.assertGreater(count_after_first, 0)
            self.assertTrue((runner.output / 'stage3-batches.json').exists())

    def test_icml_6h_profile_covers_all_stages_with_bounded_turns(self):
        args = SimpleNamespace(dry_run=False, profile='icml-6h', gpus='0,1,2,3,4,5,6,7',
                               models='huginn-t32,huginn-t64,raven-t32,ouro-t4,ouro-t8,ouro-thinking-t4,ouro-thinking-t8')
        tasks = {stage: stage_tasks(args, stage) for stage in range(1, 6)}
        plan = campaign_plan(args, tasks)
        self.assertEqual(plan['profile'], 'icml-6h')
        for stage in range(1, 6):
            self.assertGreater(plan['stages'][stage]['gpu_groups'], 0)
        self.assertLess(plan['quality_generation_turns'], 25000)
        self.assertTrue(any(row['dataset'] == 'ruler' and row['turns_per_method'] == 260 for row in plan['quality_panels']))
        self.assertTrue(any(row['dataset'] == 'longbench' and row['turns_per_method'] == 210 for row in plan['quality_panels']))
        self.assertTrue(any(row['dataset'] == 'gsm8k' and row['turns_per_method'] == 1319 for row in plan['quality_panels']))
        self.assertTrue(any(row['dataset'] == 'math500' and row['turns_per_method'] == 500 for row in plan['quality_panels']))
        self.assertTrue(any(row['group'] == 'huginn-t32-4096x384-S07'
                            and ('native-pack', 'fused', 'best-tested-throughput') in row['protocols']
                            and ('native-pack', 'fused', 'matched-b1') in row['protocols']
                            and ('native-pack', 'fused', 'same-batch-scaling') in row['protocols']
                            for row in plan['replay_panels']))


if __name__ == '__main__':
    unittest.main()
