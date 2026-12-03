import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from random import Random

from workloads import PERFORMANCE_ONLY, read_jsonl, tokenizer, write_jsonl


ANSWER = re.compile(r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?')


def paired(left, right, seed=20261203, repeats=10000, strata=None):
    if left.keys() != right.keys() or not left:
        raise ValueError('Paired scores require the same nonempty evaluation IDs')
    grouped = defaultdict(list)
    for key in sorted(left):
        grouped[strata[key] if strata else 'all'].append(right[key] - left[key])
    differences = [delta for values in grouped.values() for delta in values]
    wins, losses = differences.count(1), differences.count(-1)
    binary = all(score in (0, 1) for stream in (left, right) for score in stream.values())
    discordant = wins + losses
    pvalue = min(1., 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2 ** discordant) if binary else None
    rng = Random(seed)
    mean = sum(sum(values) / len(values) for values in grouped.values()) / len(grouped)
    samples = sorted(sum(sum(rng.choices(values, k=len(values))) / len(values) for values in grouped.values())
                     / len(grouped) for _ in range(repeats))
    lower = samples[repeats // 20]
    return dict(delta=mean, ci95=[samples[repeats // 40], samples[-(repeats // 40) - 1]],
                lower95_one_sided=lower, noninferiority={f'{margin:.2f}': lower > -margin for margin in (.01, .02, .05)},
                mcnemar_p=pvalue, wins=wins if binary else None, losses=losses if binary else None)


def code_scores(name, input_rows, traces, tok, output):
    from evalplus.sanitize import sanitize

    expected = {row['id']: row for row in input_rows}
    path = output.with_suffix('.evalplus.jsonl')
    entries = []
    for row in traces:
        entry = expected[row['id']]
        completion = tok.decode(row['confirmed_ids'], skip_special_tokens=True)
        solution = sanitize(completion, entrypoint=entry['entry_point'])
        if not solution:
            solution = sanitize(entry['code_prefix'] + completion, entrypoint=entry['entry_point'])
        entries.append({'task_id': entry['task_id'], 'solution': solution})
    write_jsonl(path, entries)
    subprocess.run([sys.executable, '-m', 'evalplus.evaluate', '--dataset', name,
                    '--samples', str(path), '--parallel', '4'], check=True)
    result = json.loads(path.with_name(path.stem + '_eval_results.json').read_text())['eval']
    return {task: int(samples[0]['base_status'] == samples[0]['plus_status'] == 'pass') for task, samples in result.items()}


def longbench_function(task, metrics):
    if task in ('gov_report', 'qmsum', 'multi_news', 'samsum'):
        return metrics.rouge_score
    if task == 'vcsum':
        return metrics.rouge_zh_score
    if task in ('trec', 'lsht'):
        return metrics.classification_score
    if task in ('passage_retrieval_en', 'passage_retrieval_zh'):
        return metrics.retrieval_score if task.endswith('_en') else metrics.retrieval_zh_score
    if task == 'passage_count':
        return metrics.count_score
    if task in ('lcc', 'repobench-p'):
        return metrics.code_sim_score
    return metrics.qa_f1_zh_score if task in ('multifieldqa_zh', 'dureader') else metrics.qa_f1_score


def bbh_score(text, answer):
    extracted = re.split(r'\b(?:the answer is|final answer\s*:)\s*', text, flags=re.IGNORECASE)[-1]
    first_line = extracted.strip().split('\n', 1)[0].strip().rstrip('.').strip()
    return int(' '.join(first_line.casefold().split()) == ' '.join(answer.casefold().split()))


def score(name, entries, traces, job, output, assets, dry=False):
    tok = tokenizer(job['path'], job.get('revision'))
    if name in PERFORMANCE_ONLY and not dry:
        return {}
    if name in ('humaneval', 'mbpp') and not dry:
        return code_scores(name, entries, traces, tok, output)
    if name == 'longbench' and not dry:
        import importlib.util

        spec = importlib.util.spec_from_file_location('official_longbench_metrics', Path(assets) / 'LongBench/LongBench/metrics.py')
        metrics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics)
    if name == 'math500' and not dry:
        from math_verify import parse, verify

    expected = {row['id']: row for row in entries}
    if len(expected) != len(traces) or {row['id'] for row in traces} != expected.keys():
        raise ValueError(f'Unexpected evaluation IDs for {name}')
    scores = {}
    for row in traces:
        entry = expected[row['id']]
        text = tok.decode(row['confirmed_ids'], skip_special_tokens=True).strip()
        if dry or name == 'gsm8k':
            matches = ANSWER.findall(text)
            value = int(bool(matches) and matches[-1].replace(',', '') == entry['answer'].replace(',', ''))
        elif name == 'math500':
            value = int(verify(parse(f'${entry["answer"]}$'), parse(text)))
        elif name == 'bbh':
            value = bbh_score(text, entry['answer'])
        elif name == 'ruler':
            case = re.sub(r'[\x00-\x1f]', '\n', text).strip().lower()
            matches = [answer.lower() in case for answer in entry['answers']]
            value = float(any(matches)) if entry['task'].startswith('qa_') else sum(matches) / len(matches)
        else:
            if entry['task'] in ('trec', 'triviaqa', 'samsum', 'lsht'):
                text = text.split('\n')[0]
            metric = longbench_function(entry['task'], metrics)
            value = max(metric(text, answer, all_classes=entry['all_classes']) for answer in entry['answers'])
        scores[row['id']] = value
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset')
    parser.add_argument('job_dir', type=Path)
    parser.add_argument('assets')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    home = args.job_dir
    job = json.loads((home / 'job.json').read_text())
    entries, traces = read_jsonl(home / 'inputs.jsonl'), read_jsonl(home / 'result.jsonl')
    scores = score(args.dataset, entries, traces, job, home / 'result.json', args.assets, args.dry_run)
    if scores and scores.keys() != {row['id'] for row in entries}:
        raise ValueError(f'Scorer returned an incomplete or mismatched set for {args.dataset}')
    temporary = home / 'scores.tmp'
    temporary.write_text(json.dumps(scores, indent=2) + '\n')
    temporary.replace(home / 'scores.json')


if __name__ == '__main__':
    main()
