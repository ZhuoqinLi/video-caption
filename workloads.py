import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


COUNTS = {'gsm8k': 1319, 'math500': 500, 'humaneval': 164, 'mbpp': 378, 'specbench': 480, 'bbh': 6511,
          'spider': 1034}
PERFORMANCE_ONLY = {'specbench', 'spider'}
DATA_REVISIONS = {'openai/gsm8k': '740312add88f781978c0658806c59bc2815b9866',
                  'HuggingFaceH4/MATH-500': '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be',
                  'THUDM/LongBench': '5e628be450b7e67fb7ae6e201bd6d8f7056f7672'}
RULER = ('niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2',
         'niah_multikey_3', 'niah_multivalue', 'niah_multiquery', 'vt', 'cwe', 'fwe', 'qa_1', 'qa_2')
LONGBENCH = ('narrativeqa', 'qasper', 'multifieldqa_en', 'multifieldqa_zh', 'hotpotqa', '2wikimqa', 'musique',
             'dureader', 'gov_report', 'qmsum', 'multi_news', 'vcsum', 'trec', 'triviaqa', 'samsum', 'lsht',
             'passage_count', 'passage_retrieval_en', 'passage_retrieval_zh', 'lcc', 'repobench-p')
LONGBENCH_NO_CHAT = {'trec', 'triviaqa', 'samsum', 'lsht', 'lcc', 'repobench-p'}
QUALITY_SHARDS = 8
INDEX_SHARDS = {'gsm8k': 8, 'gsm8k-b1': 8, 'math500': 8, 'bbh': 8, 'spider': 8}
ICML6H_PER_TASK = {'ruler': 20, 'longbench': 10}
FIXTURE = 'A basket contains 12 apples. After adding 7 apples, there are 19 apples. The answer is 19.'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


@lru_cache(maxsize=None)
def tokenizer(path, revision=None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, revision=revision, trust_remote_code=True)


def warm_tokenizer_import():
    from transformers import AutoTokenizer

    return AutoTokenizer


def render(tok, messages):
    if tok.chat_template:
        return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    return tok.encode('\n\n'.join(f'{message["role"].capitalize()}: {message["content"]}' for message in messages)
                      + '\n\nAssistant:', add_special_tokens=True)


def user(text):
    return {'role': 'user', 'content': text}


def reference_requests(path, revision, file):
    tok = tokenizer(path, revision)
    result = []
    for index, row in enumerate(read_jsonl(file)):
        prompt = render(tok, [user(row['prompt'])])
        count = len(tok.encode(row['answer'], add_special_tokens=False))
        if len(prompt) <= 1024 and 0 < count <= 256:
            result.append(dict(id=f'{Path(file).stem}/{index}', token_ids=prompt, max_new_tokens=count))
    return result


def exclude_stops(tok, tokens):
    banned = set(tok.all_special_ids)
    return [token for token in tokens if token not in banned]


@lru_cache(maxsize=8192)
def replay_text(path, revision, question, solution):
    tok = tokenizer(path, revision)
    prompt = render(tok, [user(question + '\nShow your work.')])
    continuation = exclude_stops(tok, tok.encode(solution, add_special_tokens=False))
    if not continuation:
        raise ValueError('Empty tokenized reference solution')
    return prompt, continuation


def synthetic(path, revision, context, tokens, batch, *, dry=False, assets='assets', offset=0, source='math500'):
    tok = tokenizer(path, revision)
    if dry:
        items = [{'problem': 'What is 12 plus 7?', 'solution': FIXTURE},
                 {'problem': 'What is 19 plus 0?', 'solution': 'Adding zero leaves the original number. The answer is 19.'}]
    else:
        items = raw_dataset(source, assets)
    filler = tok.encode('Background: This line contains no information needed for the problem.\n', add_special_tokens=False)
    for index in range(offset, offset + batch):
        row = items[index % len(items)]
        question = row['question'] if source == 'gsm8k' and not dry else row['problem']
        solution = row['answer'] if source == 'gsm8k' and not dry else row['solution']
        prompt, continuation = replay_text(path, revision, question, solution)
        if len(prompt) > context:
            head = context // 2
            prompt = prompt[:head] + prompt[-(context - head):]
        extra = context - len(prompt)
        position = int(prompt[0] == tok.bos_token_id)
        prompt = prompt[:position] + (filler * ((extra + len(filler) - 1) // len(filler)))[:extra] + prompt[position:]
        tape = (continuation * ((tokens + len(continuation) - 1) // len(continuation)))[:tokens]
        yield {'id': f'{source}-tape/{index:07d}', 'token_ids': prompt, 'replay': tape}


def dataset_file(repo, filename):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, repo_type='dataset', revision=DATA_REVISIONS[repo])


@lru_cache(maxsize=None)
def raw_dataset(name, assets='assets'):
    root = Path(assets)
    supplied = root / f'{name}.jsonl'
    if supplied.is_file():
        rows = read_jsonl(supplied)
    elif name in ('gsm8k', 'gsm8k-train'):
        from pyarrow.parquet import read_table

        split = 'train' if name.endswith('-train') else 'test'
        rows = read_table(dataset_file('openai/gsm8k', f'main/{split}-00000-of-00001.parquet')).to_pylist()
    elif name == 'math500':
        rows = read_jsonl(dataset_file('HuggingFaceH4/MATH-500', 'test.jsonl'))
    elif name in ('humaneval', 'mbpp'):
        from evalplus.data import get_human_eval_plus, get_mbpp_plus

        rows = list((get_human_eval_plus() if name == 'humaneval' else get_mbpp_plus()).values())
    elif name == 'specbench':
        rows = read_jsonl(root / 'Spec-Bench/data/spec_bench/question.jsonl')
    elif name == 'bbh':
        upstream = root / 'BIG-Bench-Hard'
        rows = []
        for task in sorted((upstream / 'bbh').glob('*.json')):
            prefix = (upstream / 'cot-prompts' / f'{task.stem}.txt').read_text().split('-----\n', 1)[-1].strip()
            rows.extend(dict(example, task=task.stem, cot_prefix=prefix)
                        for example in json.loads(task.read_text())['examples'])
    elif name == 'spider':
        examples = root / 'Spider/evaluation_examples/examples'
        schemas = {row['db_id']: spider_schema(row) for row in json.loads((examples / 'tables.json').read_text())}
        rows = [dict(row, schema=schemas[row['db_id']]) for row in json.loads((examples / 'dev.json').read_text())]
    else:
        raise ValueError(f'Unknown dataset: {name}')
    if name in COUNTS and len(rows) != COUNTS[name]:
        raise ValueError(f'{name} has {len(rows)} records, expected {COUNTS[name]}')
    return rows


def spider_schema(row):
    tables = [[] for _ in row['table_names_original']]
    for (table, column), dtype in zip(row['column_names_original'], row['column_types'], strict=True):
        if table >= 0:
            tables[table].append(f'{column} {dtype}')
    return '\n'.join(f'{table} ({", ".join(columns)})' for table, columns in
                     zip(row['table_names_original'], tables, strict=True))


def quality_shards(name, dry=False):
    tasks = (('fixture/0', 'fixture/1') if dry else
             {'ruler': RULER, 'longbench': LONGBENCH}.get(name, tuple(range(INDEX_SHARDS.get(name, 0)))))
    return [tasks[index::QUALITY_SHARDS] for index in range(min(len(tasks), QUALITY_SHARDS))] if tasks else [()]


@lru_cache(maxsize=None)
def ruler_output_caps(assets):
    from runpy import run_path

    from yaml import safe_load

    scripts = Path(assets) / 'RULER/scripts'
    settings = safe_load((scripts / 'synthetic.yaml').read_text())
    tasks = run_path(str(scripts / 'data/synthetic/constants.py'))['TASKS']
    return {name: tasks[settings[name]['task']]['tokens_to_generate'] for name in RULER}


def quality(name, path, revision, assets, context, dry=False, shard=(), *, profile='full'):
    tok = tokenizer(path, revision)
    tasks = []
    if dry:
        for index in range(2):
            if not shard or f'fixture/{index}' in shard:
                metadata = {'answer': '19', 'fixture': True}
                if name == 'specbench':
                    metadata['turns'] = [FIXTURE, 'Repeat the final answer.']
                tasks.append((f'{name}/{index}', [user(FIXTURE)], metadata))
    elif name in COUNTS:
        examples = []
        if name == 'gsm8k':
            for row in raw_dataset('gsm8k-train', assets)[:8]:
                examples.extend((user(row['question']), {'role': 'assistant', 'content': row['answer']}))
        for index, row in enumerate(raw_dataset(name, assets)):
            if shard and index % INDEX_SHARDS[name] not in shard:
                continue
            ident = row.get('task_id', f'{name}/{index}')
            if name == 'gsm8k':
                tasks.append((ident, examples + [user(row['question'])], {'answer': row['answer'].rsplit('####', 1)[-1].strip()}))
            elif name == 'math500':
                text = row['problem'] + '\nGive the final answer in \\boxed{}.'
                tasks.append((ident, [user(text)], {'answer': row['answer']}))
            elif name in ('humaneval', 'mbpp'):
                text = 'Complete the Python code. Return only the completed code.\n\n' + row['prompt']
                tasks.append((ident, [user(text)], {'task_id': ident, 'code_prefix': row['prompt'],
                                                  'entry_point': row['entry_point']}))
            elif name == 'bbh':
                prompt = f'{row["cot_prefix"]}\n\nQ: {row["input"]}\nA: Let\'s think step by step.'
                tasks.append((ident, [user(prompt)], {'task': row['task'], 'answer': row['target']}))
            elif name == 'spider':
                prompt = f'Write a SQLite query for the question. Return only SQL.\n\n{row["schema"]}\n\n{row["question"]}'
                tasks.append((ident, [user(prompt)], {'database': row['db_id']}))
            else:
                ident = f'specbench/{row["question_id"]}'
                tasks.append((ident, [user(row['turns'][0])], {'turns': row['turns'], 'category': row.get('category', '')}))
    elif name == 'longbench':
        root = Path(assets) / 'LongBench/LongBench'
        templates = json.loads((root / 'config/dataset2prompt.json').read_text())
        output_caps = json.loads((root / 'config/dataset2maxlen.json').read_text())
        per_task = ICML6H_PER_TASK['longbench'] if profile == 'icml-6h' else None
        count = 0
        for task in shard or LONGBENCH:
            records = read_jsonl(root / 'data' / f'{task}.jsonl')
            if per_task is not None:
                records = records[:per_task]
            count += len(records)
            for index, row in enumerate(records):
                tasks.append((f'{task}/{index}', [user(templates[task].format(**row))],
                              {'answers': row['answers'], 'task': task, 'all_classes': row.get('all_classes'),
                               'max_new_tokens': output_caps[task]}))
        expected_total = len(LONGBENCH) * per_task if per_task is not None else 4750
        if not shard and count != expected_total:
            raise ValueError(f'Expected all {expected_total} LongBench v1 records, got {count}')
    elif name == 'ruler':
        output_caps = ruler_output_caps(assets)
        per_task = ICML6H_PER_TASK['ruler'] if profile == 'icml-6h' else 500
        for task in shard or RULER:
            data = ruler_task(path, revision, assets, context, task, num_samples=per_task)
            if len(data) != per_task:
                raise ValueError(f'RULER {task}: expected all {per_task} examples')
            for index, row in enumerate(data):
                tasks.append((f'{task}/{index}', [user(row['input'])], {'answers': row['outputs'], 'task': task,
                                                                     'max_new_tokens': output_caps[task]}))
    else:
        raise ValueError(f'Unknown quality suite: {name}')
    if not tasks:
        raise ValueError(f'Empty {name} suite')
    result = []
    for ident, messages, meta in tasks:
        bare = name in ('ruler', 'bbh') and not dry or (name == 'longbench' and meta.get('task') in LONGBENCH_NO_CHAT)
        prompt = tok.encode(messages[0]['content'], add_special_tokens=True) if bare else render(tok, messages)
        if len(prompt) > context and name in ('ruler', 'longbench'):
            if name == 'ruler':
                raise ValueError(f'RULER prompt exceeds tokenizer budget: {ident}')
            first = context // 2
            prompt = prompt[:first] + prompt[-(context - first):]
        result.append(dict(id=ident, token_ids=prompt, **meta))
    return result


def ruler_task(path, revision, assets, context, task, num_samples=500):
    from fcntl import LOCK_EX, flock
    from hashlib import blake2b

    root = Path(assets).resolve()
    token_key = blake2b(f'{path}:{revision}'.encode(), digest_size=8).hexdigest()
    target = root / 'ruler-generated' / token_key / str(context)
    data = target / task / 'validation.jsonl'
    target.mkdir(parents=True, exist_ok=True)
    with (target / f'{task}.lock').open('w') as lock:
        flock(lock, LOCK_EX)
        rows = read_jsonl(data) if data.is_file() else []
        if len(rows) < num_samples:
            candidate = Path(path).expanduser()
            if candidate.exists():
                token_path = str(candidate.resolve())
            else:
                from huggingface_hub import snapshot_download

                try:
                    token_path = snapshot_download(path, revision=revision, local_files_only=True,
                                                   allow_patterns=['*.json', '*.model', '*.txt', '*.py'])
                except Exception:
                    token_path = snapshot_download(path, revision=revision,
                                                   allow_patterns=['*.json', '*.model', '*.txt', '*.py'])
            scripts = root / 'RULER/scripts'
            subprocess.run([sys.executable, 'data/prepare.py', '--save_dir', str(target), '--benchmark', 'synthetic',
                            '--task', task, '--tokenizer_path', token_path, '--tokenizer_type', 'hf',
                            '--max_seq_length', str(context), '--model_template_type', 'base', '--num_samples', str(num_samples)],
                           cwd=scripts, check=True, env=dict(os.environ, TOKENIZERS_PARALLELISM='false',
                                                             HF_HUB_OFFLINE='1', TQDM_DISABLE='1'))
            rows = read_jsonl(data)
        return rows[:num_samples]
