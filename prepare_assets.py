import argparse
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from workloads import COUNTS, DATA_REVISIONS, LONGBENCH, raw_dataset, write_jsonl


SOURCES = {
    'BIG-Bench-Hard': ('suzgunmirac/BIG-Bench-Hard', '9ee07bd481feebf959a6b59d61ea57bdcf30964d'),
    'Spider': ('taoyds/spider', 'b7b5b8c890cd30e35427348bb9eb8c6d1350ca7c'),
    'Spec-Bench': ('hemingkx/Spec-Bench', 'fd2c1cd7d2201ef71db4c5f4e455008f017967bf'),
    'RULER': ('NVIDIA/RULER', 'db43f92ff634bbce1c33d1fb15858aec4bba509a'),
    'LongBench': ('THUDM/LongBench', '2e00731f8d0bff23dc4325161044d0ed8af94c1e'),
}


def run(*command, cwd=None):
    subprocess.run(command, cwd=cwd, check=True)


def checkout(root, name, remote, sha):
    target = root / name
    if not (target / '.git').exists():
        target.mkdir(exist_ok=True)
        run('git', 'init', '-q', cwd=target)
        run('git', 'remote', 'add', 'origin', f'https://github.com/{remote}.git', cwd=target)
    found = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=target, text=True, capture_output=True)
    if found.stdout.strip() != sha:
        run('git', 'fetch', '--depth', '1', 'origin', sha, cwd=target)
        run('git', 'checkout', '--detach', 'FETCH_HEAD', cwd=target)
    return target


def prepare(root):
    from huggingface_hub import hf_hub_download
    from nltk import data as nltk_data, download
    from zipfile import ZipFile

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    repositories = {name: checkout(root, name, *spec) for name, spec in SOURCES.items()}
    for tokenizer_data in ('punkt', 'punkt_tab'):
        try:
            nltk_data.find(f'tokenizers/{tokenizer_data}')
        except LookupError:
            download(tokenizer_data, quiet=True, raise_on_error=True)
    ruler = repositories['RULER'] / 'scripts/data/synthetic/json'
    if not (ruler / 'PaulGrahamEssays.json').exists():
        run(sys.executable, 'download_paulgraham_essay.py', cwd=ruler)
    if not all((ruler / filename).exists() for filename in ('squad.json', 'hotpotqa.json')):
        run('bash', 'download_qa_dataset.sh', cwd=ruler)
    longbench = repositories['LongBench'] / 'LongBench'
    data = longbench / 'data'
    manifest_path = root / 'manifest.json'
    revision = DATA_REVISIONS['THUDM/LongBench']
    if not all((data / f'{task}.jsonl').exists() for task in LONGBENCH):
        archive = hf_hub_download('THUDM/LongBench', 'data.zip', repo_type='dataset', revision=revision)
        data.mkdir(exist_ok=True)
        with ZipFile(archive) as zipped:
            for task in LONGBENCH:
                name = f'{task}.jsonl'
                candidates = [path for path in zipped.namelist() if Path(path).name == name]
                if len(candidates) != 1:
                    raise ValueError(f'LongBench archive does not contain exactly one {name}')
                (data / name).write_bytes(zipped.read(candidates[0]))
    paths = []
    for suite in (*COUNTS, 'gsm8k-train'):
        path = root / f'{suite}.jsonl'
        if not path.is_file():
            write_jsonl(path, raw_dataset(suite, str(root)))
        paths.append(path)
    paths.extend(data / f'{task}.jsonl' for task in LONGBENCH)
    paths.extend(ruler / name for name in ('PaulGrahamEssays.json', 'squad.json', 'hotpotqa.json'))
    manifest = dict(source_revisions={name: sha for name, (_, sha) in SOURCES.items()},
                    dataset_revisions=DATA_REVISIONS,
                    artifacts={str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in paths})
    temporary = manifest_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(temporary, manifest_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset-dir', type=Path, default=Path('assets'))
    prepare(parser.parse_args().asset_dir)
