import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from pathlib import Path

from models_config import MODELS, asset_arguments, model_paths, model_revision


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))


def rowpack_check():
    import numpy as np
    from planefuse_rowpack_native import pack_rows
    from types import SimpleNamespace

    left, right = SimpleNamespace(order=0, end=2), SimpleNamespace(order=1, end=2)
    rows = [([left, right], [9, 12], [(3, -1, 2), (9, 0, 2), (12, 1, 2)], [0, 0])]
    slots, queries, keys, bounds, counts = pack_rows(rows, 32, 2)
    assert slots.tolist() == [9, 12]
    assert queries.tolist() == [[0, 1] + [-1] * 14]
    assert keys[0, :3].tolist() == [[3, -1, 2], [9, 0, 2], [12, 1, 2]]
    assert bounds.tolist() == [[0, 2], [1, 2]] and counts.tolist() == [3]
    assert np.count_nonzero(keys[0, 3:]) == 0
    return 'PASS'


def weight_files(path, revision):
    root = Path(path).expanduser()
    if root.is_dir():
        from safetensors import safe_open

        index = root / 'model.safetensors.index.json'
        if index.exists():
            files = sorted(set(json.loads(index.read_text())['weight_map'].values()))
        else:
            files = ['model.safetensors']
        for name in files:
            with safe_open(str(root / name), framework='np') as weights:
                if not weights.keys():
                    raise ValueError(f'Empty weight shard: {root / name}')
        return dict(source='local headers', files=files)
    from huggingface_hub import HfApi

    files = sorted(name for name in HfApi().list_repo_files(path, revision=revision) if name.endswith('.safetensors'))
    if not files:
        raise ValueError(f'No safetensors in {path}@{revision}')
    return dict(source='remote manifest', files=files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rowpack-only', action='store_true')
    parser.add_argument('--models', default=','.join(MODELS))
    asset_arguments(parser)
    args = parser.parse_args()
    import torch

    result = dict(cpp_rowpack=rowpack_check(), cuda=torch.version.cuda,
                  arch_setting=os.getenv('TORCH_CUDA_ARCH_LIST'), python=sys.version.split()[0],
                  torch=torch.__version__, gpus=[dict(name=torch.cuda.get_device_name(i),
                                                    capability=torch.cuda.get_device_capability(i))
                                                for i in range(torch.cuda.device_count())], ncu=shutil.which('ncu'))
    if not args.rowpack_only:
        from transformers import AutoConfig
        from workloads import COUNTS, LONGBENCH, raw_dataset, read_jsonl, tokenizer

        result['libraries'] = {name: importlib.metadata.version(name) for name in ('triton', 'transformers', 'evalplus', 'datasets')}
        result['models'] = {}
        for key, path in model_paths(args, args.models.split(',')).items():
            revision = model_revision(key, path)
            config = AutoConfig.from_pretrained(path, revision=revision, trust_remote_code=True)
            tok = tokenizer(path, revision)
            result['models'][key] = dict(path=path, model_type=config.model_type, architecture=config.architectures,
                                         tokenizer_size=len(tok), revision=getattr(config, '_commit_hash', None) or revision,
                                         weights=weight_files(path, revision))
        result['dataset_counts'] = {name: len(raw_dataset(name, args.asset_dir)) for name in COUNTS}
        for name in ('RULER', 'LongBench'):
            if not (Path(args.asset_dir) / name).is_dir():
                raise FileNotFoundError(f'Missing {name} assets; run python prepare_assets.py')
        data = Path(args.asset_dir) / 'LongBench/LongBench/data'
        longbench_count = sum(len(read_jsonl(data / f'{task}.jsonl')) for task in LONGBENCH)
        if longbench_count != 4750:
            raise ValueError(f'LongBench v1: expected 4750 records, got {longbench_count}')
        result['dataset_counts']['longbench'] = longbench_count
        result['dataset_counts']['ruler'] = '13 generated tasks × 500 per context'
    print(json.dumps(result, indent=2))
    if not result['gpus']:
        raise SystemExit('CUDA GPU required')


if __name__ == '__main__':
    main()
