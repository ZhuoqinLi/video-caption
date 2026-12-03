import argparse
import subprocess
from pathlib import Path


REVISION = '41aa710ed7c9ce908cffa03597be5d1df19d7b56'
REPOSITORY = 'https://github.com/kaist-flexml-lab/loopspec.git'
EXPERIMENTS = ('110-speed-math', '111-speed-math-chat', '112-speed-coding', '113-speed-general')


def checkout(root):
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', REPOSITORY, str(root)], check=True)
        subprocess.run(['git', 'checkout', '--detach', REVISION], cwd=root, check=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    changes = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root, text=True)
    if revision != REVISION or changes:
        raise ValueError(f'Expected a clean LoopSpec checkout at {REVISION}: {root}')


def configs(root, gpus):
    import yaml

    for experiment in EXPERIMENTS:
        original = root / 'experiments' / f'{experiment}.yaml'
        config = yaml.safe_load(original.read_text())
        config['gpus'] = gpus
        configured = original.with_suffix('.h100.yaml')
        configured.write_text(yaml.safe_dump(config, sort_keys=False))
        yield configured


def main():
    parser = argparse.ArgumentParser(description='Run the pinned authors’ LoopSpec benchmark separately.')
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--source', type=Path, default=Path('assets/loopspec'))
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    gpus = [int(gpu) for gpu in args.gpus.split(',')]
    root = args.source.resolve()
    checkout(root)
    paths = list(configs(root, gpus))
    for path in paths:
        print(path, flush=True)
    if args.plan_only:
        return
    python = ['uv', 'run', '--locked', '--no-dev', 'python']
    subprocess.run(['docker', 'volume', 'create', 'pipelined-model-cache'], cwd=root, check=True)
    subprocess.run([*python, 'download.py'], cwd=root, check=True)
    for path in paths:
        subprocess.run([*python, 'benchmark.py', 'run', str(path.relative_to(root))], cwd=root, check=True)
    with (root / 'results/LOOPSPEC_UPSTREAM_REPORT.md').open('w') as output:
        subprocess.run([*python, 'benchmark.py', 'report', 'results'], cwd=root, stdout=output, check=True)


if __name__ == '__main__':
    main()
