from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    family: str
    depth: int
    repo: str
    revision: str


HUGINN = ('tomg-group-umd/huginn-0125', 'bb6621b65e90b6a4b9b29ef88dc83866d450470c')
RAVEN = ('smcleish/Recurrent-Llama-3.2-train-recurrence-32', 'a5f6f126e9d9302445346844f1d7d29d111a06eb')
OURO_BASE = ('ByteDance/Ouro-2.6B', '1ed04250da1a9936042725d302e81c8fa2ab5abd')
OURO_THINK = ('ByteDance/Ouro-2.6B-Thinking', 'f1edd81e7ac41355db670500ceaf204e0f73af68')
MODELS = {'huginn-t32': Model('huginn', 32, *HUGINN), 'huginn-t64': Model('huginn', 64, *HUGINN),
          'raven-t32': Model('raven', 32, *RAVEN), 'ouro-t4': Model('ouro', 4, *OURO_BASE),
          'ouro-t8': Model('ouro', 8, *OURO_BASE), 'ouro-thinking-t4': Model('ouro-thinking', 4, *OURO_THINK),
          'ouro-thinking-t8': Model('ouro-thinking', 8, *OURO_THINK)}
DEEP = tuple(key for key, value in MODELS.items() if value.family in ('huginn', 'raven'))
OURO = tuple(key for key in MODELS if key.startswith('ouro-'))
METHODS = ('native-ar', 'native-fill', 'native-pack', 'fused', 'unfused', 'narrow2', 'narrow1')


def asset_arguments(parser):
    for name in ('huginn', 'raven', 'ouro', 'ouro-thinking'):
        parser.add_argument(f'--{name}-path')
    parser.add_argument('--asset-dir', default='assets')


def model_paths(args, models):
    return {key: getattr(args, MODELS[key].family.replace('-', '_') + '_path') or MODELS[key].repo for key in models}


def model_revision(key, path):
    return MODELS[key].revision if path == MODELS[key].repo else None
