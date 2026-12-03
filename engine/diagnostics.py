import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import torch


SEED = 20261129
SLOTS = (1, 2, 3, 4, 8)
METHODS = ('Top-k shallow', 'Top-k deeper', 'Contrastive', 'RCBA d2', 'Oracle RCBA')


def probability(logits, sampler):
    if sampler == 'G':
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, logits.argmax(-1, keepdim=True), 1)
    temperature = .7 if sampler == 'S07' else 1.
    prob = (logits.float() / temperature).softmax(-1)
    if sampler in ('S07', 'T1', 'T1P07'):
        values, indices = prob.sort(descending=True, stable=True)
        values = values.masked_fill(values.cumsum(-1) - values >= (.9 if sampler == 'T1' else .7), 0)
        prob = torch.zeros_like(prob).scatter_(-1, indices, values / values.sum(-1, keepdim=True))
    return prob


def draw(prob, generator):
    return (prob / torch.empty_like(prob).exponential_(generator=generator)).argmax(-1, keepdim=True)


def cache_gains(residual, scores, excluded=None):
    if excluded is not None:
        scores = scores.scatter(-1, excluded, -torch.inf)
    top = scores.argsort(dim=-1, descending=True, stable=True)[..., :max(SLOTS)]
    return residual.gather(-1, top).cumsum(-1)[..., [slot - 1 for slot in SLOTS]]


def ouro_metrics(logits, sampler, generator):
    shallow, deeper, _, _, target = logits.float().unbind(-2)
    proposal, proxy, exact = (probability(head, sampler) for head in (shallow, deeper, target))
    residual = (exact - proposal).relu()
    excluded = proposal.argmax(-1, keepdim=True) if sampler == 'G' else draw((proposal - exact).relu(), generator)
    if sampler == 'G':
        shallow, deeper = logits.float().unbind(-2)[:2]
        rcba = (proxy - proposal).relu()
    else:
        shallow, deeper, rcba = proposal, proxy, (proxy - proposal).relu()
    scores = (shallow, deeper, logits[..., 1, :].float() - logits[..., 0, :].float(), rcba, residual)
    return torch.stack((residual.sum(-1), torch.minimum(exact, proposal).sum(-1)), -1), torch.stack(
        [cache_gains(residual, score, excluded) for score in scores], -2
    )


def prompts(dataset, count, tokenizer):
    if dataset == 'math500':
        source = map(json.loads, Path('data/math500.jsonl').read_text().splitlines())
        entries = [(f'math500/{index}', row['problem']) for index, row in enumerate(source)]
        entries.sort(key=lambda entry: hashlib.sha256(f'{SEED}/{entry[0]}'.encode()).digest())
        instruction = '\nWrite a detailed step-by-step solution, justify each step, and give the final answer in \\boxed{}.'
        return [dict(dataset=dataset, id=name, prompt=text,
                     token_ids=tokenizer.apply_chat_template([dict(role='user', content=text + instruction)],
                                                             tokenize=True, add_generation_prompt=True),
                     seed=SEED, split='test') for name, text in entries[:count]]
    if dataset == 'gsm8k':
        source = map(json.loads, Path('data/gsm8k.jsonl').read_text().splitlines())
        entries = [(f'test/{index}', f"Question: {row['question']}\nAnswer: Let's think step by step.")
                   for index, row in enumerate(source)]
    else:
        with gzip.open('data/HumanEvalPlus.jsonl.gz', 'rt') as handle:
            entries = [(row['task_id'], row['prompt']) for row in map(json.loads, handle)]
    entries.sort(key=lambda entry: hashlib.sha256(f'{SEED}/{entry[0]}'.encode()).digest())
    return [dict(dataset=dataset, id=name, prompt=text, token_ids=tokenizer.encode(text, add_special_tokens=False),
                 seed=SEED, split='test') for name, text in entries[:count]]


def batch_inputs(entries, pad):
    length = max(len(entry['token_ids']) for entry in entries)
    left = [length - len(entry['token_ids']) for entry in entries]
    tokens = [[pad] * count + entry['token_ids'] for count, entry in zip(left, entries)]
    return torch.tensor(tokens, device='cuda'), torch.tensor(left, device='cuda')


class Planes:
    def __init__(self, length, positions):
        self.length = length
        self.positions = positions
        self.planes = {}

    def update(self, key, value, plane, kwargs=None):
        index = self.positions if kwargs is None else kwargs['cache_position']
        if plane not in self.planes:
            shape = (*key.shape[:2], self.length, key.size(-1))
            self.planes[plane] = (key.new_zeros(shape), value.new_zeros(shape))
        keys, values = self.planes[plane]
        keys.index_copy_(2, index, key)
        values.index_copy_(2, index, value)
        if key.size(2) > 1:
            return key, value
        return keys, values


def attention_mask(columns, positions, left):
    return ((columns[None, :] >= left[:, None])[:, None, None, :]
            & (columns[None, :] <= positions[:, None])[None, None])


def graph_of(work):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = work()
    return graph, result


def read_ouro(model, tokens, left, positions, columns, cache, timing=None):
    core = model.model
    hidden = core.embed_tokens(tokens)
    rotary = core.rotary_emb(hidden, (positions - left[:, None]).clamp_min(0))
    mask = attention_mask(columns, positions, left)
    heads = []
    mixed = 0
    remaining = torch.ones_like(hidden[:, -1:, :1])
    for depth in range(4):
        for layer in core.layers:
            hidden = layer(hidden, attention_mask=mask, past_key_value=cache,
                           cache_position=positions, position_embeddings=rotary, current_ut=depth)
        hidden = core.norm(hidden)
        last = hidden[:, -1:, :]
        head = model.lm_head(last).squeeze(1)
        if depth < 3:
            gate = core.early_exit_gate(last).sigmoid()
            weight = remaining * gate
            remaining = remaining * (1 - gate)
        else:
            weight = remaining
        mixed = mixed + head * weight.squeeze(1).to(head.dtype)
        heads.append(head)
        if timing is not None:
            timing[depth].record()
    return torch.stack((*heads, mixed), -2)


def stop_at(tokenizer, dataset, tokens):
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    boundary = stop_boundary(dataset, text)
    if boundary < len(text):
        for count in range(1, len(tokens) + 1):
            if len(tokenizer.decode(tokens[:count], skip_special_tokens=True)) >= boundary:
                return count, text[:boundary]
    return len(tokens), text


def stop_boundary(dataset, text):
    markers = ('\n\nQuestion:', '\nQuestion:') if dataset == 'gsm8k' else ('\nclass ', '\ndef ', '\n#', '\nif __name__', '\nprint(')
    return min((text.index(marker) for marker in markers if marker in text), default=len(text))


def queued_batches(queue, capacity):
    while True:
        with queue.open('r+') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            tasks = json.load(handle)
            chosen = next((index for index, task in enumerate(tasks) if task['count'] <= capacity), None)
            if chosen is None:
                return
            task = tasks.pop(chosen)
            handle.seek(0)
            json.dump(tasks, handle)
            handle.truncate()
        yield task['dataset'], task['sampler'], task['offset'], task['count']


def ouro_batch(model, tokenizer, entries, args, dest):
    tokens, left = batch_inputs(entries, tokenizer.eos_token_id)
    batch, prompt_length = tokens.shape
    length = math.ceil((prompt_length + args.tokens) / 128) * 128
    columns = torch.arange(length, device='cuda')
    position = columns[prompt_length:prompt_length + 1].clone()
    cache = Planes(length, position)
    first = read_ouro(model, tokens, left, columns[:prompt_length], columns[:prompt_length], cache)
    step_tokens = tokens[:, -1:].clone()
    events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)]

    def forward():
        events[0].record()
        return read_ouro(model, step_tokens, left, position, columns, cache, events[1:])

    graph, current = graph_of(forward)
    sampler_rng = torch.Generator(device='cuda').manual_seed(SEED + args.offset)
    residual_rng = torch.Generator(device='cuda').manual_seed(SEED + 1 + args.offset)
    alive = torch.ones(batch, dtype=torch.bool, device='cuda')
    traces, generated, joint, gains, active, depth_ms = [], [], [], [], [], []
    for index in range(args.tokens):
        if index:
            graph.replay()
        heads = current if index else first
        prob = probability(heads[..., 4, :], args.sampler)
        sampled = prob.argmax(-1, keepdim=True) if args.sampler == 'G' else draw(prob, sampler_rng)
        masses, hits = ouro_metrics(heads, args.sampler, residual_rng)
        traces.append(heads.cpu())
        generated.append(sampled.cpu().squeeze(-1))
        joint.append(masses.cpu())
        gains.append(hits.cpu())
        active.append(alive.cpu())
        if index:
            depth_ms.append([events[0].elapsed_time(event) for event in events[1:]])
            position.add_(1)
        alive &= sampled.squeeze(-1) != tokenizer.eos_token_id
        step_tokens.copy_(sampled)
        if index % 16 == 15 and not alive.any().item():
            break

    ids = torch.stack(generated, 1)
    active = torch.stack(active, 1)
    joint, gains = torch.stack(joint, 1), torch.stack(gains, 1)
    for row, entry in enumerate(entries):
        stop = int(active[row].sum())
        stop, text = stop_at(tokenizer, args.dataset, ids[row, :stop].tolist())
        active[row, stop:] = False
        entry.update(completion=text, generated_ids=ids[row, :stop].tolist(), sampler=args.sampler,
                     prefix_sha256=hashlib.sha256(json.dumps(entry['token_ids']).encode()).hexdigest())
    from safetensors.torch import save_file
    save_file(dict(logits=torch.stack(traces, 1), active=active, tokens=ids, masses=joint, gains=gains,
                   depth_ms=torch.tensor(depth_ms)), str(dest / 'trace.safetensors'))
    (dest / 'prompts.json').write_text(json.dumps(entries, ensure_ascii=False, indent=2))
    result = dict(model='ouro', groups=METHODS, slots=SLOTS, sampler=args.sampler, dataset=args.dataset,
                  b=1, trajectory='target_AR', positions=int(active.sum()), requests=[
                      dict(id=entry['id'], positions=int(mask.sum()), residual=float(mass[mask, 0].double().sum()),
                           acceptance=float(mass[mask, 1].double().sum()), hits=hit[mask].double().sum(0).tolist())
                      for entry, mask, mass, hit in zip(entries, active, joint, gains)])
    (dest / 'stats.json').write_text(json.dumps(result, indent=2))
    print(dest, result['positions'], flush=True)


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('ouro', 'huginn'))
    parser.add_argument('dataset', choices=('gsm8k', 'humanevalplus'))
    parser.add_argument('sampler', choices=('G', 'S07', 'S10'))
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--batch', type=int, default=10)
    parser.add_argument('--tokens', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--queue', type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED + args.offset)
    path = str(Path(os.environ.get('FREEWAKE_MODELS', 'models'), args.model).absolute())
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    implementation = {'attn_implementation': 'sdpa'} if args.model == 'ouro' else {}
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16,
                                                device_map={'': 'cuda:0'}, **implementation).eval()
    print(args, torch.cuda.get_device_name(), flush=True)
    if args.model == 'huginn':
        from huginn import huginn_batch
    capacity = args.batch
    end = args.offset + args.count
    batches = (queued_batches(args.queue, capacity) if args.queue else
               ((args.dataset, args.sampler, start, min(capacity, end - start))
                for start in range(args.offset, end, capacity)))
    cached_prompts = {}
    for dataset, sampler, start, count in batches:
        if dataset not in cached_prompts:
            cached_prompts[dataset] = prompts(dataset, max(50, end), tokenizer)
        args.dataset, args.sampler, args.offset = dataset, sampler, start
        dest = args.output / args.model / args.dataset / args.sampler / f'{args.offset:03d}'
        dest.mkdir(parents=True, exist_ok=True)
        run = ouro_batch if args.model == 'ouro' else huginn_batch
        print('running', dest, count, flush=True)
        run(model, tokenizer, [dict(entry) for entry in cached_prompts[dataset][start:start + count]], args, dest)
        if args.queue:
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
