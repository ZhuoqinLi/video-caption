import argparse
from bisect import insort
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer

from diagnostics import SEED, prompts
from huginn import Huginn, TARGET


ANCHORS = {'anchor8': 1 / 7, 'anchor8k': 1 / 7, 'anchor14': .14, 'anchor15': .15, 'anchor20': .20}
LATENT = {'latent085': .085, 'latent100': .10, 'latent120': .12, 'latent160': .16}
NUMBER = re.compile(r'-?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)')
CODE_STOP = re.compile(r'\n(?:```|def |class |#|if |print\(|assert |@|from |import |[^\s])')
GSM_STOP = re.compile(r'\n(?:Question:|Q:)')
GSM_ANSWER = re.compile(r'The answer is (-?[\d,]+(?:\.\d+)?)\.(?=\s|$)')


class Cache:
    def __init__(self, model, capacity, max_depth, anchored):
        self.shape = (1, model.config.num_attention_heads, capacity, model.config.head_dim)
        self.bank = torch.empty((2, 4 + 4 * max_depth, *self.shape), device='cuda', dtype=torch.bfloat16)
        self.mature = torch.empty((2, 4, *self.shape), device='cuda', dtype=torch.bfloat16) if anchored else None
        self.read_depth = 0

    def update(self, key, value, plane, kwargs):
        keys, values = self.bank[:, plane].unbind()
        end = self.end
        keys[:, :, end - key.size(2):end].copy_(key)
        values[:, :, end - value.size(2):end].copy_(value)
        if 2 <= plane < 2 + 4 * self.read_depth:
            keys, values = self.mature[:, (plane - 2) % 4].unbind()
            keys[:, :, end - 1:end].copy_(key)
            values[:, :, end - 1:end].copy_(value)
        return keys[:, :, :end], values[:, :, :end]

    def commit(self, depth, max_depth):
        start = 2 + 4 * (depth - 1)
        last = self.bank[:, start:start + 4, :, :, self.end - 1:self.end]
        if depth < max_depth:
            holes = self.bank[:, start + 4:-2, :, :, self.end - 1:self.end]
            holes.view(2, max_depth - depth, 4, *last.shape[2:]).copy_(last.unsqueeze(1))
        if self.mature is not None:
            self.mature[:, :, :, :, self.end - 1:self.end].copy_(last)


class AR(Huginn):
    def attention(self, layer, hidden, rotary, position, mask, plane, mode):
        batch, length, width = hidden.shape
        parts = layer.Wqkv(hidden).split(layer.chunks, dim=-1)
        query, key, value = (part.reshape(batch, length, -1, layer.head_dim) for part in parts)
        qb, kb = layer.qk_bias.split(1, dim=0)
        query, key = self.rope((query + qb).to(query.dtype), (key + kb).to(key.dtype), rotary)
        query, key, value = (part.transpose(1, 2) for part in (query, key, value))
        keys, values = self.cache.update(key, value, plane, {'cache_position': position})
        output = functional.scaled_dot_product_attention(query, keys, values, is_causal=mode == 'prefill')
        return layer.proj(output.transpose(1, 2).reshape(batch, length, width).contiguous())

    def generate(self, entry, tokenizer, method, limit, threshold, stop_ids, calibration=False,
                 full_prefill=False, trace=False):
        seed = int.from_bytes(hashlib.sha256(entry['id'].encode()).digest()[:4], 'little')
        torch.manual_seed(SEED + seed)
        tokens = torch.tensor([entry['token_ids']], device='cuda')
        prompt_length = tokens.size(1)
        max_depth = int(method[1:]) if method.startswith('d') and method[1:].isdigit() else TARGET
        anchored = method in ANCHORS or calibration
        latent = method == 'latent' or method in LATENT
        controlled = method in ('anchor8', 'anchor8k')
        last_only = method in LATENT
        chat_cot = entry.get('chat_cot', False)
        ordered_margins = []
        anchored_count = 0
        shallow_streak = 0
        generated, margins = [], []
        steps = []
        depth_counts = Counter()
        start = perf_counter()
        self.cache.end = prompt_length
        positions = self.columns[:prompt_length]
        embeds, rotary, mask = self.prelude(tokens, positions, 'prefill')
        hidden = self.model.initialize_state(embeds)
        prefill_depth = TARGET if full_prefill else max_depth
        for depth in range(1, prefill_depth + 1):
            hidden = self.loop(hidden, embeds, rotary, positions, mask, depth, (), 'prefill')
        if self.cache.mature is not None:
            self.cache.mature[:, :, :, :, :prompt_length].copy_(self.cache.bank[:, 126:130, :, :, :prompt_length])
        logits = self.coda(hidden, rotary, positions, mask, 'prefill')
        depth = prefill_depth
        reason, text = 'limit', ''
        for output_index in range(limit):
            token = logits.argmax(dim=-1, keepdim=True)
            ident = token.item()
            generated.append(ident)
            depth_counts[depth] += 1
            if ident in stop_ids:
                reason = 'eos'
                break
            if (output_index + 1) % 8 == 0:
                text = tokenizer.decode(generated, skip_special_tokens=True)
                if entry['dataset'] == 'gsm8k':
                    finished = GSM_STOP.search(text) or re.search(r'####\s*[-+0-9,.]+\s*\n', text)
                    if chat_cot:
                        finished = finished or GSM_ANSWER.search(text)
                else:
                    finished = CODE_STOP.search(text)
                if finished:
                    reason = 'delimiter'
                    break
            if output_index + 1 == limit:
                break
            position = prompt_length + output_index
            positions = self.columns[position:position + 1]
            self.cache.end = position + 1
            embeds, rotary, mask = self.prelude(token, positions, 'decode')
            hidden = self.model.initialize_state(embeds)
            self.cache.read_depth = 4 if anchored else TARGET if last_only else 0
            if trace:
                step = dict(position=output_index + 2)
                if not anchored:
                    mature_hidden = hidden
                    self.cache.read_depth = 4
                    for probe_depth in range(1, 5):
                        mature_hidden = self.loop(mature_hidden, embeds, rotary, positions, mask, probe_depth, (), 'decode')
                    step['mature_on_full_d4'] = top_two(self.coda(mature_hidden, rotary, positions, mask, 'decode'))
                    self.cache.read_depth = 0
            for depth in range(1, max_depth + 1):
                prev = hidden
                hidden = self.loop(hidden, embeds, rotary, positions, mask, depth, (), 'decode')
                if anchored and depth == 4:
                    self.cache.read_depth = 0
                    logits = self.coda(hidden, rotary, positions, mask, 'decode')
                    top = logits.float().topk(2, dim=-1).values
                    margin = (top[..., 0] - top[..., 1]).item()
                    margins.append(margin)
                    if controlled:
                        budget = len(margins) / 7 - anchored_count
                        quantile = min(.95, 1 / 7 + .14 * max(0, budget - 1))
                        ceiling = (ordered_margins[int(quantile * len(ordered_margins))]
                                   if ordered_margins else threshold)
                        force = method == 'anchor8k' and shallow_streak >= 8
                        deepen = budget >= 1 and (margin <= ceiling or force)
                        insort(ordered_margins, margin)
                        anchored_count += deepen
                    else:
                        deepen = margin < threshold
                    shallow_streak = 0 if deepen else shallow_streak + 1
                    if trace:
                        step.update(d4=top_two(logits), budget=budget, ceiling=ceiling, deepen=deepen)
                        if not deepen:
                            deep_hidden = hidden
                            for probe_depth in range(5, TARGET + 1):
                                deep_hidden = self.loop(deep_hidden, embeds, rotary, positions, mask, probe_depth, (), 'decode')
                            step['d32'] = top_two(self.coda(deep_hidden, rotary, positions, mask, 'decode'))
                            logits = self.coda(hidden, rotary, positions, mask, 'decode')
                    if not deepen:
                        break
                if trace and not anchored and depth == 4:
                    step['d4'] = top_two(self.coda(hidden, rotary, positions, mask, 'decode'))
                if latent and depth >= 4 and ((hidden - prev).norm(dim=-1) / hidden.norm(dim=-1)).item() < threshold:
                    break
            if not anchored or depth != 4:
                logits = self.coda(hidden, rotary, positions, mask, 'decode')
            if trace:
                if depth == TARGET:
                    step['d32'] = top_two(logits)
                steps.append(step)
            if anchored or latent or trace:
                self.cache.commit(depth, depth if last_only else max_depth)
            self.cache.read_depth = 0
        text = tokenizer.decode(generated, skip_special_tokens=True)
        if entry['dataset'] == 'gsm8k':
            text = GSM_STOP.split(text, maxsplit=1)[0]
        else:
            text = CODE_STOP.split(text, maxsplit=1)[0]
        return dict(task_id=entry['id'], method=method, completion=text, generated=len(generated),
                    depth_counts=dict(depth_counts), decode_loops=sum(depth * count for depth, count in depth_counts.items()),
                    prefill_depth=prefill_depth, seconds=perf_counter() - start, stop=reason,
                    anchor_tokens=depth_counts[TARGET] - 1 if anchored else 0,
                    margin_checks=len(margins), **({'margins': margins} if calibration else {}),
                    **({'tokens': generated, 'steps': steps} if trace else {}))


def top_two(logits):
    values, indices = logits.float().flatten().topk(2)
    return dict(ids=indices.tolist(), logits=values.tolist(), margin=(values[0] - values[1]).item())


def chat_examples(tokenizer, path, entries):
    import yaml

    messages = []
    for example in yaml.safe_load(path.read_text())['fewshot_config']['samples']:
        messages.extend([dict(role='user', content=f"Q: {example['question']}\n\nA:"),
                         dict(role='assistant', content=example['target'])])
    for entry in entries:
        question = entry['prompt'].removeprefix('Question: ').split('\nAnswer:', 1)[0]
        chat = messages + [dict(role='user', content=f'Q: {question}\n\nA:')]
        entry['token_ids'] = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        entry['chat_cot'] = True


def answer(text):
    numbers = NUMBER.findall(text.rsplit('####', 1)[-1].rstrip().rstrip('.'))
    return Decimal(numbers[-1].replace(',', '')) if numbers else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('gsm8k', 'humanevalplus'), required=True)
    parser.add_argument('--methods', nargs='+', required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--stop', type=int)
    parser.add_argument('--calibration', type=int, default=8)
    parser.add_argument('--latent-epsilon', type=float, default=.03)
    parser.add_argument('--gsm8k-cot', type=Path)
    parser.add_argument('--trace-task')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    path = str(Path('models/huginn').absolute())
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                device_map={'': 'cuda:0'}).eval()
    entries = prompts(args.dataset, 2000, tokenizer)
    if args.dataset == 'gsm8k':
        gold = [answer(json.loads(row)['answer']) for row in Path('data/gsm8k.jsonl').read_text().splitlines()]
        calibration, entries = entries[args.count:args.count + args.calibration], entries[:args.count]
    else:
        calibration = [entry for entry in entries if int(entry['id'].split('/')[1]) < args.calibration]
        entries = [entry for entry in entries if int(entry['id'].split('/')[1]) >= args.calibration][:args.count]
    entries = entries[args.shard::args.shards][args.start:args.stop]
    if args.trace_task:
        entries = [entry for entry in entries if entry['id'] == args.trace_task]
    if args.gsm8k_cot:
        chat_examples(tokenizer, args.gsm8k_cot, entries + calibration)
    capacity = max(len(entry['token_ids']) for entry in entries + calibration) + args.tokens
    columns = torch.arange(capacity, device='cuda')
    stop_ids = set(model.generation_config.eos_token_id)
    print(f'{args.dataset}: {len(entries)} requests, cap={args.tokens}, gpu={torch.cuda.get_device_name()}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        anchored = method in ANCHORS or method == 'calibrate'
        max_depth = int(method[1:]) if method.startswith('d') and method[1:].isdigit() else TARGET
        cache = Cache(model, capacity, TARGET if args.gsm8k_cot else max_depth,
                      anchored or method in LATENT or bool(args.trace_task))
        decoder = AR(model, cache, torch.zeros(1, device='cuda', dtype=torch.long), columns)
        if method in ANCHORS and not (args.gsm8k_cot and method in ('anchor8', 'anchor8k')):
            calibration_path = args.out / f'{args.dataset}-calibrate.jsonl'
            values = [margin for line in calibration_path.read_text().splitlines() for margin in json.loads(line)['margins']]
            threshold = torch.quantile(torch.tensor(values), ANCHORS[method]).item()
        else:
            threshold = LATENT.get(method, args.latent_epsilon if method == 'latent' else -float('inf'))
        subset = calibration if method == 'calibrate' else entries
        suffix = '' if method == 'calibrate' else f'-{args.shard + args.start}'
        with (args.out / f'{args.dataset}-{method}{suffix}.jsonl').open('w', buffering=1) as handle:
            for index, entry in enumerate(subset, 1):
                result = decoder.generate(entry, tokenizer, method, args.tokens, threshold, stop_ids,
                                          method == 'calibrate', bool(args.gsm8k_cot), bool(args.trace_task))
                if args.dataset == 'gsm8k':
                    expected = gold[int(entry['id'].split('/')[-1])]
                    prediction = answer(result['completion'])
                    if args.gsm8k_cot:
                        strict = GSM_ANSWER.search(result['completion'])
                        result.update(strict_prediction=str(answer(strict[1]) if strict else None),
                                      strict_correct=bool(strict and answer(strict[1]) == expected))
                        prediction = answer(strict[1]) if strict else prediction
                    result.update(expected=str(expected), prediction=str(prediction), correct=prediction == expected)
                if anchored and method != 'calibrate' or method == 'latent' or method in LATENT:
                    result['threshold'] = threshold
                handle.write(json.dumps(result) + '\n')
                print(method, index, result['task_id'], result['generated'], round(result['seconds'], 2),
                      result.get('correct', ''), flush=True)
        del decoder, cache


if __name__ == '__main__':
    main()
