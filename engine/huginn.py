import hashlib
import importlib
import json
import math
import os

import torch
import torch.nn.functional as functional
from safetensors.torch import save_file

from diagnostics import SEED, SLOTS, Planes, attention_mask, batch_inputs, cache_gains, draw, graph_of, probability, stop_at, stop_boundary


GROUPS = ('Native d2', 'Native d4', 'Native d8', 'Mature d2', 'Mature d4',
          'Selective Mature d2', 'Selective Mature d4')
TARGET = 32


class RecurrentOps:
    def __init__(self, model, length=None):
        self.model = model
        self.blocks = model.transformer
        source = importlib.import_module(type(model).__module__)
        self.raven = hasattr(model, 'rotary_emb') and not hasattr(model, 'freqs_cis')
        if self.raven:
            self.rope = source.apply_rotary_pos_emb
            self.rotary_cache = None
            if length is not None:
                embed = self.blocks.wte.weight
                coords = torch.arange(length, device=embed.device)[None]
                self.rotary_cache = torch.stack(model.rotary_emb(embed, coords)).squeeze(1)
        else:
            self.rope = source.apply_rotary_emb_complex_like

    def rotary_at(self, positions):
        if self.raven:
            if self.rotary_cache is None:
                return self.model.rotary_emb(self.blocks.wte.weight, positions if positions.ndim == 2 else positions[None])
            values = self.rotary_cache[:, positions]
            return values.unsqueeze(1) if positions.ndim == 1 else values
        return self.model.freqs_cis[:, positions] if positions.ndim == 1 else self.model.freqs_cis[0, positions]

    def project(self, attention, hidden, rotary):
        batch, length, _ = hidden.shape
        query, key, value = attention.Wqkv(hidden).split(attention.chunks, dim=-1)
        query, key, value = (part.reshape(batch, length, -1, attention.head_dim) for part in (query, key, value))
        if hasattr(attention, 'qk_bias'):
            bias_q, bias_k = attention.qk_bias.split(1, dim=0)
            query = (query + bias_q).to(query.dtype)
            key = (key + bias_k[..., :key.size(2), :]).to(key.dtype)
        if self.raven:
            query, key = self.rope(query.transpose(1, 2), key.transpose(1, 2), *rotary)
            query, key = query.transpose(1, 2), key.transpose(1, 2)
        else:
            query, key = self.rope(query, key, rotary)
        return query, key, value

    def residual(self, layer, hidden, contextualized):
        hidden = contextualized + hidden
        return hidden if self.raven else layer.norm_2(hidden)

    def ffn(self, layer, hidden):
        if self.raven:
            return layer.mlp(layer.norm_2(hidden)) + hidden
        return layer.norm_4(layer.mlp(layer.norm_3(hidden)) + hidden)

    def pre_coda(self, hidden):
        return hidden if self.raven else self.blocks.ln_f(hidden)


class Huginn:
    def __init__(self, model, cache, left, columns, ops=None):
        self.model = model
        self.blocks = model.transformer
        self.cache = cache
        self.left = left
        self.columns = columns
        self.scratch = columns[-1:]
        self.ops = ops or RecurrentOps(model)

    def attention(self, layer, hidden, rotary, position, mask, plane, mode):
        batch, length, width = hidden.shape
        query, key, value = self.ops.project(layer, hidden, rotary)
        query, key, value = (part.transpose(1, 2) for part in (query, key, value))
        index = self.scratch if mode == 'draft' else position
        keys, values = self.cache.update(key, value, plane, {'cache_position': index})
        if mode == 'prefill':
            keys, values = key, value
        output = functional.scaled_dot_product_attention(query, keys, values, attn_mask=mask,
                                                         enable_gqa=query.size(1) != keys.size(1))
        return layer.proj(output.transpose(1, 2).reshape(batch, length, width).contiguous())

    def block(self, layer, hidden, rot, position, mask, plane, mode):
        contextualized = self.attention(layer.attn, layer.norm_1(hidden), rot, position, mask, plane, mode)
        hidden = self.ops.residual(layer, hidden, contextualized)
        return self.ops.ffn(layer, hidden)

    def prelude(self, tokens, positions, mode):
        columns = positions if mode == 'prefill' else self.columns
        rot = self.ops.rotary_at((positions - self.left[:, None]).clamp_min(0))
        mask = attention_mask(columns, positions, self.left)
        hidden = self.blocks.wte(tokens) * self.model.emb_scale
        for layer, block in enumerate(self.blocks.prelude):
            hidden = self.block(block, hidden, rot, positions, mask, layer, mode)
        return hidden, rot, mask

    def loop(self, hidden, embeds, rot, pos, mask, depth, layers, mode):
        hidden = self.blocks.adapter(torch.cat((hidden, embeds), dim=-1))
        for layer, block in enumerate(self.blocks.core_block):
            plane = len(self.blocks.prelude) + len(self.blocks.core_block) * ((TARGET if layer in layers else depth) - 1) + layer
            hidden = self.block(block, hidden, rot, pos, mask, plane, mode)
        return hidden

    def coda(self, hidden, rot, pos, mask, mode, readout=True):
        hidden = self.ops.pre_coda(hidden)
        for layer, block in enumerate(self.blocks.coda):
            hidden = self.block(block, hidden, rot, pos, mask, -1 - layer, mode)
        if readout:
            return self.model.lm_head(self.blocks.ln_f(hidden[:, -1, :]))

    def prefill(self, tokens, position):
        embeds, rot, mask = self.prelude(tokens, position, 'prefill')
        hidden = self.model.initialize_state(embeds)
        for depth in range(1, TARGET + 1):
            hidden = self.loop(hidden, embeds, rot, position, mask, depth, (), 'prefill')
        self.coda(hidden, rot, position, mask, 'prefill', readout=False)

    def step(self, tokens, position, initial, events):
        events['start'].record()
        embeds, rot, exact_mask = self.prelude(tokens, position, 'exact')
        scratch_mask = attention_mask(self.columns, position - 1, self.left) | (self.columns == self.scratch)
        events['prelude'].record()
        heads = []
        hidden = initial
        for depth in range(1, TARGET + 1):
            hidden = self.loop(hidden, embeds, rot, position, exact_mask, depth, (), 'exact')
            if depth in (2, 4, 8):
                label = f'Native d{depth}'
                events[label][0].record()
                heads.append(self.coda(hidden, rot, position, scratch_mask, 'draft'))
                events[label][1].record()
        for name, mask in (('Mature', (0, 1, 2, 3)), ('Selective Mature', (0, 1))):
            hidden_draft = initial
            events[name].record()
            for depth in range(1, 5):
                hidden_draft = self.loop(hidden_draft, embeds, rot, position, scratch_mask, depth, mask, 'draft')
                if depth in (2, 4):
                    label = f'{name} d{depth}'
                    events[label][0].record()
                    heads.append(self.coda(hidden_draft, rot, position, scratch_mask, 'draft'))
                    events[label][1].record()
        target = self.coda(hidden, rot, position, exact_mask, 'exact')
        return torch.stack(heads), target


def timing_ms(events):
    prelude = events['start'].elapsed_time(events['prelude'])
    times = []
    for name, depths, start in (('Native', (2, 4, 8), events['prelude']),
                                ('Mature', (2, 4), events['Mature']),
                                ('Selective Mature', (2, 4), events['Selective Mature'])):
        coda_ms = 0
        for depth in depths:
            left, right = events[f'{name} d{depth}']
            readout = left.elapsed_time(right)
            times.append(prelude + start.elapsed_time(left) - coda_ms + readout)
            coda_ms += readout
    return times


def huginn_batch(model, tokenizer, entries, args, dest):
    tokens, left = batch_inputs(entries, tokenizer.pad_token_id)
    batch, prompt_length = tokens.shape
    length = math.ceil((prompt_length + args.tokens + 1) / 128) * 128
    columns = torch.arange(length, device='cuda')
    position = columns[prompt_length - 1:prompt_length].clone()
    adapter = Huginn(model, Planes(length, position), left, columns)
    adapter.prefill(tokens[:, :-1], columns[:prompt_length - 1])
    step_tokens = tokens[:, -1:].contiguous()
    noise = torch.empty(batch, 1, model.config.n_embd, dtype=torch.bfloat16, device='cuda')
    state_rng = torch.Generator(device='cuda').manual_seed(SEED + args.offset + 3)
    sampler_rng = torch.Generator(device='cuda').manual_seed(SEED + args.offset + 4)
    def initial():
        std = model.config.init_values['std']
        torch.nn.init.trunc_normal_(noise, std=std, a=-3 * std, b=3 * std, generator=state_rng)
        noise.mul_(model.emb_scale)

    def event():
        return torch.cuda.Event(enable_timing=True, external=True)

    events = {key: (event(), event()) for key in GROUPS}
    events.update({name: event() for name in ('start', 'prelude', 'Mature', 'Selective Mature')})
    graph, (heads, target) = graph_of(lambda: adapter.step(step_tokens, position, noise, events))
    alive = torch.ones(batch, device='cuda', dtype=torch.bool)
    generated, active, metrics, coverage, timing = [], [], [], [], []
    generated_ids = [[] for _ in entries]
    for index in range(args.tokens):
        initial()
        graph.replay()
        exact = probability(target, args.sampler)
        proposal = probability(heads, args.sampler)
        residual = (exact[None] - proposal).relu()
        acceptance = torch.minimum(exact[None], proposal).sum(-1)
        top1 = (heads.argmax(-1) == target.argmax(-1)[None]).float()
        score = heads if args.sampler == 'G' else proposal
        covered = cache_gains(residual, score, heads.argmax(-1, keepdim=True))
        sampled = exact.argmax(-1, keepdim=True) if args.sampler == 'G' else draw(exact, sampler_rng)
        metrics.append(torch.stack((acceptance, residual.sum(-1), top1), -1).transpose(0, 1).cpu())
        coverage.append(covered.transpose(0, 1).cpu())
        timing.append(timing_ms(events))
        ids_step = sampled.cpu().squeeze(-1)
        generated.append(ids_step)
        for prefix, token in zip(generated_ids, ids_step.tolist()):
            prefix.append(token)
        active.append(alive.cpu())
        position.add_(1)
        alive &= sampled.squeeze(-1) != tokenizer.eos_token_id
        step_tokens.copy_(sampled)
        if index % 16 == 15:
            decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            still_generating = [stop_boundary(args.dataset, text) == len(text) for text in decoded]
            alive &= torch.tensor(still_generating, device='cuda')
            if not alive.any().item():
                break
    ids = torch.stack(generated, 1)
    active = torch.stack(active, 1)
    metrics, coverage = torch.stack(metrics, 1), torch.stack(coverage, 1)
    for row, entry in enumerate(entries):
        stop = int(active[row].sum())
        stop, text = stop_at(tokenizer, args.dataset, ids[row, :stop].tolist())
        active[row, stop:] = False
        entry.update(completion=text, generated_ids=ids[row, :stop].tolist(), sampler=args.sampler,
                     prefix_sha256=hashlib.sha256(json.dumps(entry['token_ids']).encode()).hexdigest())
    times = torch.tensor(timing)
    save_file(dict(metrics=metrics, gains=coverage, active=active, tokens=ids, draft_ms=times), str(dest / 'probe.safetensors'))
    (dest / 'prompts.json').write_text(json.dumps(entries, ensure_ascii=False, indent=2))
    result = dict(model='huginn', groups=GROUPS, slots=SLOTS, sampler=args.sampler, dataset=args.dataset,
                  T=TARGET, D=0, r=TARGET, layers=[0, 1], oracle_context=True, trajectory='teacher_forced_target_AR',
                  gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                  residual_ranker='proposal top-k excluding draft argmax', positions=int(active.sum()),
                  draft_ms=times[active.any(0)].double().sum(0).tolist(), requests=[
                      dict(id=entry['id'], positions=int(mask.sum()), acceptance=metric[mask, :, 0].double().sum(0).tolist(),
                           residual=metric[mask, :, 1].double().sum(0).tolist(), hits=hit[mask].double().sum(0).tolist())
                      for entry, mask, metric, hit in zip(entries, active, metrics, coverage)])
    (dest / 'stats.json').write_text(json.dumps(result, indent=2))
    print(dest, result['positions'], flush=True)
