import os
from hashlib import blake2b
from time import perf_counter

import torch
import triton

from diagnostics import batch_inputs
from huginn import Huginn, RecurrentOps, TARGET
from ouro_rows import cuda_int, row_attention
from planefuse_profile import stage
from planefuse_rows import CompactPlanes, recurrent_rows


if os.environ.get('PLANEFUSE_CPP_ROWPACK') == '1':
    from planefuse_rowpack_native import pack_rows
else:
    pack_rows = None


def initialize_tape(shape, std, embedding_scale):
    tape = torch.randn(shape, dtype=torch.bfloat16, device='cuda')
    if std <= 0:
        return tape.zero_()
    torch.nn.init.trunc_normal_(tape, mean=0.0, std=std, a=-3 * std, b=3 * std)
    if embedding_scale != 1:
        tape.mul_(embedding_scale)
    return tape


class BankPrefill:
    def __init__(self, engine, slots, valid):
        self.engine, self.slots, self.valid = engine, slots, valid

    def update(self, key, value, plane, kwargs):
        return self.write(key, value, plane, self.slots)

    def write(self, key, value, plane, slots):
        if plane < 0:
            bank, layer, depth = self.engine.coda_bank, -1 - plane, 0
        elif plane < len(self.engine.core.prelude):
            bank, layer, depth = self.engine.prelude_bank, plane, 0
        else:
            depth, layer = divmod(plane - len(self.engine.core.prelude), len(self.engine.core.core_block))
            bank = self.engine.core_bank
            if self.engine.compact:
                depth = self.engine.compact.plane_indices.get(depth)
                if depth is None:
                    return key, value
        slots = slots + depth * self.engine.capacity
        for source, dest in zip((key, value), bank):
            source = source.transpose(1, 2).flatten(0, 1)
            dest[layer].index_copy_(0, slots, source if self.valid is None else source.index_select(0, self.valid))
        return key, value


class ChunkPrefill(BankPrefill):
    def __init__(self, engine, slots):
        super().__init__(engine, slots, None)
        self.keys = engine.core_bank[0].new_empty((1, engine.kv_heads, slots.numel(), engine.dim))
        self.values = torch.empty_like(self.keys)

    def update(self, key, value, plane, kwargs):
        self.write(key, value, plane, self.slots[self.start:self.end])
        self.keys[:, :, self.start:self.end].copy_(key)
        self.values[:, :, self.start:self.end].copy_(value)
        return self.keys[:, :, :self.end], self.values[:, :, :self.end]


class SequentialDecodeCache:
    def __init__(self, engine):
        self.planes = [(engine.prelude_bank, layer, 0) for layer in range(len(engine.core.prelude))]
        self.planes.extend((engine.core_bank, layer, depth * engine.capacity)
                           for depth in range(engine.depth) for layer in range(len(engine.core.core_block)))
        self.planes.extend((engine.coda_bank, layer, 0) for layer in reversed(range(len(engine.core.coda))))

    def update(self, key, value, plane, kwargs):
        bank, layer, offset = self.planes[plane]
        result = []
        for plane_bank, vector in zip(bank, (key, value)):
            entry = plane_bank[layer, offset + self.base:]
            slots, heads, channels = entry.stride()
            view = entry.as_strided((self.batch, entry.size(1), self.position + 1, entry.size(2)),
                                    (self.span * slots, heads, slots, channels))
            view[:, :, -1:].copy_(vector)
            result.append(view)
        return tuple(result)


class Packed:
    def __init__(self, rows, timing=None, profile=False):
        self.nodes = [node for nodes, _, _, _ in rows for node in nodes]
        self.width = triton.cdiv(max(len(keys) for _, _, keys, _ in rows), 32) * 32
        self.grid = len(rows)
        if pack_rows is not None:
            buffers = pack_rows(rows, self.width, len(self.nodes))
            if timing is not None:
                self.submit_start = timing.clock()
            with stage(profile, 'core/rowpack/submit'):
                self.slots, self.queries, self.keys, self.bounds, self.counts = (
                    torch.from_numpy(buffer).to('cuda') for buffer in buffers
                )
            return
        slots, queries, bounds, keyslots, counts = [], [], [], [], []
        for nodes, writes, keys, offsets in rows:
            queries.append(list(range(len(bounds), len(bounds) + len(nodes))) + [-1] * (16 - len(nodes)))
            slots.extend(writes)
            bounds.extend((node.order + offset, node.end + offset) for node, offset in zip(nodes, offsets))
            keyslots.append(keys + [(0, 0, 0)] * (self.width - len(keys)))
            counts.append(len(keys))
        if timing is not None:
            self.submit_start = timing.clock()
        with stage(profile, 'core/rowpack/submit'):
            self.slots = torch.tensor(slots, device='cuda')
            self.queries, self.keys, self.bounds, self.counts = map(cuda_int, (queries, keyslots, bounds, counts))


class HuginnRows:
    depth = TARGET
    kv_bytes_per_cell = 4 * 55 * 96 * 4

    def __init__(self, model, capacity, entries, length, seed, target_depth=TARGET, exit_threshold=0.,
                 scratch_slots=0, group_ends=None, autoregressive=False):
        self.model, self.capacity = model, capacity
        self.depth = target_depth
        self.autoregressive = autoregressive
        self.exit_threshold = exit_threshold
        self.planefuse, self.core_rows = None, 0
        self.fuse_recurrent_rows = True
        self.profile_stages = False
        self.time_rowpack, self.rowpack_seconds = False, 0.
        self.rowpack_timing = None
        self.core = model.transformer
        self.ops = RecurrentOps(model, length)
        self.heads, self.dim = model.config.num_attention_heads, model.config.head_dim
        self.kv_heads = model.config.num_key_value_heads
        self.kv_bytes_per_cell = 4 * len(self.core.core_block) * self.kv_heads * self.dim
        self.prelude_bank = self.bank(len(self.core.prelude), 1)
        self.compact = CompactPlanes(capacity, self.depth, scratch_slots, group_ends) if scratch_slots else None
        self.core_bank = self.bank(len(self.core.core_block), self.depth if autoregressive else self.depth + 4,
                                   self.compact.size if self.compact else None)
        self.coda_bank = self.bank(len(self.core.coda), 1 if autoregressive else 3)
        if autoregressive:
            cache = SequentialDecodeCache(self)
            self.ar_decoder = Huginn(model, cache, None, torch.empty(0, device='cuda'), self.ops)
        self.seed, self.length = seed, length

    def initial_state(self, req):
        checksum = blake2b(req.ident.encode(), digest_size=8).digest()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed((int.from_bytes(checksum, 'little') + self.seed) % (2 ** 63))
            return initialize_tape((self.length, self.model.config.hidden_size),
                                   self.model.config.init_values['std'], self.model.emb_scale)

    def bank(self, layers, planes, slots=None):
        key = torch.empty((layers, slots or planes * self.capacity, self.kv_heads, self.dim),
                          dtype=torch.bfloat16, device='cuda')
        return key, torch.empty_like(key)

    def configure(self, mode, concurrent=1, pack_draft_depth=8, fill_draft_depth=None):
        self.mode = mode
        self.mature = mode == 'fill_mature' and concurrent <= 4
        self.draft_depth = pack_draft_depth if mode == 'pack' else fill_draft_depth or 4
        self.draft_depths = (self.draft_depth,) if mode == 'pack' or fill_draft_depth else (4, 8)
        if mode == 'ar':
            self.draft_depth, self.draft_depths = 0, ()

    def prefill(self, requests, eos):
        tokens, left = batch_inputs([dict(token_ids=req.prompt) for req in requests], eos)
        length = tokens.shape[1]
        columns = torch.arange(length, device='cuda')
        indices, slots, initials = [], [], []
        for index, req in enumerate(requests):
            req.initial = self.initial_state(req)
            size = len(req.history)
            indices.extend(range((index + 1) * length - size, (index + 1) * length))
            slots.extend(req.history)
            initials.append(torch.nn.functional.pad(req.initial[:size], (0, 0, length - size, 0)))
        cache = BankPrefill(self, torch.tensor(slots, device='cuda'), cuda_int(indices))
        forward = Huginn(self.model, cache, left, columns, self.ops)
        embed, rotary, mask = forward.prelude(tokens, columns, 'prefill')
        hidden = torch.stack(initials)
        for depth in range(1, self.depth + 1):
            hidden = forward.loop(hidden, embed, rotary, columns, mask, depth, (), 'prefill')
        logits = forward.coda(hidden, rotary, columns, mask, 'prefill')
        for req, target, embedded in zip(requests, logits.unbind(), embed[:, -1].unbind()):
            self.finish_prefill(req, target, embedded)

    def finish_prefill(self, req, target, embedded):
        req.root.depth = self.depth
        req.root.heads[4] = target
        if not self.autoregressive:
            req.root.heads.update({1: target, 2: target})
        req.root.embed = embedded
        req.root.codas.add(0)

    def prefill_chunks(self, req, size):
        req.initial = self.initial_state(req)
        length = len(req.prompt)
        columns = torch.arange(length, device='cuda')
        tokens = torch.tensor([req.prompt], device='cuda')
        cache = ChunkPrefill(self, torch.tensor(req.history, device='cuda'))
        forward = Huginn(self.model, cache, columns[:1], columns, self.ops)
        chunks = []
        for start in range(0, length, size):
            end = min(start + size, length)
            positions = columns[start:end]
            chunks.append((start, end, positions, self.ops.rotary_at(positions)))

        def apply(hidden, block, plane):
            for start, end, positions, rotary in chunks:
                cache.start, cache.end = start, end
                mask = (positions[:, None] >= columns[:end])[None, None]
                hidden[:, start:end] = forward.block(block, hidden[:, start:end], rotary,
                                                     positions, mask, plane, 'chunk')
                yield

        embed = self.core.wte(tokens) * self.model.emb_scale
        for plane, block in enumerate(self.core.prelude):
            yield from apply(embed, block, plane)
        hidden = req.initial[:length].unsqueeze(0)
        for depth in range(self.depth):
            for start, end, _, _ in chunks:
                hidden[:, start:end] = self.core.adapter(torch.cat((hidden[:, start:end], embed[:, start:end]), dim=-1))
            for layer, block in enumerate(self.core.core_block):
                yield from apply(hidden, block, len(self.core.prelude) + len(self.core.core_block) * depth + layer)
        hidden = self.ops.pre_coda(hidden)
        for layer, block in enumerate(self.core.coda):
            yield from apply(hidden, block, -1 - layer)
        target = self.model.lm_head(self.core.ln_f(hidden[:, -1, :])).squeeze(0)
        self.finish_prefill(req, target, embed[0, -1].clone())

    def advance_ar(self, requests):
        groups = []
        for req in sorted(requests, key=lambda req: req.slot_base):
            if (groups and groups[-1][-1].slot_base + self.length == req.slot_base
                    and groups[-1][-1].root.position == req.root.position):
                groups[-1].append(req)
            else:
                groups.append([req])
        for group in groups:
            self.ar_group(group)

    def ar_group(self, requests):
        position = requests[0].root.position
        for req in requests:
            if req.allocate(req.root) != req.slot_base + position:
                raise ValueError('Native AR requires contiguous request-local KV slots')
        decoder = self.ar_decoder
        decoder.cache.position = position
        decoder.cache.base, decoder.cache.batch, decoder.cache.span = requests[0].slot_base, len(requests), self.length
        rotary = self.ops.rotary_at(torch.arange(position, position + 1, device='cuda'))
        tokens = torch.tensor([[req.root.token] for req in requests], device='cuda')
        embed = self.core.wte(tokens) * self.model.emb_scale
        for plane, block in enumerate(self.core.prelude):
            embed = decoder.block(block, embed, rotary, None, None, plane, 'exact')
        hidden = torch.stack([req.initial[position:position + 1] for req in requests])
        for depth in range(1, self.depth + 1):
            hidden = decoder.loop(hidden, embed, rotary, None, None, depth, (), 'exact')
        target = decoder.coda(hidden, rotary, None, None, 'exact')
        self.core_rows += self.depth * len(requests)
        for req, logits in zip(requests, target.unbind()):
            for depth in range(self.depth):
                req.root.depth = depth
                req.count_row([req.root])
            req.root.depth = self.depth
            req.coda_rows += 1
            req.root.heads[4] = logits

    def at_positions(self, nodes):
        return self.ops.rotary_at(cuda_int([node.position for node in nodes]))

    def blocks(self, hidden, layers, banks, plan):
        profile = self.profile_stages
        block = 'core' if banks is self.core_bank else 'prelude' if banks is self.prelude_bank else 'coda'
        with stage(profile, block + '/positions'):
            rotary = self.at_positions(plan.nodes)
        for index, layer in enumerate(layers):
            attention = layer.attn
            with stage(profile, block + '/qkv'):
                normalized = layer.norm_1(hidden).unsqueeze(0)
                query, key, value = self.ops.project(attention, normalized, rotary)
                query = query.squeeze(0).contiguous()
                key = key.squeeze(0).contiguous()
                value = value.reshape(-1, self.kv_heads, self.dim).contiguous()
            with stage(profile, block + '/kv_write'):
                keys, values = banks[0][index], banks[1][index]
                keys.index_copy_(0, plan.slots, key)
                values.index_copy_(0, plan.slots, value)
                output = torch.empty_like(query)
            with stage(profile, block + '/attention'):
                row_attention[(plan.grid, self.heads)](query, keys, values, plan.queries, plan.keys, plan.bounds,
                                                        plan.counts, output, plan.width, self.heads, self.dim,
                                                        triton.next_power_of_2(self.dim), KV_HEADS=self.kv_heads, num_warps=4)
            with stage(profile, block + '/out_proj'):
                hidden = self.ops.residual(layer, hidden, attention.proj(output.flatten(1)))
            with stage(profile, block + '/ffn'):
                hidden = self.ops.ffn(layer, hidden)
        return hidden

    def on_plane(self, nodes, keys, plane):
        offset = plane * self.capacity
        writes = [node.slot + offset for node in nodes]
        if self.exit_threshold:
            reads = [(slot + min(plane, last) * self.capacity, begin, end) for slot, begin, end, last in keys]
        else:
            reads = [(slot + offset, begin, end) for slot, begin, end in keys]
        return nodes, writes, reads, [0] * len(nodes)

    def with_mature(self, row, req, ordered, depth):
        nodes, writes, reads, offsets = row
        shift = len(ordered) + 1
        draft_plane = self.depth + depth
        ready = set(nodes)
        mature_keys = [(slot + (self.depth - 1) * self.capacity, shift - 1, shift + len(ordered))
                       for slot in req.history[:-1]]
        for node in ordered:
            if node in ready or node.depth:
                plane = draft_plane if node in ready else node.depth - 1
                mature_keys.append((node.slot + plane * self.capacity, node.order + shift, node.end + shift))
        req.mature_work += len(nodes)
        req.work += len(nodes)
        return (nodes + nodes, writes + [node.slot + draft_plane * self.capacity for node in nodes],
                reads + mature_keys, offsets + [shift] * len(nodes))

    def readout(self, recipes, owners):
        if not recipes:
            return
        rows, states, labels = [], [], []
        for nodes, target, alias, mature in recipes:
            req = owners[nodes[0]]
            req.coda_rows += 1
            ordered = list(req.subtree(req.root))
            selected = set(nodes)
            keys = [(slot, -1, len(ordered)) for slot in req.history[:-1]]
            for node in ordered:
                if node in selected:
                    plane = target
                elif 0 in node.codas:
                    plane = 0
                elif target and node.codas:
                    plane = target if target in node.codas else max(node.codas)
                else:
                    continue
                keys.append((node.slot + plane * self.capacity, node.order, node.end))
            offset = target * self.capacity
            rows.append((nodes, [node.slot + offset for node in nodes], keys, [0] * len(nodes)))
            states.extend(node.mature_hidden if mature else node.hidden for node in nodes)
            labels.extend((target, alias) for _ in nodes)
        plan = Packed(rows)
        head = self.blocks(self.ops.pre_coda(torch.stack(states)), self.core.coda, self.coda_bank, plan)
        with stage(self.profile_stages, 'lm_head'):
            logits = self.model.lm_head(self.core.ln_f(head))
        for node, score, (target, alias) in zip(plan.nodes, logits.unbind(), labels):
            node.heads[alias] = score
            node.codas.add(target)
            if alias == 4:
                node.hidden = None

    def target_recipes(self, requests):
        for req in requests:
            ready = {}
            for node in req.subtree(req.root):
                if node.core_done and 4 not in node.heads and (node.parent is None or 4 in node.parent.heads or node.parent in ready):
                    ready[node] = None
                    if len(ready) == 16:
                        break
            if ready:
                yield list(ready), 0, 4, False

    def advance(self, rows, requests):
        owners = {node: req for req in requests for node in req.all_nodes}
        if not rows:
            self.readout(list(self.target_recipes(requests)), owners)
            return
        ordered = {req: list(req.subtree(req.root)) for req in requests} if self.mature else {}
        prelude = [self.on_plane(nodes, keys, 0) for nodes, keys in rows if nodes[0].depth == 0]
        recipes, core, tracks = [], [], []
        timing = self.rowpack_timing
        native_wall = native_cpu = 0.
        for nodes, keys in rows:
            depth = nodes[0].depth + 1
            if not self.planefuse:
                if timing is not None:
                    native_start = timing.clock()
                core_row = self.on_plane(nodes, keys, depth - 1)
                tracks.extend((node, False) for node in nodes)
                if self.mature and depth <= 4:
                    req = owners[nodes[0]]
                    core_row = self.with_mature(core_row, req, ordered[req], depth - 1)
                    tracks.extend((node, True) for node in nodes)
                core.append(core_row)
                if timing is not None:
                    native_end = timing.clock()
                    native_wall += native_end[0] - native_start[0]
                    native_cpu += native_end[1] - native_start[1]
            if depth == self.depth and not self.exit_threshold:
                recipes.append((nodes, 0, 4, False))
            elif self.mature and depth in (2, 4):
                recipes.append((nodes, depth // 2, depth // 2, True))
            elif not self.mature and depth in self.draft_depths:
                alias = self.draft_depths.index(depth) + 1
                recipes.append((nodes, alias, alias, False))
        if prelude:
            plan = Packed(prelude)
            tokens = torch.tensor([node.token for node in plan.nodes], device='cuda')
            hidden = self.core.wte(tokens) * self.model.emb_scale
            embeds = self.blocks(hidden, self.core.prelude, self.prelude_bank, plan)
            for node, embed in zip(plan.nodes, embeds.unbind()):
                node.embed = embed
        if self.time_rowpack:
            rowpack_start = perf_counter()
        if timing is not None:
            plan_start = timing.clock()
        with stage(self.profile_stages, 'core/rowpack'):
            if self.planefuse:
                depth_map = self.compact.depth_map if self.compact else (self.depth - 1,) * self.depth
                core = recurrent_rows(rows, requests, self.capacity, depth_map,
                                      False, self.fuse_recurrent_rows and self.planefuse != 'mapped', self.compact,
                                      reuse_shared=pack_rows is not None)
                tracks = [(node, False) for nodes, _, _, _ in core for node in nodes]
            self.core_rows += len(core)
            plan = Packed(core, timing, self.profile_stages and timing is not None)
        if timing is not None:
            timing.add(len(requests), native_wall, native_cpu, plan_start, plan.submit_start, timing.clock())
        if self.time_rowpack:
            self.rowpack_seconds += perf_counter() - rowpack_start
        with stage(self.profile_stages, 'core/adapter'):
            active = [(node, node.mature_hidden if draft else node.hidden) for node, draft in tracks]
            state = torch.stack([owners[node].initial[node.position] if previous is None else previous for node, previous in active])
            embed = torch.stack([node.embed for node in plan.nodes])
            hidden = self.core.adapter(torch.cat((state, embed), dim=-1))
        hidden = self.blocks(hidden, self.core.core_block, self.core_bank, plan)
        closed = set()
        if self.exit_threshold:
            selected = [(index, node) for index, (node, _) in enumerate(tracks)
                        if 12 <= node.depth + 1 < self.depth and (node.depth + 1) % 2 == 0]
            if selected:
                indices = [index for index, _ in selected]
                before, after = state[indices].float(), hidden[indices].float()
                drift = (after - before).norm(dim=-1) / after.norm(dim=-1).clamp_min_(1e-6)
                closed = {node for (_, node), stop in zip(selected, (drift <= self.exit_threshold).tolist()) if stop}
        for (node, draft), state in zip(tracks, hidden.unbind()):
            if draft:
                node.mature_hidden = state
            else:
                node.depth += 1
                node.hidden = state
                if self.exit_threshold:
                    node.core_done = node.depth == self.depth or node in closed
        if self.exit_threshold:
            recipes.extend(self.target_recipes(requests))
        self.readout(recipes, owners)
        for nodes, _, alias, draft in recipes:
            if draft and alias == 2:
                for node in nodes:
                    node.mature_hidden = None
