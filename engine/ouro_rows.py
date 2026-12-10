import torch
import triton
import triton.language as tl

from diagnostics import batch_inputs, read_ouro
from planefuse_rows import PromptProtectedPlanes, recurrent_rows


@triton.jit(do_not_specialize=['history_stride'])
def row_attention(Query, Key, Value, QuerySlot, KeySlot, Bounds, Counts, Output,
                  history_stride, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_DIM: tl.constexpr,
                  KV_HEADS: tl.constexpr = 0):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    query_index = tl.arange(0, 16).to(tl.int64)
    key_index = tl.arange(0, 32).to(tl.int64)
    channel = tl.arange(0, BLOCK_DIM).to(tl.int64)
    cell = tl.load(QuerySlot + row * 16 + query_index).to(tl.int64)
    queries = tl.load(Query + (cell[:, None] * HEADS + head) * HEAD_DIM + channel[None, :],
                      (cell[:, None] >= 0) & (channel[None, :] < HEAD_DIM), 0.)
    order = tl.load(Bounds + cell * 2, cell >= 0, -1)
    count = tl.load(Counts + row)
    maximum = tl.full((16,), -float('inf'), tl.float32)
    total = tl.zeros((16,), tl.float32)
    accum = tl.zeros((16, BLOCK_DIM), tl.float32)
    for start in range(tl.cdiv(count, 32)):
        index = start * 32 + key_index
        offset = (row * history_stride + index) * 3
        slot = tl.load(KeySlot + offset, index < count, 0).to(tl.int64)
        begin = tl.load(KeySlot + offset + 1, index < count, 0)
        end = tl.load(KeySlot + offset + 2, index < count, 0)
        key_heads: tl.constexpr = KV_HEADS if KV_HEADS else HEADS
        ptr = (slot[:, None] * key_heads + head // (HEADS // key_heads)) * HEAD_DIM + channel[None, :]
        keys = tl.load(Key + ptr, (index[:, None] < count) & (channel[None, :] < HEAD_DIM), 0.)
        values = tl.load(Value + ptr, (index[:, None] < count) & (channel[None, :] < HEAD_DIM), 0.)
        visible = (order[:, None] >= begin[None, :]) & (order[:, None] < end[None, :])
        logits = tl.dot(queries, tl.trans(keys)) * (1.4426950408889634 * HEAD_DIM ** -0.5)
        logits = tl.where(visible & (index[None, :] < count), logits, -float('inf'))
        next_max = tl.maximum(maximum, tl.max(logits, 1))
        safe_max = tl.maximum(next_max, -1.e30)
        prob = tl.exp2(logits - safe_max[:, None])
        scale = tl.exp2(maximum - safe_max)
        accum = accum * scale[:, None] + tl.dot(prob.to(values.dtype), values)
        total = total * scale + tl.sum(prob, 1)
        maximum = next_max
    result = accum / tl.maximum(total[:, None], 1.e-30)
    tl.store(Output + (cell[:, None] * HEADS + head) * HEAD_DIM + channel[None, :], result,
             (cell[:, None] >= 0) & (channel[None, :] < HEAD_DIM))


class Prefill:
    def __init__(self, engine, slots, valid):
        self.engine, self.valid = engine, valid
        stride = engine.compact.prompt_capacity if engine.compact else engine.capacity
        self.slots = [slots + depth * stride for depth in range(engine.depth)]

    def update(self, key, value, plane, kwargs):
        depth, layer = divmod(plane, len(self.engine.core.layers))
        self.write(key, value, layer, self.slots[depth])
        return key, value

    def write(self, key, value, layer, slots):
        for source, bank in ((key, self.engine.key), (value, self.engine.value)):
            source = source.transpose(1, 2).flatten(0, 1)
            bank[layer].index_copy_(0, slots, source if self.valid is None else source.index_select(0, self.valid))


class ChunkPrefill(Prefill):
    def __init__(self, engine, slots):
        super().__init__(engine, slots, None)
        self.keys = engine.key.new_empty((1, engine.key.size(-2), slots.numel(), engine.key.size(-1)))
        self.values = torch.empty_like(self.keys)

    def update(self, key, value, plane, kwargs):
        depth, layer = divmod(plane, len(self.engine.core.layers))
        self.write(key, value, layer, self.slots[depth][self.start:self.end])
        self.keys[:, :, self.start:self.end].copy_(key)
        self.values[:, :, self.start:self.end].copy_(value)
        return self.keys[:, :, :self.end], self.values[:, :, :self.end]


def cuda_int(values):
    return torch.tensor(values, dtype=torch.int32, device='cuda')


class OuroRows:
    depth = 4
    draft_depth = 1
    kv_bytes_per_cell = 48 * 8192

    def __init__(self, model, capacity, prompt_capacity=0, scratch_slots=0, depth=4, unfused=False):
        self.model = model
        self.core = model.model
        self.capacity = capacity
        self.depth, self.unfused = depth, unfused
        self.planefuse, self.core_rows = None, 0
        self.compact = PromptProtectedPlanes(capacity, prompt_capacity, scratch_slots, depth) if scratch_slots else None
        shape = (len(self.core.layers), self.compact.size if self.compact else depth * capacity,
                 model.config.num_attention_heads, model.config.head_dim)
        self.key = torch.empty(shape, dtype=torch.bfloat16, device='cuda')
        self.value = torch.empty_like(self.key)
        self.rotary = self.core.layers[0].self_attn.forward.__func__.__globals__['apply_rotary_pos_emb']

    def configure(self, method, *args):
        self.draft_depth = 0 if method == 'ar' else 1
        self.draft_depths = () if method == 'ar' else (1, 2)

    def prefill(self, requests, eos):
        tokens, left = batch_inputs([dict(token_ids=req.prompt) for req in requests], eos)
        length = tokens.shape[1]
        columns = torch.arange(length, device='cuda')
        positions, slots = [], []
        for index, req in enumerate(requests):
            positions.extend(range((index + 1) * length - len(req.history), (index + 1) * length))
            slots.extend(req.history)
        cache = Prefill(self, torch.tensor(slots, device='cuda'), cuda_int(positions))
        for req, heads in zip(requests, read_ouro(self.model, tokens, left, columns, columns, cache).unbind()):
            self.finish_prefill(req, heads[0], heads[1], heads[4])

    def finish_prefill(self, req, shallow, deeper, target):
        req.root.depth = self.depth
        req.root.heads.update({1: shallow, 2: deeper, 4: target})

    def prefill_chunks(self, req, size):
        length = len(req.prompt)
        positions = torch.arange(length, device='cuda')
        hidden = self.core.embed_tokens(torch.tensor([req.prompt], device='cuda'))
        rotary = self.core.rotary_emb(hidden, positions[None])
        cache = ChunkPrefill(self, torch.tensor(req.history, device='cuda'))
        chunks = []
        for start in range(0, length, size):
            end = min(start + size, length)
            chunk_positions = positions[start:end]
            chunks.append((start, end, chunk_positions, tuple(part[:, start:end] for part in rotary)))
        heads, mixed = [], 0
        remaining = torch.ones_like(hidden[:, -1:, :1])
        for depth in range(self.depth):
            for layer in self.core.layers:
                for start, end, chunk_positions, rot in chunks:
                    cache.start, cache.end = start, end
                    mask = (chunk_positions[:, None] >= positions[:end])[None, None]
                    hidden[:, start:end] = layer(hidden[:, start:end], attention_mask=mask, past_key_value=cache,
                                                 cache_position=chunk_positions, position_embeddings=rot, current_ut=depth)
                    yield
            hidden = self.core.norm(hidden)
            last = hidden[:, -1:, :]
            head = self.model.lm_head(last).squeeze(1)
            weight = remaining
            if depth < self.depth - 1:
                gate = self.core.early_exit_gate(last).sigmoid()
                weight = remaining * gate
                remaining = remaining * (1 - gate)
            mixed = mixed + head * weight.squeeze(1).to(head.dtype)
            heads.append(head.squeeze(0))
        self.finish_prefill(req, heads[0], heads[1], mixed.squeeze(0))

    def advance(self, rows, requests):
        from huginn_rows import Packed

        if self.compact:
            physical = recurrent_rows(rows, requests, self.capacity, self.compact.representatives,
                                      True, not self.unfused, self.compact)
        else:
            physical = []
            for nodes, keys in rows:
                offset = nodes[0].depth * self.capacity
                physical.append((nodes, [node.slot + offset for node in nodes],
                                 [(slot + offset, begin, end) for slot, begin, end in keys], [0] * len(nodes)))
        plan = Packed(physical)
        self.core_rows += plan.grid
        return self.forward_rows(plan.nodes, plan.slots, plan.queries, plan.keys, plan.bounds,
                                 plan.counts, plan.grid, plan.width)

    def advance_ar(self, requests):
        for depth in range(self.depth):
            rows = []
            for req in requests:
                req.root.order, req.root.end = 0, 1
                rows.append(([req.root], [(slot, 0, 1) for slot in req.history]))
                req.count_row([req.root])
            self.advance(rows, requests)

    def forward_rows(self, nodes, slots, query_slots, key_slots, bounds, counts, row_count, width):
        self.core_rows += row_count
        hidden = self.core.embed_tokens(torch.tensor([node.token for node in nodes], device='cuda'))
        pending = [index for index, node in enumerate(nodes) if node.depth]
        if pending:
            pending_indices = torch.tensor(pending, device='cuda')
            hidden.index_copy_(0, pending_indices, torch.stack([nodes[index].hidden for index in pending]))
        positions = cuda_int([[node.position for node in nodes]])
        rope = self.core.rotary_emb(hidden[None], positions)
        for layer_idx, layer in enumerate(self.core.layers):
            residual = hidden
            hidden = layer.input_layernorm(hidden)
            attn = layer.self_attn
            heads, dim = attn.config.num_attention_heads, attn.head_dim
            query = attn.q_proj(hidden).view(1, -1, heads, dim).transpose(1, 2)
            key = attn.k_proj(hidden).view(1, -1, heads, dim).transpose(1, 2)
            query, key = self.rotary(query, key, *rope)
            query = query.transpose(1, 2).reshape(-1, heads, dim).contiguous()
            key = key.transpose(1, 2).reshape(-1, heads, dim).contiguous()
            value = attn.v_proj(hidden).view(-1, heads, dim)
            output = torch.empty_like(query)
            key_bank, value_bank = self.key[layer_idx], self.value[layer_idx]
            key_bank.index_copy_(0, slots, key)
            value_bank.index_copy_(0, slots, value)
            row_attention[(row_count, heads)](query, key_bank, value_bank, query_slots, key_slots,
                                              bounds, counts, output, width, heads, dim, dim, num_warps=4)
            hidden = residual + layer.input_layernorm_2(attn.o_proj(output.flatten(1)))
            hidden = hidden + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden)))
        hidden = self.core.norm(hidden)
        head = self.model.lm_head(hidden)
        gate = self.core.early_exit_gate(hidden).sigmoid().flatten()
        remaining = torch.stack([node.remaining if node.depth else gate.new_ones(()) for node in nodes])
        final_indices = cuda_int([node.depth == self.depth - 1 for node in nodes]).bool()
        weight = torch.where(final_indices, remaining, remaining * gate)
        mixed = head * weight[:, None].to(head.dtype)
        if pending:
            mixed.index_add_(0, pending_indices, torch.stack([nodes[index].mixed for index in pending]))
        remaining = remaining * (1 - gate)
        for node, state, logits, mixture, weight in zip(nodes, hidden.unbind(), head.unbind(), mixed.unbind(), remaining.unbind()):
            node.depth += 1
            node.hidden, node.mixed, node.remaining = state, mixture, weight
            if node.depth <= 2:
                node.heads[node.depth] = logits
            elif node.depth == self.depth:
                node.heads[4] = mixture
                node.hidden = node.mixed = node.remaining = None
        return nodes
